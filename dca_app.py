"""
Interactive Tier 1 DCA Agent-Based Model Dashboard
Piggybacking on Otis (2026), Apidologie 57: 3 (doi:10.1007/s13592-025-01237-1)

Run: streamlit run dca_app.py
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


st.set_page_config(
    page_title="Honey Bee DCA Simulation — Otis (2026) Hypothesis Explorer",
    layout="wide",
)


@dataclass(frozen=True)
class SimConfig:
    arena_size: float = 2000.0
    grid_res: int = 100
    n_drones: int = 300
    n_queens: int = 15
    n_steps: int = 500
    dt: float = 1.0
    drone_speed: float = 8.0
    queen_speed: float = 9.0
    land_weight: float = 240.0
    social_weight: float = 1.1
    social_radius: float = 140.0
    core_repulsion: float = 18.0
    queen_pheromone_radius: float = 90.0
    queen_pheromone_pull: float = 3.2
    queen_flight_steps: int = 320
    mating_radius: float = 18.0
    mating_cooldown: int = 10
    max_matings_per_queen: int = 20
    apiary_share: float = 0.35
    pathogen_prevalence: float = 0.15
    landscape_type: str = "structured"
    seed: int = 42


class SyntheticLandscape:
    """Tier 1 synthetic 2D environment modeling tree-line flyways and sheltered pockets."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.cell_size = cfg.arena_size / cfg.grid_res
        coords = np.linspace(0, cfg.arena_size, cfg.grid_res)
        self.X, self.Y = np.meshgrid(coords, coords)

        if cfg.landscape_type == "featureless":
            self.potential = np.zeros_like(self.X)
        else:
            # Intersecting linear tree-line flyways
            flyway_1 = np.exp(-((self.Y - (0.45 * self.X + 550.0)) ** 2) / (2 * 65.0 ** 2))
            flyway_2 = np.exp(-((self.Y - (-0.55 * self.X + 1550.0)) ** 2) / (2 * 65.0 ** 2))

            # Sheltered tree-line pockets / canopy gaps
            pockets = [
                (1000.0, 1000.0, 90.0, 1.35),
                (550.0, 800.0, 75.0, 0.95),
                (1450.0, 1200.0, 75.0, 0.95),
            ]
            shelter = np.zeros_like(self.X)
            for px, py, sigma, weight in pockets:
                shelter += weight * np.exp(
                    -((self.X - px) ** 2 + (self.Y - py) ** 2) / (2 * sigma ** 2)
                )

            self.potential = 0.65 * np.maximum(flyway_1, flyway_2) + shelter

        self.grad_y, self.grad_x = np.gradient(self.potential, self.cell_size)

    def sample_gradient(self, pos: np.ndarray) -> np.ndarray:
        ix = np.clip((pos[:, 0] / self.cell_size).astype(int), 0, self.cfg.grid_res - 1)
        iy = np.clip((pos[:, 1] / self.cell_size).astype(int), 0, self.cfg.grid_res - 1)
        return np.column_stack((self.grad_x[iy, ix], self.grad_y[iy, ix]))

    def sample_value(self, pos: np.ndarray) -> np.ndarray:
        ix = np.clip((pos[:, 0] / self.cell_size).astype(int), 0, self.cfg.grid_res - 1)
        iy = np.clip((pos[:, 1] / self.cell_size).astype(int), 0, self.cfg.grid_res - 1)
        return self.potential[iy, ix]


def build_colonies(rng: np.random.Generator, cfg: SimConfig):
    colonies = np.array([
        [750.0, 900.0],    # Colony 0: nearby managed apiary (~0.25 km from main junction)
        [300.0, 350.0],
        [400.0, 1600.0],
        [1650.0, 350.0],
        [1700.0, 1650.0],
        [1000.0, 250.0],
        [1000.0, 1750.0],
        [250.0, 1050.0],
        [1750.0, 950.0],
        [1350.0, 750.0],   # Colony 9: focal queen colony
    ])
    feral_share = (1.0 - cfg.apiary_share) / (len(colonies) - 1)
    weights = np.array([cfg.apiary_share] + [feral_share] * (len(colonies) - 1))
    drone_colonies = rng.choice(len(colonies), size=cfg.n_drones, p=weights)
    return colonies, drone_colonies


@st.cache_data(show_spinner=False)
def run_all_regimes(cfg: SimConfig):
    results = []
    for regime in ["FLYWAY", "ACTIVE_LEK", "HYBRID"]:
        results.append(run_single_regime(regime, cfg))
    return results


def run_single_regime(regime: str, cfg: SimConfig):
    rng = np.random.default_rng(cfg.seed)
    env = SyntheticLandscape(cfg)
    colonies, drone_colonies = build_colonies(rng, cfg)

    if regime == "FLYWAY":
        w_land, w_social, w_noise = cfg.land_weight, 0.0, 0.42
    elif regime == "ACTIVE_LEK":
        w_land, w_social, w_noise = 0.0, cfg.social_weight * 1.6, 0.42
    else:  # HYBRID: landscape funnels first; moderate social attraction locks dense cores
        w_land, w_social, w_noise = cfg.land_weight, cfg.social_weight, 0.38

    d_pos = colonies[drone_colonies] + rng.normal(0, 15.0, size=(cfg.n_drones, 2))
    angles = rng.uniform(0, 2 * np.pi, size=cfg.n_drones)
    d_vel = np.column_stack((np.cos(angles), np.sin(angles))) * cfg.drone_speed
    d_infected = rng.random(cfg.n_drones) < cfg.pathogen_prevalence

    q_pos = np.tile(colonies[9], (cfg.n_queens, 1)) + rng.normal(0, 10.0, size=(cfg.n_queens, 2))
    q_angles = rng.uniform(0, 2 * np.pi, size=cfg.n_queens)
    q_vel = np.column_stack((np.cos(q_angles), np.sin(q_angles))) * cfg.queen_speed
    q_cooldown = np.zeros(cfg.n_queens, dtype=int)
    q_patrilines = [set() for _ in range(cfg.n_queens)]
    q_exposed = np.zeros(cfg.n_queens, dtype=bool)
    q_apiary_matings = 0
    mating_events = []  # (x, y, local_drone_count)

    steady_positions = []
    sample_tracks = np.zeros((cfg.n_steps, 4, 2))
    queen_start = max(120, cfg.n_steps - cfg.queen_flight_steps)
    margin = 100.0

    for step in range(cfg.n_steps):
        queens_active = step >= queen_start

        # 1. Landscape funneling force
        f_land = env.sample_gradient(d_pos) * w_land
        local_shelter = env.sample_value(d_pos)

        # 2. Consexual social attraction + core orbiting
        f_social = np.zeros_like(d_pos)
        if w_social > 0.0:
            diff = d_pos[None, :, :] - d_pos[:, None, :]
            dist = np.sqrt(np.sum(diff ** 2, axis=2) + 1e-6)

            attract_mask = (dist > cfg.core_repulsion) & (dist < cfg.social_radius)
            repel_mask = (dist > 0.1) & (dist <= cfg.core_repulsion)

            unit_diff = diff / dist[:, :, None]
            attract_vec = np.sum(unit_diff * attract_mask[:, :, None], axis=1)
            repel_vec = -1.8 * np.sum(unit_diff * repel_mask[:, :, None], axis=1)

            n_neighbors = np.sum(attract_mask, axis=1, keepdims=True) + 1e-6
            f_social = w_social * (attract_vec / np.sqrt(n_neighbors) + repel_vec)

        # 3. Queen pheromone (9-ODA) short-range drone chase
        f_queen = np.zeros_like(d_pos)
        if queens_active and cfg.queen_pheromone_radius > 0:
            dq_diff = q_pos[None, :, :] - d_pos[:, None, :]
            dq_dist = np.sqrt(np.sum(dq_diff ** 2, axis=2) + 1e-6)
            nearest_q = np.argmin(dq_dist, axis=1)
            min_dq = dq_dist[np.arange(cfg.n_drones), nearest_q]
            chase_mask = min_dq < cfg.queen_pheromone_radius
            if np.any(chase_mask):
                chase_vec = dq_diff[chase_mask, nearest_q[chase_mask]] / min_dq[chase_mask, None]
                f_queen[chase_mask] = chase_vec * cfg.queen_pheromone_pull

        # 4. Exploratory turning + boundary reflection
        turn_scale = w_noise * (1.0 + 1.3 * local_shelter[:, None])
        f_noise = rng.normal(0, 1.0, size=(cfg.n_drones, 2)) * turn_scale

        f_bound = np.zeros_like(d_pos)
        f_bound[:, 0] += np.where(d_pos[:, 0] < margin, 1.5, 0.0)
        f_bound[:, 0] -= np.where(d_pos[:, 0] > cfg.arena_size - margin, 1.5, 0.0)
        f_bound[:, 1] += np.where(d_pos[:, 1] < margin, 1.5, 0.0)
        f_bound[:, 1] -= np.where(d_pos[:, 1] > cfg.arena_size - margin, 1.5, 0.0)

        d_vel = d_vel + (f_land + f_social + f_queen + f_noise + f_bound)
        norms = np.linalg.norm(d_vel, axis=1, keepdims=True) + 1e-8
        d_vel = (d_vel / norms) * cfg.drone_speed
        d_pos = np.clip(d_pos + d_vel * cfg.dt, 0.0, cfg.arena_size)

        sample_tracks[step] = d_pos[:4]
        if step >= cfg.n_steps // 2:
            steady_positions.append(d_pos.copy())

        # 5. Virgin queen flight & mating events
        if queens_active:
            q_land = env.sample_gradient(q_pos) * (160.0 if cfg.landscape_type == "structured" else 0.0)
            q_noise = rng.normal(0, 0.38, size=(cfg.n_queens, 2))
            q_bound = np.zeros_like(q_pos)
            q_bound[:, 0] += np.where(q_pos[:, 0] < margin, 1.5, 0.0)
            q_bound[:, 0] -= np.where(q_pos[:, 0] > cfg.arena_size - margin, 1.5, 0.0)
            q_bound[:, 1] += np.where(q_pos[:, 1] < margin, 1.5, 0.0)
            q_bound[:, 1] -= np.where(q_pos[:, 1] > cfg.arena_size - margin, 1.5, 0.0)

            q_vel = q_vel + q_land + q_noise + q_bound
            q_norms = np.linalg.norm(q_vel, axis=1, keepdims=True) + 1e-8
            q_vel = (q_vel / q_norms) * cfg.queen_speed
            q_pos = np.clip(q_pos + q_vel * cfg.dt, 0.0, cfg.arena_size)
            q_cooldown = np.maximum(0, q_cooldown - 1)

            qd_dist = np.linalg.norm(q_pos[:, None, :] - d_pos[None, :, :], axis=2)
            for qi in range(cfg.n_queens):
                if q_cooldown[qi] > 0 or len(q_patrilines[qi]) >= cfg.max_matings_per_queen:
                    continue
                nearby = np.where(qd_dist[qi] <= cfg.mating_radius)[0]
                if len(nearby) > 0:
                    mate_idx = rng.choice(nearby)
                    col_id = int(drone_colonies[mate_idx])
                    q_patrilines[qi].add(col_id)
                    if col_id == 0:
                        q_apiary_matings += 1
                    if d_infected[mate_idx]:
                        q_exposed[qi] = True
                    q_cooldown[qi] = cfg.mating_cooldown
                    local_density = int(np.sum(qd_dist[qi] <= 50.0))
                    mating_events.append((q_pos[qi, 0], q_pos[qi, 1], local_density))

    all_steady = np.vstack(steady_positions)
    hist, xedges, yedges = np.histogram2d(
        all_steady[:, 0], all_steady[:, 1],
        bins=50, range=[[0, cfg.arena_size], [0, cfg.arena_size]]
    )
    peak_bin_density = float(np.max(hist) / len(steady_positions))
    peak_ix, peak_iy = np.unravel_index(np.argmax(hist), hist.shape)
    peak_x = float(0.5 * (xedges[peak_ix] + xedges[peak_ix + 1]))
    peak_y = float(0.5 * (yedges[peak_iy] + yedges[peak_iy + 1]))
    dist_from_junction = float(np.hypot(peak_x - 1000.0, peak_y - 1000.0))

    core_matings = sum(1 for _, _, cnt in mating_events if cnt >= 8)
    pct_core = (100.0 * core_matings / len(mating_events)) if mating_events else 0.0
    pct_apiary = (100.0 * q_apiary_matings / len(mating_events)) if mating_events else 0.0

    return {
        "regime": regime,
        "X": env.X,
        "Y": env.Y,
        "potential": env.potential,
        "colonies": colonies,
        "steady_hist": hist.T,
        "sample_tracks": sample_tracks,
        "mating_events": mating_events,
        "peak_xy": (peak_x, peak_y),
        "dist_from_junction_m": round(dist_from_junction, 0),
        "metrics": {
            "Regime": regime,
            "Peak Core Density (drones / 40m cell)": round(peak_bin_density, 2),
            "Total Matings": len(mating_events),
            "% Matings Inside Dense Core": round(pct_core, 1),
            "Mean Unique Patrilines / Queen": round(float(np.mean([len(p) for p in q_patrilines])), 2),
            "% Matings from Nearby Apiary": round(pct_apiary, 1),
            "% Queens Pathogen-Exposed": round(float(100.0 * np.mean(q_exposed)), 1),
        },
    }


def render_live_takeaways(res_full, cfg: SimConfig):
    """Auto-generate plain-English, cited biological takeaways from the current run."""
    fly = res_full["FLYWAY"]
    lek = res_full["ACTIVE_LEK"]
    hyb = res_full["HYBRID"]

    fm, lm, hm = fly["metrics"], lek["metrics"], hyb["metrics"]

    dens_vals = {"FLYWAY": fm["Peak Core Density (drones / 40m cell)"],
                 "ACTIVE_LEK": lm["Peak Core Density (drones / 40m cell)"],
                 "HYBRID": hm["Peak Core Density (drones / 40m cell)"]}
    densest = max(dens_vals, key=dens_vals.get)

    st.subheader("Live Scientific Takeaways (Auto-Updated for Current Sliders)")

    if cfg.landscape_type == "structured":
        terrain_bullet = (
            f"**1. Core Concentration vs. Terrain Anchoring:** **`{densest}`** produced the highest peak core density "
            f"(**{dens_vals[densest]:.2f}** drones / 40 m cell, vs. **{dens_vals['HYBRID']:.2f}** in `HYBRID` and "
            f"**{dens_vals['FLYWAY']:.2f}** in `FLYWAY`). Crucially, without landscape funneling, **`ACTIVE_LEK`'s** "
            f"densest swarm drifted **{lek['dist_from_junction_m']:.0f} m** away from the central flyway junction "
            f"(compared to **{hyb['dist_from_junction_m']:.0f} m** in `HYBRID`). This directly illustrates the tension "
            f"between stable sheltered tree-line sites *(Loper et al. 1992; Hagan et al. 2024)* and radar evidence that "
            f"landscape cues alone cannot predict exact DCA cores *(Woodgate et al. 2021)*."
        )
    else:
        terrain_bullet = (
            f"**1. Featureless Control Landscape:** With tree-lines and sheltered pockets removed, **`FLYWAY`** collapses "
            f"to a diffuse cloud (**{dens_vals['FLYWAY']:.2f}** drones / 40 m cell), whereas consexual social attraction "
            f"still generates wandering dense clusters in **`ACTIVE_LEK`** (**{dens_vals['ACTIVE_LEK']:.2f}**) and "
            f"**`HYBRID`** (**{dens_vals['HYBRID']:.2f}**). This creates a falsifiable test of whether drone-to-drone "
            f"olfactory cues *(Brandstaetter et al. 2014; Bastin et al. 2017)* are sufficient to form DCAs without landmarks *(Otis 2026)*."
        )

    apiary_bullet = (
        f"**2. Apiary-Proximity Genetic Skew:** Nearby managed-apiary drones accounted for "
        f"**{lm['% Matings from Nearby Apiary']:.1f}%** of matings in `ACTIVE_LEK`, "
        f"**{fm['% Matings from Nearby Apiary']:.1f}%** in `FLYWAY`, and "
        f"**{hm['% Matings from Nearby Apiary']:.1f}%** in `HYBRID` "
        f"(with the managed apiary supplying {int(cfg.apiary_share * 100)}% of local drones). "
        f"That divergence offers a direct, testable contrast against *Mortensen & Ellis (2016)*, who showed that "
        f"DCAs 0.25 km from managed apiaries have markedly different drone genetic makeup than DCAs >2.8 km away."
    )

    mating_bullet = (
        f"**3. Core vs. Flyway Mating & Queen Polyandry:** Under the current 9-ODA capture range "
        f"(**{int(cfg.queen_pheromone_radius)} m**) and flight window (**{int(cfg.queen_flight_steps)} s**), "
        f"matings inside dense cores jumped from **{fm['% Matings Inside Dense Core']:.1f}%** (`FLYWAY`) to "
        f"**{lm['% Matings Inside Dense Core']:.1f}%** (`ACTIVE_LEK`) and **{hm['% Matings Inside Dense Core']:.1f}%** (`HYBRID`), "
        f"while mean unique patrilines shifted from **{fm['Mean Unique Patrilines / Queen']:.2f}** (`FLYWAY`) to "
        f"**{lm['Mean Unique Patrilines / Queen']:.2f}** (`ACTIVE_LEK`) and **{hm['Mean Unique Patrilines / Queen']:.2f}** (`HYBRID`). "
        f"This formalizes *Otis's (2026)* core question—how congregation rules affect mating success inside a queen's "
        f"tight flight-duration budget *(Koeniger & Koeniger 2007)*."
    )

    pathogen_bullet = (
        f"**4. Sexual Selection vs. Pathogen Exposure:** At **{int(cfg.pathogen_prevalence * 100)}%** drone pathogen prevalence, "
        f"queen pathogen exposure reached **{fm['% Queens Pathogen-Exposed']:.1f}%** (`FLYWAY`), "
        f"**{lm['% Queens Pathogen-Exposed']:.1f}%** (`ACTIVE_LEK`), and **{hm['% Queens Pathogen-Exposed']:.1f}%** (`HYBRID`). "
        f"Because DWV-infected drones still reach DCAs with high endophallus titres *(Yañez et al. 2012)* and *Varroa*/*Nosema* "
        f"persist at DCAs across years *(Escalante et al. 2023)*, the model links spatial lekking to both male-male competition "
        f"*(Baer 2005)* and sexually transmitted disease risk."
    )

    with st.container(border=True):
        st.markdown(terrain_bullet)
        st.markdown(apiary_bullet)
        st.markdown(mating_bullet)
        st.markdown(pathogen_bullet)


# ==================== UI HEADER & OTIS (2026) FRAMING ====================
st.title("Honey Bee DCA Hypothesis Explorer (Tier 1 ABM)")
st.caption("Save The Hives · Computational Proof-of-Concept for Collaborative Discussion")

st.info(
    "**Anchoring Research Question — Otis (2026), *Apidologie* 57: 3 (`doi:10.1007/s13592-025-01237-1`):** "
    "Most authors assume Drone Congregation Areas (DCAs) are the main honey bee mating sites without direct proof, "
    "and drone distribution is shaped by **landmarks, topography, drone abundance, weather, and possibly pheromones "
    "and magnetic anomalies**. This transparent 2D Agent-Based Model translates that debate into three competing "
    "behavioral regimes: **Emergent Flyways**, **Active Aerial Leks**, and a **Hybrid** mechanism."
)

# ==================== SIDEBAR CONTROLS ====================
DEFAULTS = {
    "landscape_type": "structured",
    "land_weight": 240.0,
    "social_weight": 1.1,
    "queen_pheromone_radius": 90.0,
    "queen_flight_steps": 320,
    "apiary_share": 0.35,
    "pathogen_prevalence": 0.15,
    "show_tracks": True,
    "seed": 42,
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

def reset_defaults():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v

st.sidebar.header("Simulation Controls")
st.sidebar.button("Reset to Defaults", on_click=reset_defaults, use_container_width=True)

landscape_type = st.sidebar.radio(
    "Landscape Control (Otis 2026; Hagan et al. 2024)",
    options=["structured", "featureless"],
    format_func=lambda x: "Structured (Tree-lines + Sheltered Pockets)" if x == "structured" else "Featureless Flat Plain (Control)",
    key="landscape_type",
)

st.sidebar.subheader("Behavioral Rules")
land_weight = st.sidebar.slider(
    "Landscape & Shelter Weight", 50.0, 400.0, step=10.0,
    key="land_weight",
    help="Strength of shared flyways, terrain & sheltered canopy-gap cues (Loper et al. 1992; Pechhacker 1994; Hagan et al. 2024)."
)
social_weight = st.sidebar.slider(
    "Consexual Social Attraction", 0.2, 3.0, step=0.1,
    key="social_weight",
    help="Strength of drone-to-drone olfactory aggregation (Brandstaetter et al. 2014; Bastin et al. 2017)."
)
queen_pheromone_radius = st.sidebar.slider(
    "Queen Pheromone (9-ODA) Range (m)", 0.0, 180.0, step=10.0,
    key="queen_pheromone_radius",
    help="Distance at which drones detect and pursue a passing virgin queen (Otis 2026)."
)

st.sidebar.subheader("Queen & Colony Ecology")
queen_flight_steps = st.sidebar.slider(
    "Queen Mating-Flight Window (s)", 100, 380, step=20,
    key="queen_flight_steps",
    help="Duration limit on virgin queen mating flights (Koeniger & Koeniger 2007)."
)
apiary_share = st.sidebar.slider(
    "Nearby Managed Apiary Share", 0.10, 0.70, step=0.05,
    key="apiary_share",
    help="Fraction of local drones originating from the nearby managed apiary (Mortensen & Ellis 2016)."
)
pathogen_prevalence = st.sidebar.slider(
    "Drone Pathogen Prevalence (DWV / Varroa)", 0.0, 0.40, step=0.05,
    key="pathogen_prevalence",
    help="Fraction of flying DCA drones carrying sexually transmissible pathogens (Yañez et al. 2012; Escalante et al. 2023)."
)

show_tracks = st.sidebar.checkbox("Show sample drone trajectories", key="show_tracks")
seed = st.sidebar.number_input("Random Seed (Reproducibility)", min_value=1, max_value=9999, key="seed")

cfg = SimConfig(
    landscape_type=landscape_type,
    land_weight=land_weight,
    social_weight=social_weight,
    queen_pheromone_radius=queen_pheromone_radius,
    queen_flight_steps=queen_flight_steps,
    apiary_share=apiary_share,
    pathogen_prevalence=pathogen_prevalence,
    seed=int(seed),
)

with st.spinner("Running 3 behavioral regimes..."):
    results = run_all_regimes(cfg)

res_full = {r["regime"]: r for r in results}
res_by_name = {r["regime"]: r["metrics"] for r in results}

# ==================== MAIN TABS ====================
tab_sim, tab_lit = st.tabs(["Simulation Comparison", "Cited Literature & Parameter Mapping"])

with tab_sim:
    # --- Flexible 3-Way Comparison Header ---
    hdr_col, sel1_col, sel2_col = st.columns([2.2, 1.0, 1.0])
    with hdr_col:
        st.markdown("##### Live Readout Comparison")
        st.caption("Pick any two regimes to inspect directional deltas (badges show Focus minus Baseline).")
    with sel1_col:
        focus_regime = st.selectbox("Focus Regime", ["HYBRID", "ACTIVE_LEK", "FLYWAY"], index=0)
    with sel2_col:
        base_options = [r for r in ["FLYWAY", "ACTIVE_LEK", "HYBRID"] if r != focus_regime]
        base_regime = st.selectbox("Compare Against", base_options, index=0)

    foc_m = res_by_name[focus_regime]
    bas_m = res_by_name[base_regime]

    c1, c2, c3, c4, c5 = st.columns(5)

    d_core_dens = foc_m["Peak Core Density (drones / 40m cell)"] - bas_m["Peak Core Density (drones / 40m cell)"]
    c1.metric(
        label="Peak Core Density",
        value=f"{foc_m['Peak Core Density (drones / 40m cell)']:.2f}",
        delta=f"{d_core_dens:+.2f} vs. {base_regime}",
        delta_color="off",
        help="Neutral spatial indicator: average drones in the densest 40m × 40m cell.",
    )

    d_core_pct = foc_m["% Matings Inside Dense Core"] - bas_m["% Matings Inside Dense Core"]
    c2.metric(
        label="Matings Inside Core",
        value=f"{foc_m['% Matings Inside Dense Core']:.1f}%",
        delta=f"{d_core_pct:+.1f}% vs. {base_regime}",
        delta_color="off",
        help="Neutral hypothesis indicator (Otis 2026): share of matings inside a dense drone core.",
    )

    d_patrilines = foc_m["Mean Unique Patrilines / Queen"] - bas_m["Mean Unique Patrilines / Queen"]
    c3.metric(
        label="Mean Patrilines / Queen",
        value=f"{foc_m['Mean Unique Patrilines / Queen']:.2f}",
        delta=f"{d_patrilines:+.2f} vs. {base_regime}",
        delta_color="normal",
        help="Genetic diversity indicator: unique colony patrilines acquired per virgin queen.",
    )

    d_apiary = foc_m["% Matings from Nearby Apiary"] - bas_m["% Matings from Nearby Apiary"]
    c4.metric(
        label="Nearby Apiary Share",
        value=f"{foc_m['% Matings from Nearby Apiary']:.1f}%",
        delta=f"{d_apiary:+.1f}% vs. {base_regime}",
        delta_color="off",
        help="Neutral spatial-genetic indicator (Mortensen & Ellis 2016): share of matings from the nearby managed apiary.",
    )

    d_pathogen = foc_m["% Queens Pathogen-Exposed"] - bas_m["% Queens Pathogen-Exposed"]
    c5.metric(
        label="Queen Pathogen Exposure",
        value=f"{foc_m['% Queens Pathogen-Exposed']:.1f}%",
        delta=f"{d_pathogen:+.1f}% vs. {base_regime}",
        delta_color="inverse",
        help="Epidemiological risk indicator (Yañez et al. 2012; Escalante et al. 2023): lower is better.",
    )

    # --- 3-Panel Spatial Comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=True, sharey=True)
    extent = [0, cfg.arena_size, 0, cfg.arena_size]

    for ax, res in zip(axes, results):
        if cfg.landscape_type == "structured":
            ax.contour(res["X"], res["Y"], res["potential"],
                       levels=5, colors="gray", alpha=0.45, linewidths=0.8)

        ax.imshow(res["steady_hist"], origin="lower", extent=extent,
                  cmap="YlOrRd", alpha=0.78, aspect="equal")

        if show_tracks:
            for i in range(res["sample_tracks"].shape[1]):
                ax.plot(res["sample_tracks"][:, i, 0], res["sample_tracks"][:, i, 1],
                        color="navy", alpha=0.35, linewidth=0.8)

        col = res["colonies"]
        ax.scatter(col[0, 0], col[0, 1], c="black", marker="^", s=75, label="Managed Apiary")
        ax.scatter(col[1:, 0], col[1:, 1], c="dimgray", marker="^", s=35, label="Feral Colonies")

        if res["mating_events"]:
            mx, my, _ = zip(*res["mating_events"])
            ax.scatter(mx, my, c="cyan", edgecolors="black", s=24, zorder=5, label="Mating Events")

        m = res["metrics"]
        ax.set_title(
            f"{res['regime']}\n"
            f"Peak Core: {m['Peak Core Density (drones / 40m cell)']} | "
            f"Core Matings: {m['% Matings Inside Dense Core']}%\n"
            f"Patrilines: {m['Mean Unique Patrilines / Queen']} | "
            f"Apiary: {m['% Matings from Nearby Apiary']}% | "
            f"Pathogen: {m['% Queens Pathogen-Exposed']}%",
            fontsize=9.5,
        )
        ax.set_xlabel("X (meters)")

    axes[0].set_ylabel("Y (meters)")
    axes[2].legend(loc="upper right", fontsize=8, framealpha=0.88)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # --- Relative Column-Shaded Comparison Table ---
    st.subheader("Quantitative Comparison Across Regimes")
    st.caption(
        "Shading shows relative intensity within each column (blue = spatial & mating metrics; "
        "amber-red = pathogen exposure risk) without imposing arbitrary pass/fail cutoffs."
    )
    df_metrics = pd.DataFrame([r["metrics"] for r in results]).set_index("Regime")

    neutral_cols = [
        "Peak Core Density (drones / 40m cell)",
        "Total Matings",
        "% Matings Inside Dense Core",
        "Mean Unique Patrilines / Queen",
        "% Matings from Nearby Apiary",
    ]
    risk_cols = ["% Queens Pathogen-Exposed"]

    styled_df = (
        df_metrics.style
        .background_gradient(cmap="Blues", subset=neutral_cols, axis=0)
        .background_gradient(cmap="OrRd", subset=risk_cols, axis=0)
        .format({
            "Peak Core Density (drones / 40m cell)": "{:.2f}",
            "Total Matings": "{:d}",
            "% Matings Inside Dense Core": "{:.1f}%",
            "Mean Unique Patrilines / Queen": "{:.2f}",
            "% Matings from Nearby Apiary": "{:.1f}%",
            "% Queens Pathogen-Exposed": "{:.1f}%",
        })
    )
    st.dataframe(styled_df, use_container_width=True)

    # --- Live Auto-Updated Scientific Takeaways ---
    render_live_takeaways(res_full, cfg)

with tab_lit:
    st.subheader("Verified Bibliography & Direct Model Mapping")
    st.markdown(
        "Every mechanism, slider, and validation target in this prototype maps to peer-reviewed literature "
        "from our working DCA bibliography, anchored by **Otis (2026)**."
    )

    citations_df = pd.DataFrame([
        {
            "Citation": "Otis (2026)",
            "Journal & DOI": "Apidologie 57: 3 · doi:10.1007/s13592-025-01237-1",
            "Key Finding": "Most authors assume DCAs are the main mating sites without direct proof; drone distribution shaped by landmarks, topography, drone abundance, weather, maybe pheromones and magnetic anomalies.",
            "Role in This Model": "Primary framing: tests Core vs. Flyway mating fraction across competing behavioral mechanisms.",
        },
        {
            "Citation": "Woodgate et al. (2021)",
            "Journal & DOI": "iScience · doi:10.1016/j.isci.2021.102499",
            "Key Finding": "Lure-free harmonic radar found four DCAs ~100 m across with 30–50 m cores (80–370 m from hives); drones moved between them in one flight; landscape cues not sufficient to predict exact location.",
            "Role in This Model": "Benchmark for core diameter (~30–50 m), multi-DCA hopping, and why HYBRID outperforms pure FLYWAY.",
        },
        {
            "Citation": "Hagan et al. (2024)",
            "Journal & DOI": "Apidologie 55 · doi:10.1007/s13592-023-01038-4",
            "Key Finding": "30 DCAs found over 5 years, many stable; sheltered spots beside tree-lines or canopy gaps; drones sampled 2–24 m up with balloon lures.",
            "Role in This Model": "Basis for the synthetic landscape's sheltered pockets and tree-line corridors.",
        },
        {
            "Citation": "Loper et al. (1992)",
            "Journal & DOI": "J. Kansas Entomol. Soc. 65(3): 223–230 · JSTOR 25085360",
            "Key Finding": "Radar showed shared drone flyways; DCAs often form where flyways meet.",
            "Role in This Model": "Empirical foundation for the intersecting linear flyways in FLYWAY and HYBRID regimes.",
        },
        {
            "Citation": "Galindo-Cardona et al. (2015)",
            "Journal & DOI": "Environmental Entomology · doi:10.1093/ee/nvv099",
            "Key Finding": "Drones returned from up to 4 km; distance to DCA, orientation, and tree lines best explained return rate.",
            "Role in This Model": "Supports tree lines as drone orientation cues along flyways.",
        },
        {
            "Citation": "Pechhacker (1994)",
            "Journal & DOI": "Apidologie 25(2): 239–248 · doi:10.1051/apido:19940210",
            "Key Finding": "In a steep mountain valley, where queens mated depended on direction and terrain, not just distance.",
            "Role in This Model": "Justifies landscape gradient guidance for virgin queen agents.",
        },
        {
            "Citation": "Brandstaetter et al. (2014) & Bastin et al. (2017)",
            "Journal & DOI": "J. Exp. Biol. 217(8): 1278 · doi:10.1242/jeb.094292 | PLoS ONE 12(10) · doi:10.1371/journal.pone.0185949",
            "Key Finding": "Drones are attracted to groups of other drones (not workers) in an age-specific, olfactory manner.",
            "Role in This Model": "Mechanistic basis for the Consexual Social Attraction slider in ACTIVE_LEK and HYBRID.",
        },
        {
            "Citation": "Koeniger & Koeniger (2007)",
            "Journal & DOI": "Apidologie 38: 606–611 · doi:10.1051/apido:2007060",
            "Key Finding": "Queen mating flight durations are tightly constrained ('as short as possible, as long as necessary').",
            "Role in This Model": "Basis for the Queen Mating-Flight Window slider.",
        },
        {
            "Citation": "Baer (2005)",
            "Journal & DOI": "Apidologie 36: 187–200 · doi:10.1051/apido:2005013",
            "Key Finding": "Review of sexual selection in Apis bees, including intense competition among drones.",
            "Role in This Model": "Evolutionary framing connecting spatial clustering to drone competition and mating skew.",
        },
        {
            "Citation": "Mortensen & Ellis (2016)",
            "Journal & DOI": "PLoS ONE 11(8): e0161331 · doi:10.1371/journal.pone.0161331",
            "Key Finding": "2,400 drones at six DCAs: those 0.25 km from managed apiaries had far fewer African-matriline drones than those >2.8 km away.",
            "Role in This Model": "Basis for the Nearby Managed Apiary Share slider and `% Matings from Nearby Apiary` metric.",
        },
        {
            "Citation": "Yañez et al. (2012) & Escalante et al. (2023)",
            "Journal & DOI": "Apidologie 43: 17–30 · doi:10.1007/s13592-011-0088-7 | Acta Zool. Lilloana 67(2) · doi:10.30550/j.azl/1821",
            "Key Finding": "High DWV titres in endophalluses of drones caught at DCAs; Varroa and Nosema persist at DCAs across years.",
            "Role in This Model": "Basis for the Drone Pathogen Prevalence slider and queen pathogen-exposure telemetry.",
        },
    ])

    st.dataframe(citations_df, use_container_width=True, hide_index=True)
