"""
Tier 1 Minimal 2D Agent-Based Model (ABM):
Emergent Flyway Junctions vs. Active Aerial Leks in Honey Bee DCAs.

Dependencies: numpy, matplotlib
Run: python dca_prototype.py
"""

from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt


@dataclass
class SimConfig:
    arena_size: float = 2000.0       # meters (2 km x 2 km)
    grid_res: int = 100              # 20 m per grid cell
    n_drones: int = 300              # simulated drones
    n_queens: int = 15               # virgin queens for mating telemetry
    n_steps: int = 600               # 10 simulated minutes at dt = 1.0 s
    dt: float = 1.0                  # seconds per tick
    drone_speed: float = 8.0         # m/s (typical transit speed)
    queen_speed: float = 9.0         # m/s
    social_radius: float = 140.0     # m: consexual olfactory/visual sensing range
    core_repulsion: float = 18.0     # m: keeps swarm orbiting (~30-50 m core)
    mating_radius: float = 18.0      # m: queen-drone capture radius
    mating_cooldown: int = 12        # s: minimum gap between consecutive matings
    max_matings_per_queen: int = 20  # polyandry cap per flight
    pathogen_prevalence: float = 0.15  # fraction of drones carrying pathogen flag
    landscape_type: str = "structured" # "structured" or "featureless"
    seed: int = 42


class SyntheticLandscape:
    """Tier 1 synthetic 2D environment with linear flyways and sheltered pockets."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.cell_size = cfg.arena_size / cfg.grid_res
        coords = np.linspace(0, cfg.arena_size, cfg.grid_res)
        self.X, self.Y = np.meshgrid(coords, coords)  # indexed as [iy, ix]

        if cfg.landscape_type == "featureless":
            self.potential = np.zeros_like(self.X)
        else:
            # Two intersecting linear tree-line flyways
            flyway_1 = np.exp(-((self.Y - (0.45 * self.X + 550.0)) ** 2) / (2 * 65.0 ** 2))
            flyway_2 = np.exp(-((self.Y - (-0.55 * self.X + 1550.0)) ** 2) / (2 * 65.0 ** 2))

            # Three sheltered canopy gaps / topographic pockets
            pockets = [
                (1000.0, 1000.0, 90.0, 1.3),  # main junction pocket
                (550.0, 800.0, 75.0, 0.9),    # western sheltered pocket
                (1450.0, 1200.0, 75.0, 0.9),  # eastern sheltered pocket
            ]
            shelter = np.zeros_like(self.X)
            for px, py, sigma, weight in pockets:
                shelter += weight * np.exp(-((self.X - px) ** 2 + (self.Y - py) ** 2) / (2 * sigma ** 2))

            self.potential = 0.6 * np.maximum(flyway_1, flyway_2) + shelter

        # Precompute spatial gradients for fast vectorized steering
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
    """1 managed apiary + 9 scattered feral colonies."""
    colonies = np.array([
        [750.0, 900.0],    # Colony 0: nearby managed apiary
        [300.0, 350.0],
        [400.0, 1600.0],
        [1650.0, 350.0],
        [1700.0, 1650.0],
        [1000.0, 250.0],
        [1000.0, 1750.0],
        [250.0, 1050.0],
        [1750.0, 950.0],
        [1350.0, 750.0],
    ])
    # 35% of drones come from the managed apiary; 65% split across feral hives
    weights = np.array([0.35] + [0.65 / (len(colonies) - 1)] * (len(colonies) - 1))
    drone_colonies = rng.choice(len(colonies), size=cfg.n_drones, p=weights)
    return colonies, drone_colonies


def run_regime(regime: str, cfg: SimConfig):
    """
    Run one simulation regime:
      - 'FLYWAY':     landscape funneling only
      - 'ACTIVE_LEK': consexual social attraction only
      - 'HYBRID':     landscape funneling + consexual social locking
    """
    rng = np.random.default_rng(cfg.seed)
    env = SyntheticLandscape(cfg)
    colonies, drone_colonies = build_colonies(rng, cfg)

    # Regime steering weights
    weights_map = {
        "FLYWAY":     {"land": 220.0, "social": 0.0,  "noise": 0.45},
        "ACTIVE_LEK": {"land": 0.0,   "social": 2.2,  "noise": 0.45},
        "HYBRID":     {"land": 180.0, "social": 1.6,  "noise": 0.40},
    }
    w = weights_map[regime]

    # Initialize drones at their natal colonies with random headings
    d_pos = colonies[drone_colonies] + rng.normal(0, 15.0, size=(cfg.n_drones, 2))
    angles = rng.uniform(0, 2 * np.pi, size=cfg.n_drones)
    d_vel = np.column_stack((np.cos(angles), np.sin(angles))) * cfg.drone_speed
    d_infected = rng.random(cfg.n_drones) < cfg.pathogen_prevalence

    # Initialize virgin queens from a focal colony (e.g., colony 9)
    q_pos = np.tile(colonies[9], (cfg.n_queens, 1)) + rng.normal(0, 10.0, size=(cfg.n_queens, 2))
    q_angles = rng.uniform(0, 2 * np.pi, size=cfg.n_queens)
    q_vel = np.column_stack((np.cos(q_angles), np.sin(q_angles))) * cfg.queen_speed
    q_cooldown = np.zeros(cfg.n_queens, dtype=int)
    q_patrilines = [set() for _ in range(cfg.n_queens)]
    q_exposed = np.zeros(cfg.n_queens, dtype=bool)
    mating_events = []  # (x, y, local_drone_count)

    # Track steady-state drone positions (second half of run) & 4 sample trajectories
    steady_positions = []
    sample_tracks = np.zeros((cfg.n_steps, 4, 2))

    margin = 100.0
    for step in range(cfg.n_steps):
        # 1. Landscape force (corridors + shelter)
        f_land = env.sample_gradient(d_pos) * w["land"]
        local_shelter = env.sample_value(d_pos)

        # 2. Social attraction / core orbiting force (vectorized N x N)
        f_social = np.zeros_like(d_pos)
        if w["social"] > 0.0:
            diff = d_pos[None, :, :] - d_pos[:, None, :]          # (N, N, 2)
            dist_sq = np.sum(diff ** 2, axis=2) + 1e-6            # (N, N)
            dist = np.sqrt(dist_sq)

            attract_mask = (dist > cfg.core_repulsion) & (dist < cfg.social_radius)
            repel_mask = (dist > 0.1) & (dist <= cfg.core_repulsion)

            unit_diff = diff / dist[:, :, None]
            attract_vec = np.sum(unit_diff * attract_mask[:, :, None], axis=1)
            repel_vec = -1.8 * np.sum(unit_diff * repel_mask[:, :, None], axis=1)

            n_neighbors = np.sum(attract_mask, axis=1, keepdims=True) + 1e-6
            f_social = w["social"] * (attract_vec / np.sqrt(n_neighbors) + repel_vec)

        # 3. Exploratory noise (higher turning in sheltered pockets mimics looping)
        turn_scale = w["noise"] * (1.0 + 1.4 * local_shelter[:, None])
        f_noise = rng.normal(0, 1.0, size=(cfg.n_drones, 2)) * turn_scale

        # 4. Soft arena boundary repulsion
        f_bound = np.zeros_like(d_pos)
        f_bound[:, 0] += np.where(d_pos[:, 0] < margin, 1.5, 0.0)
        f_bound[:, 0] -= np.where(d_pos[:, 0] > cfg.arena_size - margin, 1.5, 0.0)
        f_bound[:, 1] += np.where(d_pos[:, 1] < margin, 1.5, 0.0)
        f_bound[:, 1] -= np.where(d_pos[:, 1] > cfg.arena_size - margin, 1.5, 0.0)

        # Update drone velocities (constant cruising speed) & positions
        d_vel = d_vel + (f_land + f_social + f_noise + f_bound)
        norms = np.linalg.norm(d_vel, axis=1, keepdims=True) + 1e-8
        d_vel = (d_vel / norms) * cfg.drone_speed
        d_pos = np.clip(d_pos + d_vel * cfg.dt, 0.0, cfg.arena_size)

        sample_tracks[step] = d_pos[:4]
        if step >= cfg.n_steps // 2:
            steady_positions.append(d_pos.copy())

        # 5. Update virgin queens (released after drones establish patterns)
        if step >= cfg.n_steps // 3:
            q_land = env.sample_gradient(q_pos) * (140.0 if cfg.landscape_type == "structured" else 0.0)
            q_noise = rng.normal(0, 0.4, size=(cfg.n_queens, 2))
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

            # Check queen-drone mating encounters
            qd_dist = np.linalg.norm(q_pos[:, None, :] - d_pos[None, :, :], axis=2)
            for qi in range(cfg.n_queens):
                if q_cooldown[qi] > 0 or len(q_patrilines[qi]) >= cfg.max_matings_per_queen:
                    continue
                nearby = np.where(qd_dist[qi] <= cfg.mating_radius)[0]
                if len(nearby) > 0:
                    mate_idx = rng.choice(nearby)
                    q_patrilines[qi].add(int(drone_colonies[mate_idx]))
                    if d_infected[mate_idx]:
                        q_exposed[qi] = True
                    q_cooldown[qi] = cfg.mating_cooldown
                    # Count drones within a 50 m radius to classify Core vs. Flyway
                    local_density = int(np.sum(qd_dist[qi] <= 50.0))
                    mating_events.append((q_pos[qi, 0], q_pos[qi, 1], local_density))

    # --- Telemetry Summary ---
    all_steady = np.vstack(steady_positions)
    hist, _, _ = np.histogram2d(
        all_steady[:, 0], all_steady[:, 1],
        bins=50, range=[[0, cfg.arena_size], [0, cfg.arena_size]]
    )
    peak_bin_density = float(np.max(hist) / len(steady_positions))  # avg drones in peak 40x40m bin
    core_matings = sum(1 for _, _, cnt in mating_events if cnt >= 8)
    pct_core_matings = (100.0 * core_matings / len(mating_events)) if mating_events else 0.0
    mean_patrilines = float(np.mean([len(p) for p in q_patrilines]))
    pathogen_rate = float(100.0 * np.mean(q_exposed))

    return {
        "regime": regime,
        "env": env,
        "colonies": colonies,
        "final_pos": d_pos,
        "steady_hist": hist.T,  # transpose for imshow [y, x]
        "sample_tracks": sample_tracks,
        "mating_events": mating_events,
        "metrics": {
            "peak_drones_per_40m_cell": round(peak_bin_density, 2),
            "total_matings": len(mating_events),
            "pct_matings_in_core": round(pct_core_matings, 1),
            "mean_unique_patrilines": round(mean_patrilines, 2),
            "pct_queens_pathogen_exposed": round(pathogen_rate, 1),
        },
    }


def plot_comparison(results, cfg: SimConfig):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=True, sharey=True)
    extent = [0, cfg.arena_size, 0, cfg.arena_size]

    for ax, res in zip(axes, results):
        # Landscape contours in background
        if cfg.landscape_type == "structured":
            ax.contour(res["env"].X, res["env"].Y, res["env"].potential,
                       levels=5, colors="gray", alpha=0.45, linewidths=0.8)

        # Steady-state drone density heatmap
        ax.imshow(res["steady_hist"], origin="lower", extent=extent,
                  cmap="YlOrRd", alpha=0.75, aspect="equal")

        # Sample drone trajectories
        for i in range(res["sample_tracks"].shape[1]):
            ax.plot(res["sample_tracks"][:, i, 0], res["sample_tracks"][:, i, 1],
                    color="navy", alpha=0.35, linewidth=0.8)

        # Colonies & mating events
        col = res["colonies"]
        ax.scatter(col[0, 0], col[0, 1], c="black", marker="^", s=70, label="Managed Apiary")
        ax.scatter(col[1:, 0], col[1:, 1], c="dimgray", marker="^", s=35, label="Feral Colonies")

        if res["mating_events"]:
            mx, my, _ = zip(*res["mating_events"])
            ax.scatter(mx, my, c="cyan", edgecolors="black", s=22, zorder=5, label="Matings")

        m = res["metrics"]
        ax.set_title(
            f"{res['regime']}\n"
            f"Peak Core: {m['peak_drones_per_40m_cell']} drones | "
            f"Core Matings: {m['pct_matings_in_core']}%\n"
            f"Patrilines: {m['mean_unique_patrilines']} | "
            f"Pathogen Exp: {m['pct_queens_pathogen_exposed']}%",
            fontsize=10,
        )
        ax.set_xlabel("X (meters)")

    axes[0].set_ylabel("Y (meters)")
    axes[2].legend(loc="upper right", fontsize=8, framealpha=0.85)
    fig.suptitle(f"Tier 1 DCA Prototype Comparison ({cfg.landscape_type.capitalize()} Landscape)", fontsize=13)
    plt.tight_layout()
    plt.savefig("dca_tier1_comparison.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    config = SimConfig(landscape_type="structured")  # Change to "featureless" for control test
    regimes = ["FLYWAY", "ACTIVE_LEK", "HYBRID"]
    all_results = []

    print(f"\n--- Running Tier 1 Prototype ({config.landscape_type} landscape) ---")
    for r in regimes:
        out = run_regime(r, config)
        all_results.append(out)
        print(f"{r:11s} -> {out['metrics']}")

    plot_comparison(all_results, config)