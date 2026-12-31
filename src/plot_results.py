import os
import matplotlib.pyplot as plt
import numpy as np
from src.quench_solver import REBCOQuenchSimulator
from src.l1_track_finder import FixedPointL1Tracker


def generate_plots(output_dir: str = "assets"):
    os.makedirs(output_dir, exist_ok=True)

    # 1. REBCO Quench Curve
    sim = REBCOQuenchSimulator("configs/magnet_rebco.yaml")
    res = sim.simulate(t_end=0.35)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(res["time_ms"], res["temp_k"], color="#d95f02", lw=2.5, label="Hotspot Temp T(t)")
    ax1.axhline(250.0, color="red", ls="--", lw=1.2, label="Delamination Limit (250 K)")
    ax1.set_title("REBCO Quench Protection Curve (CLIQ Enabled)")
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Temperature (K)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # 2. L1 Track-Finder Reconstructed Hits & Hough Candidates
    radii = [0.23, 0.36, 0.51, 0.69, 0.89, 1.08]
    tracker = FixedPointL1Tracker(layer_radii_m=radii, b_field_t=3.8, frac_bits=12)
    hits = tracker.generate_synthetic_event(n_tracks=5, n_noise_hits=60)
    candidates = tracker.hough_transform_candidates(hits)
    fits = [tracker.kalman_fit_fixed_point(c, hits) for c in candidates]

    # Convert (r, phi) to Cartesian (x, y) for visualization
    x_hits = hits[:, 0] * np.cos(hits[:, 1])
    y_hits = hits[:, 0] * np.sin(hits[:, 1])
    ax2.scatter(x_hits, y_hits, s=18, color="gray", alpha=0.6, label="Silicon Hits (Signal + Pile-up)")

    r_grid = np.linspace(0.0, 1.15, 100)
    for idx, fit in enumerate(fits[:5]):
        phi_traj = fit["phi0"] - (0.15 * tracker.B * fit["q_over_pt"]) * r_grid
        ax2.plot(
            r_grid * np.cos(phi_traj),
            r_grid * np.sin(phi_traj),
            lw=1.8,
            label="L1 Kalman Fit" if idx == 0 else None,
        )

    ax2.set_title("FPGA L1 Fixed-Point Track Reconstruction (XY View)")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    out_path = os.path.join(output_dir, "simulation_summary.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved diagnostic plot to {out_path}")


if __name__ == "__main__":
    generate_plots()
