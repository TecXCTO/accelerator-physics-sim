"""

Run streamlit run app.py (or deploy it free on Streamlit Community Cloud so recruiters can test it live).
"""


import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from src.quench_solver import REBCOQuenchSimulator
from src.l1_track_finder import FixedPointL1Tracker

st.set_page_config(
    page_title="Accelerator Physics & L1 Trigger Sim",
    layout="wide",
)

st.title("⚛️ Accelerator Physics & FPGA L1 Trigger Simulator")
st.markdown(
    "Interactive engineering sandbox for **REBCO HTS Magnet Quench Protection** "
    "and **Fixed-Point FPGA L1 Track Reconstruction**."
)

tab1, tab2 = st.tabs([
    "🧲 REBCO Quench Protection Solver",
    "📡 FPGA Fixed-Point L1 Track Finder"
])

# ==========================================
# TAB 1: REBCO Quench Solver
# ==========================================
with tab1:
    col_ctrl, col_plot = st.columns([1, 2.2])

    with col_ctrl:
        st.subheader("Magnet & Protection Parameters")
        j0_input = st.slider("Current Density J₀ (A/mm²)", 200, 900, 600, step=25)
        t_det_ms = st.slider("Detection + Heater Delay (ms)", 5, 60, 25, step=5)
        r_dump = st.slider("Dump Resistor (Ω)", 0.20, 1.50, 0.65, step=0.05)
        cliq_on = st.checkbox("Enable CLIQ Active Quench System", value=True)

        sim = REBCOQuenchSimulator("configs/magnet_rebco.yaml")
        sim.J0 = j0_input * 1e6
        sim.t_det = t_det_ms / 1000.0
        sim.R_dump = r_dump
        sim.cliq = cliq_on

        res = sim.simulate(t_end=0.35)

        st.metric(
            label="Peak Hotspot Temperature",
            value=f"{res['max_temp_k']:.1f} K",
            delta="SAFE (< 250 K)" if res["safe"] else "DELAMINATION RISK (> 250 K)",
            delta_color="normal" if res["safe"] else "inverse",
        )

    with col_plot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

        ax1.plot(res["time_ms"], res["temp_k"], color="#d95f02", lw=2.5, label="Hotspot T(t)")
        ax1.axhline(250.0, color="red", ls="--", lw=1.2, label="Delamination Limit (250 K)")
        ax1.axvline(t_det_ms, color="gray", ls=":", label="Protection Trip")
        ax1.set_title("Hotspot Temperature Evolution")
        ax1.set_xlabel("Time (ms)")
        ax1.set_ylabel("Temperature (K)")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(res["time_ms"], res["current_density_a_mm2"], color="#1b9e77", lw=2.5)
        ax2.set_title("Current Density Decay J(t)")
        ax2.set_xlabel("Time (ms)")
        ax2.set_ylabel("Current Density (A/mm²)")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig)

# ==========================================
# TAB 2: FPGA Fixed-Point L1 Track Finder
# ==========================================
with tab2:
    col_ctrl2, col_plot2 = st.columns([1, 2.2])

    with col_ctrl2:
        st.subheader("Firmware & Pile-Up Settings")
        frac_bits = st.slider("Fixed-Point Fractional Bits (Q6.N)", 6, 16, 12, step=1)
        n_tracks = st.slider("True Charged Tracks", 2, 10, 5, step=1)
        n_noise = st.slider("Pile-Up Background Hits", 10, 150, 60, step=10)

        radii = [0.23, 0.36, 0.51, 0.69, 0.89, 1.08]
        tracker = FixedPointL1Tracker(layer_radii_m=radii, b_field_t=3.8, frac_bits=frac_bits)
        hits = tracker.generate_synthetic_event(n_tracks=n_tracks, n_noise_hits=n_noise)
        candidates = tracker.hough_transform_candidates(hits)
        fits = [tracker.kalman_fit_fixed_point(c, hits) for c in candidates]
        valid_fits = [f for f in fits if f["chi2"] < 25.0]

        st.metric("Hough Candidates Found", len(candidates))
        st.metric("Valid Kalman Fits (χ² < 25)", len(valid_fits))
        st.caption(f"Quantization Step (LSB): $2^{{-{frac_bits}}} = {2**(-frac_bits):.6f}$")

    with col_plot2:
        fig2, ax = plt.subplots(figsize=(6.2, 6.2))
        x_hits = hits[:, 0] * np.cos(hits[:, 1])
        y_hits = hits[:, 0] * np.sin(hits[:, 1])
        ax.scatter(x_hits, y_hits, s=22, color="gray", alpha=0.65, label="Detector Hits")

        theta = np.linspace(0, 2 * np.pi, 200)
        for r in radii:
            ax.plot(r * np.cos(theta), r * np.sin(theta), color="lightgray", lw=0.7, ls="--")

        r_grid = np.linspace(0.0, 1.12, 100)
        for idx, fit in enumerate(valid_fits[:8]):
            phi_traj = fit["phi0"] - (0.15 * tracker.B * fit["q_over_pt"]) * r_grid
            ax.plot(
                r_grid * np.cos(phi_traj),
                r_grid * np.sin(phi_traj),
                lw=2.0,
                label="Reconstructed L1 Track" if idx == 0 else None,
            )

        ax.set_title(f"Transverse XY View (Q6.{frac_bits} Fixed-Point Fit)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

        plt.tight_layout()
        st.pyplot(fig2)
