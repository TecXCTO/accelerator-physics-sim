"""

Python Simulation Script: REBCO Quench Curve & SMEFT Di-Higgs Scaling

This self-contained Python script computes and plots (1) the adiabatic hotspot temperature rise T(t) of a copper-stabilized REBCO tape during a quench, and (2) the destructive interference cross-section scaling \(\sigma(\kappa_\lambda)/\sigma_{\text{SM}}\) for gg → HH at 14 TeV.
"""




import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

# ==========================================
# PART 1: REBCO Quench Hotspot Simulation
# ==========================================
# Material & Magnet Parameters
J0 = 600e6          # Engineering current density: 600 A/mm^2 = 6e8 A/m^2
t_detect = 0.030    # Detection + heater firing delay: 30 ms
tau_dump = 0.140    # Energy extraction decay constant: 140 ms

# Simplified temperature-dependent C(T)/rho(T) lookup for 50% Cu-stabilized REBCO
# T in Kelvin, Gamma (MIITs) in 10^12 A^2*s/m^4
T_table = np.array([20, 40, 60, 80, 100, 150, 200, 250, 300, 350])
Gamma_table = np.array([0.0, 4.5, 11.2, 17.5, 22.8, 31.4, 36.8, 41.0, 44.5, 47.6]) * 1e12

t = np.linspace(0, 0.5, 1000)  # 0 to 500 ms
J_t = np.where(t < t_detect, J0, J0 * np.exp(-(t - t_detect) / tau_dump))

# Compute accumulated MIITs integral: \int J(t)^2 dt
miits_t = cumulative_trapezoid(J_t**2, t, initial=0)
T_hotspot = np.interp(miits_t, Gamma_table, T_table)

# ==========================================
# PART 2: SMEFT Di-Higgs Cross-Section Scaling
# ==========================================
kappa_lambda = np.linspace(-2.0, 6.0, 400)
# NLO/NNLO parameterized ratio at sqrt(s) = 14 TeV
sigma_ratio = 2.09 - 1.40 * kappa_lambda + 0.31 * (kappa_lambda**2)

# ==========================================
# Plotting Both Curves
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

# Plot 1: REBCO Hotspot Temperature
ax1.plot(t * 1000, T_hotspot, color="#d95f02", lw=2.5, label="Hotspot Temp T(t)")
ax1.axhline(250, color="red", ls="--", lw=1.2, label="Delamination Limit (~250 K)")
ax1.axvline(t_detect * 1000, color="gray", ls=":", label="Protection Trip (30 ms)")
ax1.set_title("REBCO Quench Hotspot Evolution (J0 = 600 A/mm²)")
ax1.set_xlabel("Time after Quench Initiation (ms)")
ax1.set_ylabel("Hotspot Temperature (K)")
ax1.grid(True, alpha=0.3)
ax1.legend()

# Plot 2: SMEFT Di-Higgs Interference
ax2.plot(kappa_lambda, sigma_ratio, color="#1b9e77", lw=2.5, label=r"$\sigma(gg \to HH) / \sigma_{SM}$")
ax2.scatter([1.0], [1.0], color="black", zorder=5, label=r"Standard Model ($\kappa_\lambda = 1$)")
ax2.scatter([2.26], [2.09 - 1.40*2.26 + 0.31*(2.26**2)], color="purple", zorder=5,
            label=r"Max Destructive Interference ($\kappa_\lambda \approx 2.26$)")
ax2.set_title(r"Di-Higgs Cross-Section Scaling vs. $\kappa_\lambda$ (14 TeV)")
ax2.set_xlabel(r"Trilinear Coupling Modifier ($\kappa_\lambda$)")
ax2.set_ylabel(r"Normalized Cross-Section ($\sigma / \sigma_{SM}$)")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.show()
