import numpy as np
import yaml
from scipy.integrate import solve_ivp


class REBCOQuenchSimulator:
    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        self.J0 = self.cfg["operation"]["engineering_current_density_a_mm2"] * 1e6
        self.T0 = self.cfg["operation"]["operating_temp_k"]
        self.L = self.cfg["operation"]["inductance_h"]
        self.t_det = self.cfg["protection"]["detection_delay_s"]
        self.R_dump = self.cfg["protection"]["dump_resistor_ohm"]
        self.cliq = self.cfg["protection"]["cliq_enabled"]

    @staticmethod
    def _copper_props(T: float) -> tuple[float, float]:
        # Approximate volumetric heat capacity C(T) [J/(m^3*K)] and resistivity rho(T) [Ohm*m]
        T_clipped = np.clip(T, 4.0, 400.0)
        C_v = 8960.0 * (0.002 * T_clipped**2 / (1.0 + 0.005 * T_clipped**2) * 385.0)
        rho = 1.5e-10 + 6.8e-11 * max(0.0, T_clipped - 20.0)
        return max(C_v, 500.0), rho

    def _current_density(self, t: float) -> float:
        if t < self.t_det:
            return self.J0
        tau = self.L / self.R_dump
        if self.cliq:
            tau *= 0.65  # CLIQ accelerates normal-zone volume growth and current decay
        return self.J0 * np.exp(-(t - self.t_det) / tau)

    def simulate(self, t_end: float = 0.4) -> dict:
        def ode(t, y):
            T = y[0]
            J = self._current_density(t)
            C_v, rho = self._copper_props(T)
            dT_dt = (rho * (J**2)) / C_v
            return [dT_dt]

        sol = solve_ivp(ode, [0.0, t_end], [self.T0], max_step=1e-4)
        J_vals = np.array([self._current_density(ti) for ti in sol.t])
        return {
            "time_ms": sol.t * 1000.0,
            "temp_k": sol.y[0],
            "current_density_a_mm2": J_vals / 1e6,
            "max_temp_k": float(np.max(sol.y[0])),
            "safe": float(np.max(sol.y[0])) < self.cfg["conductor"]["delamination_limit_k"],
        }


if __name__ == "__main__":
    sim = REBCOQuenchSimulator("configs/magnet_rebco.yaml")
    res = sim.simulate()
    print(f"Peak Hotspot Temp: {res['max_temp_k']:.1f} K | Safe: {res['safe']}")
