import numpy as np


class FixedPointL1Tracker:
    """Simulates FPGA Hough Transform + 18-bit fixed-point Kalman Filter track fitting."""

    def __init__(self, layer_radii_m: list[float], b_field_t: float = 3.8, frac_bits: int = 12):
        self.radii = np.array(layer_radii_m)
        self.B = b_field_t
        self.scale = 1 << frac_bits  # Fixed-point scaling factor (Q6.12)

    def _quantize(self, val: np.ndarray | float) -> np.ndarray | float:
        return np.round(val * self.scale) / self.scale

    def generate_synthetic_event(self, n_tracks: int = 5, n_noise_hits: int = 80) -> np.ndarray:
        rng = np.random.default_rng(42)
        hits = []
        # Generate true charged tracks: phi(r) = phi0 - (0.3 * B * q / (2 * pt)) * r
        for _ in range(n_tracks):
            pt = rng.uniform(2.0, 50.0)
            q = rng.choice([-1.0, 1.0])
            phi0 = rng.uniform(-np.pi, np.pi)
            inv_r_curv = (0.3 * self.B * q) / (2.0 * pt)
            for r in self.radii:
                phi = phi0 - inv_r_curv * r + rng.normal(0, 0.0005)
                hits.append([r, phi])
        # Add random pile-up background hits
        for _ in range(n_noise_hits):
            r = rng.choice(self.radii)
            phi = rng.uniform(-np.pi, np.pi)
            hits.append([r, phi])
        return np.array(hits)

    def hough_transform_candidates(self, hits: np.ndarray, bins_qpt: int = 64, bins_phi: int = 128) -> list[tuple]:
        qpt_grid = np.linspace(-0.5, 0.5, bins_qpt)
        phi_edges = np.linspace(-np.pi, np.pi, bins_phi + 1)
        accumulator = np.zeros((bins_qpt, bins_phi), dtype=int)

        for r, phi in hits:
            # Linearized curvature relation: phi0 = phi + (0.15 * B * q_over_pt) * r
            phi0_proj = phi + (0.15 * self.B * qpt_grid) * r
            phi_idx = np.digitize(phi0_proj, phi_edges) - 1
            valid = (phi_idx >= 0) & (phi_idx < bins_phi)
            accumulator[np.where(valid)[0], phi_idx[valid]] += 1

        # Trigger threshold: >= 5 of 6 silicon layers hit
        peaks = np.argwhere(accumulator >= len(self.radii) - 1)
        return [(qpt_grid[i], 0.5 * (phi_edges[j] + phi_edges[j + 1])) for i, j in peaks]

    def kalman_fit_fixed_point(self, candidate: tuple, hits: np.ndarray) -> dict:
        q_pt_est, phi0_est = self._quantize(candidate[0]), self._quantize(candidate[1])
        # State vector x = [q/pt, phi0], quantized covariance P
        x = np.array([q_pt_est, phi0_est])
        P = self._quantize(np.diag([0.05, 0.01]))
        R_meas = self._quantize(1e-6)
        chi2 = 0.0

        for r in self.radii:
            layer_hits = hits[np.isclose(hits[:, 0], r)]
            if len(layer_hits) == 0:
                continue
            H = self._quantize(np.array([-0.15 * self.B * r, 1.0]))
            phi_pred = self._quantize(H @ x)
            # Associate closest hit within road window
            residuals = layer_hits[:, 1] - phi_pred
            best_idx = np.argmin(np.abs(residuals))
            res = self._quantize(residuals[best_idx])
            if abs(res) > 0.015:
                continue

            # Pre-computed BRAM LUT equivalent for 1 / S
            S = self._quantize(H @ P @ H.T + R_meas)
            inv_S = self._quantize(1.0 / max(S, 1e-7))
            K = self._quantize((P @ H.T) * inv_S)

            x = self._quantize(x + K * res)
            P = self._quantize((np.eye(2) - np.outer(K, H)) @ P)
            chi2 += float((res**2) * inv_S)

        return {"q_over_pt": float(x[0]), "phi0": float(x[1]), "chi2": chi2}


if __name__ == "__main__":
    tracker = FixedPointL1Tracker([0.23, 0.36, 0.51, 0.69, 0.89, 1.08])
    event_hits = tracker.generate_synthetic_event()
    candidates = tracker.hough_transform_candidates(event_hits)
    fitted = [tracker.kalman_fit_fixed_point(c, event_hits) for c in candidates]
    print(f"Found {len(fitted)} L1 track candidates. Sample fit: {fitted[0] if fitted else 'None'}")
