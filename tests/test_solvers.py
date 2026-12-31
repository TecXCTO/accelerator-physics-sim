import numpy as np
from src.quench_solver import REBCOQuenchSimulator
from src.l1_track_finder import FixedPointL1Tracker


def test_rebco_quench_protection_safety():
    sim = REBCOQuenchSimulator("configs/magnet_rebco.yaml")
    res = sim.simulate(t_end=0.35)
    assert res["max_temp_k"] > 20.0
    assert res["max_temp_k"] < 250.0
    assert res["safe"] is True


def test_l1_tracker_reconstructs_synthetic_tracks():
    radii = [0.23, 0.36, 0.51, 0.69, 0.89, 1.08]
    tracker = FixedPointL1Tracker(layer_radii_m=radii, b_field_t=3.8, frac_bits=12)
    hits = tracker.generate_synthetic_event(n_tracks=4, n_noise_hits=40)
    candidates = tracker.hough_transform_candidates(hits)
    assert len(candidates) >= 4

    fits = [tracker.kalman_fit_fixed_point(c, hits) for c in candidates]
    valid_fits = [f for f in fits if f["chi2"] < 25.0]
    assert len(valid_fits) >= 4
    assert np.isfinite(valid_fits[0]["q_over_pt"])

