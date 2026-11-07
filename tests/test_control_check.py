import numpy as np

from celebaflow.control_check import mean_abs_phi, split_stats


def test_copied_labels_keep_all_correlation():
    rng = np.random.default_rng(0)
    a = rng.random(5000) < 0.5
    real = np.stack([a, a ^ (rng.random(5000) < 0.1), rng.random(5000) < 0.3], 1)
    s = split_stats(real.astype(float), real, real)
    assert s["accuracy"] == 1.0 and abs(s["attenuation"] - 1) < 1e-9


def test_independent_resampling_attenuates():
    rng = np.random.default_rng(0)
    a = rng.random(20000) < 0.5
    real = np.stack([a, a], 1)
    probs = np.where(real, 0.7, 0.3)                    # a soft teacher
    sampled = rng.random(probs.shape) < probs
    assert abs(mean_abs_phi(real) - 1) < 1e-9
    assert 0.1 < split_stats(probs, sampled, real)["attenuation"] < 0.25   # expected 0.4 ** 2 = 0.16
