import numpy as np
import torch

from celebaflow.fid import kid, kid_bootstrap_se, kid_full
from celebaflow.guidance_mix import mix_velocity, terms
from celebaflow.pair_mix_eval import nn_ratio
from tests.test_guidance_mix import stub_model


def test_kid_full_matches_subset_kid_when_equal_size():
    rng = np.random.default_rng(0)
    f1, f2 = rng.normal(size=(300, 16)), rng.normal(0.3, 1, size=(300, 16))
    assert np.isclose(kid_full(f1, f2), kid(f1, f2, n_sub=1, sub=300))


def test_kid_full_zero_for_same_distribution():
    rng = np.random.default_rng(1)
    f1, f2 = rng.normal(size=(2000, 8)), rng.normal(size=(2000, 8))
    assert abs(kid_full(f1, f2)) < 3 * kid_bootstrap_se(f1, f2)


def test_nn_ratio_memorized():
    rng = np.random.default_rng(2)
    train, val = rng.normal(size=(100, 8)), rng.normal(size=(50, 8))
    assert nn_ratio(train[:40], train, val) < 1e-6


def test_fast_paths_equal_general_formula():
    m = stub_model()
    x = torch.randn(2, 3, 4, 4)
    v0, J, P = terms(m, x, 0.3)
    for lam in (0.0, 1.0):
        want = v0 + 2.0 * (lam * J + (1 - lam) * P)
        assert torch.allclose(mix_velocity(m, 2.0, lam)(x, 0.3), want)
