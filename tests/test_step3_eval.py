import math

import numpy as np
import pytest
import torch

from celebaflow.conditions import make_y
from celebaflow.step3_eval import has_group, hit_rate, uncond_mismatch, velocity_gap, valtest_reference


def const(c):
    return lambda x, t: torch.full_like(x, c)


class Stub:
    """Field constant in x: c0 + (y . u)^2."""
    def __init__(self, c0, seed):
        self.c0, self.u = c0, torch.randn(80, generator=torch.Generator().manual_seed(seed))

    def __call__(self, x, t, y):
        value = self.c0 if y is None else self.c0 + (y @ self.u) ** 2
        return torch.zeros_like(x) + torch.as_tensor(value).reshape(-1, 1, 1, 1)

    def at(self, literals):
        return self.c0 + float(make_y(literals) @ self.u) ** 2


X0 = torch.zeros(3, 3, 4, 4)
D = 3 * 4 * 4


def test_hit_rate_present_and_absent():
    probs = torch.tensor([[0.9, 0.1], [0.9, 0.9], [0.4, 0.1], [0.6, 0.2]])
    probs = torch.cat([probs, torch.full((4, 38), 0.5)], 1)
    assert hit_rate(probs, {0: True, 1: False}) == 0.5
    assert hit_rate(probs, {0: True}) == 0.75


def test_has_group_and_reference_uses_only_valtest(tmp_path):
    attrs = np.zeros((6, 40), bool)
    attrs[:, 3] = [1, 1, 1, 0, 1, 1]
    attrs[:, 7] = [0, 0, 1, 0, 0, 1]
    split = np.array([0, 1, 2, 2, 1, 0])
    images = np.arange(6, dtype=np.uint8)[:, None, None, None] * np.ones((1, 64, 64, 3), np.uint8)
    np.savez(tmp_path / "d.npz", images=images, attrs=attrs, split=split)
    assert has_group(torch.from_numpy(attrs), {3: True, 7: False}).tolist() == [1, 1, 0, 0, 1, 0]
    ref = valtest_reference(tmp_path / "d.npz", {3: True, 7: False})
    assert ref.shape == (2, 3, 64, 64) and ref[:, 0, 0, 0].tolist() == [1, 4]   # images 0 is train


def test_velocity_gap_constant_fields():
    rows = velocity_gap(const(1.0), const(3.0), const(-1.0), X0, n_steps=4)
    assert len(rows) == 4 and [r["t"] for r in rows] == [0.0, 0.25, 0.5, 0.75]
    for r in rows:
        assert r["gap"] == pytest.approx(2 * math.sqrt(D))
        assert r["relative"] == pytest.approx(0.5)


def test_uncond_mismatch_per_model():
    p3, p7, stage1 = Stub(0.1, 1), Stub(0.7, 2), Stub(2.0, 4)
    terms = [(p3, make_y({3: True})), (p7, make_y({7: False}))]
    rows = uncond_mismatch(terms, stage1, X0, n_steps=2, names=["P3", "P7"])
    assert len(rows) == 4
    r = [r for r in rows if r["model"] == "P7"][0]
    assert r["mismatch"] == pytest.approx(abs(0.7 - 2.0) * math.sqrt(D), rel=1e-5)
    assert r["guidance"] == pytest.approx(abs(p7.at({7: False}) - 0.7) * math.sqrt(D), rel=1e-5)


def test_evaluate_cell_fid_only_with_enough_real_images():
    from celebaflow.step3_eval import evaluate_cell
    rng = np.random.default_rng(0)
    imgs = torch.zeros(300, 3, 64, 64, dtype=torch.uint8)
    probs = torch.full((300, 40), 0.9)
    judge = lambda x: probs[:len(x)]
    features = lambda x: rng.normal(size=(len(x), 8))
    small = evaluate_cell(imgs, {0: True}, judge, features, rng.normal(size=(500, 8)))
    assert small["hit_rate"] == 1.0 and small["n_samples"] == 300 and small["fid"] is None
    assert abs(small["kid"]) < 0.05
    big = evaluate_cell(imgs, {0: False}, judge, features, rng.normal(size=(2000, 8)))
    assert big["hit_rate"] == 0.0 and big["fid"] is not None


def test_evaluate_cell_saves_per_sample_probs(tmp_path):
    from celebaflow.step3_eval import evaluate_cell
    rng = np.random.default_rng(0)
    probs = torch.rand(50, 40)
    evaluate_cell(torch.zeros(50, 3, 64, 64, dtype=torch.uint8), {0: True}, lambda x: probs,
                  lambda x: rng.normal(size=(len(x), 8)), rng.normal(size=(100, 8)), probs_path=tmp_path / "p.npy")
    assert np.allclose(np.load(tmp_path / "p.npy"), probs.numpy(), atol=1e-3)
