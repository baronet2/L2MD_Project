import pytest
import torch

from celebaflow.step3_velocity import field_stats, guidance_fields, trajectory_stats

LITS = {3: True, 7: False, 12: True}


class Stub:
    """Field linear in y (so J = P exactly, as the literal encodings add up), plus an optional
    interaction (y . u)^2 along a fixed direction that makes J differ from P."""
    def __init__(self, interaction=0.0):
        g = torch.Generator().manual_seed(0)
        self.B, self.u, self.e = torch.randn(80, 48, generator=g), torch.randn(80, generator=g), torch.randn(48, generator=g)
        self.interaction = interaction

    def __call__(self, x, t, y):
        field = y @ self.B + self.interaction * (y @ self.u)[:, None] ** 2 * self.e
        return x * 0 + field.reshape(-1, 3, 4, 4)


X = torch.randn(5, 3, 4, 4)


def test_additive_model_has_no_gap():
    _, joint, singles = guidance_fields(Stub(), LITS, X, 0.5)
    s = field_stats(joint, singles)
    assert s["relative"] == pytest.approx(0, abs=1e-5) and s["cos"] == pytest.approx(1, abs=1e-5)


def test_interaction_shows_as_gap():
    _, joint, singles = guidance_fields(Stub(interaction=1.0), LITS, X, 0.5)
    s = field_stats(joint, singles)
    assert s["relative"] > 0.01 and s["norm_diff"] > 0


def test_trajectory_records_every_step_and_methods_agree_without_interaction():
    rows = {m: trajectory_stats(Stub(), LITS, m, 2.0, X, n_steps=4) for m in ("product", "joint")}
    assert [r["t"] for r in rows["joint"]] == [0, 0.25, 0.5, 0.75]
    assert rows["joint"][-1]["norm_joint"] == pytest.approx(rows["product"][-1]["norm_joint"], rel=1e-5)
