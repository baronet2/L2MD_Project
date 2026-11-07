import pytest
import torch

from celebaflow.sample import euler
from celebaflow.step3_sample import guidance_terms, velocity
from celebaflow.step3_velocity import field_stats, guidance_fields, trajectory_stats

LITS = {3: True, 7: False, 12: True}


class Stub:
    """Field linear in y (so J = P exactly, as the literal encodings add up), plus an optional
    interaction (y . u)^2 along a fixed direction that makes J differ from P; x enters so trajectories matter."""
    def __init__(self, interaction=0.0):
        g = torch.Generator().manual_seed(0)
        self.B, self.u, self.e = torch.randn(80, 48, generator=g), torch.randn(80, generator=g), torch.randn(48, generator=g)
        self.interaction = interaction

    def __call__(self, x, t, y):
        field = y @ self.B + self.interaction * (y @ self.u)[:, None] ** 2 * self.e
        return -0.5 * x + field.reshape(-1, 3, 4, 4)


X = torch.randn(5, 3, 4, 4)


def test_additive_model_has_no_gap():
    _, joint, singles = guidance_fields(Stub(), LITS, X, 0.5)
    s = field_stats(joint, singles)
    assert s["relative"] == pytest.approx(0, abs=1e-5) and s["cos"] == pytest.approx(1, abs=1e-5)


def test_interaction_shows_as_gap():
    _, joint, singles = guidance_fields(Stub(interaction=1.0), LITS, X, 0.5)
    s = field_stats(joint, singles)
    assert s["relative"] > 0.01 and s["norm_diff"] > 0


@pytest.mark.parametrize("method", ["product", "joint"])
def test_trajectory_follows_the_evaluation_sampler(method):
    model = Stub(interaction=1.0)
    rows, x = trajectory_stats(model, LITS, method, 2.0, X, n_steps=4)
    assert [r["t"] for r in rows] == [0, 0.25, 0.5, 0.75]
    expected = euler(velocity(guidance_terms({"cond": model}, LITS, method), 2.0), X, 4)
    assert torch.allclose(x, expected, atol=1e-5)
