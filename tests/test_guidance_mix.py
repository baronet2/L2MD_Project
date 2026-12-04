import numpy as np
import torch

from celebaflow.guidance_mix import FINE_LAMS, FINE_METHODS, METHODS, mix_velocity, schedule_from_grid, state_velocity, terms
from celebaflow.sample import model_velocity
from celebaflow.unet import UNet


def randomize_zero_init(model):
    """Residual-branch and output convs start at zero, which would hide any dependence on the label."""
    with torch.no_grad():
        for p in model.parameters():
            if not p.any():
                p.normal_(std=0.1)


def test_state_velocity_old_pair_model():
    m = UNet(2, ch=32).eval()
    randomize_zero_init(m)
    x = torch.randn(2, 3, 64, 64)
    got = state_velocity(m, 3)(x, 0.5)
    want = model_velocity(m, torch.tensor([1., 1.]))(x, 0.5)
    assert torch.equal(got, want)


def test_state_velocity_new_model_uses_state_row():
    m = UNet(n_states=4, ch=32).eval()
    randomize_zero_init(m)
    x = torch.randn(2, 3, 64, 64)
    got = state_velocity(m, 2)(x, 0.5)
    with torch.no_grad():
        want = m(x, torch.full((2,), 0.5), torch.full((2,), 2)).float()
    assert torch.equal(got, want)
    assert not torch.equal(got, state_velocity(m, 1)(x, 0.5))


class StubStateModel(torch.nn.Module):
    """Velocity is a fixed vector per state, so every term of the mix is known exactly."""

    n_states = 4

    def __init__(self, c):
        super().__init__()
        self.c = c  # shape (4, 3, 1, 1)

    def forward(self, x, t, y):
        return self.c[y].expand_as(x)


def stub_model():
    torch.manual_seed(0)
    return StubStateModel(torch.randn(4, 3, 1, 1))


def test_terms_match_state_differences():
    m = stub_model()
    c = m.c
    x = torch.randn(2, 3, 4, 4)
    v0, J, P = terms(m, x, 0.3)
    assert torch.allclose(v0, c[0].expand_as(x))
    assert torch.allclose(J, (c[3] - c[0]).expand_as(x))
    assert torch.allclose(P, ((c[1] - c[0]) + (c[2] - c[0])).expand_as(x))


def test_mix_lambda_zero_is_product_guidance():
    m = stub_model()
    c = m.c
    x = torch.randn(2, 3, 4, 4)
    got = mix_velocity(m, 1.5, 0.0)(x, 0.3)
    want = c[0] + 1.5 * ((c[1] - c[0]) + (c[2] - c[0]))
    assert torch.allclose(got, want.expand_as(x))


def test_mix_lambda_one_is_joint_guidance():
    m = stub_model()
    c = m.c
    x = torch.randn(2, 3, 4, 4)
    got = mix_velocity(m, 1.5, 1.0)(x, 0.3)
    want = c[0] + 1.5 * (c[3] - c[0])
    assert torch.allclose(got, want.expand_as(x))


def test_mix_lambda_half_is_average_of_joint_and_product():
    m = stub_model()
    x = torch.randn(2, 3, 4, 4)
    half = mix_velocity(m, 1.5, 0.5)(x, 0.3)
    joint = mix_velocity(m, 1.5, 1.0)(x, 0.3)
    product = mix_velocity(m, 1.5, 0.0)(x, 0.3)
    assert torch.allclose(half, (joint + product) / 2)


def test_mix_callable_lambda_uses_time():
    m = stub_model()
    x = torch.randn(2, 3, 4, 4)
    v = mix_velocity(m, 1.5, lambda t: t)
    assert torch.allclose(v(x, 0.0), mix_velocity(m, 1.5, 0.0)(x, 0.0))
    assert torch.allclose(v(x, 1.0), mix_velocity(m, 1.5, 1.0)(x, 1.0))


def test_schedule_from_grid_interpolates_and_holds_ends():
    lam = schedule_from_grid(np.array([0.25, 0.75]), np.array([0.2, 0.6]))
    assert lam(0.0) == 0.2
    assert lam(0.5) == 0.4
    assert lam(1.0) == 0.6
    assert isinstance(lam(0.5), float)


def test_methods_table_has_expected_entries():
    assert METHODS["product"] == 0.0
    assert METHODS["joint"] == 1.0
    assert METHODS["mix0.5"] == 0.5
    assert METHODS["theory_const"] is None
    assert METHODS["theory_sched"] is None


def test_fine_methods():
    assert len(FINE_METHODS) == 17
    assert FINE_METHODS["lam0"] == 0.0 and FINE_METHODS["lam2"] == 2.0
    assert FINE_METHODS["lam0.125"] == 0.125 and FINE_METHODS["lam1.75"] == 1.75
    assert np.allclose(np.diff(FINE_LAMS[:13]), 0.125) and FINE_LAMS[12] == 1.5


def test_lam_two_is_not_shortcut():
    m = stub_model()
    x = torch.randn(2, 3, 4, 4)
    v0, J, P = terms(m, x, 0.3)
    assert torch.allclose(mix_velocity(m, 2.0, 2.0)(x, 0.3), v0 + 2.0 * (2.0 * J - P))
