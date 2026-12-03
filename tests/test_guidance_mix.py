import torch

from celebaflow.guidance_mix import state_velocity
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
