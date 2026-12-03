"""Guidance mixing: velocity of a model in one of the four Blond x Male states (cell = 1*A + 2*B)."""
import torch

PAIR_LABELS = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]


def state_velocity(model, state):
    """v(x, t) with the model held in `state` (0 = neither, 1 = A, 2 = B, 3 = AB).

    Works for a 4-state model and for an old 2-label additive model. Same no_grad, bf16 autocast
    and float output as sample.model_velocity, so velocities from either kind are comparable."""
    def v(x, t):
        n = x.shape[0]
        tt = torch.full((n,), float(t), device=x.device)
        if model.n_states:
            y = torch.full((n,), state, dtype=torch.long, device=x.device)
        else:
            y = torch.tensor(PAIR_LABELS[state], device=x.device).expand(n, -1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x, tt, y).float()
    return v
