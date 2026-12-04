"""Guidance mixing: velocity of a model in one of the four Blond x Male states (cell = 1*A + 2*B)."""
import numpy as np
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


def terms(model, x, t):
    """Return (v0, J, P): the unguided velocity, joint guidance and product-of-marginals guidance.

    J = v(AB) - v(∅) and P = (v(A) - v(∅)) + (v(B) - v(∅)); each step costs four network passes."""
    v0 = state_velocity(model, 0)(x, t)
    v1 = state_velocity(model, 1)(x, t)
    v2 = state_velocity(model, 2)(x, t)
    v3 = state_velocity(model, 3)(x, t)
    return v0, v3 - v0, (v1 - v0) + (v2 - v0)


def mix_velocity(model, w, lam):
    """v(x, t) = v0 + w * (lam(t) * J + (1 - lam(t)) * P). `lam` is a float or a function of float t."""
    def v(x, t):
        # Fixed lam of exactly 0 or 1 needs fewer network passes than the general four.
        if not callable(lam) and lam == 0.0:
            v0 = state_velocity(model, 0)(x, t)
            P = (state_velocity(model, 1)(x, t) - v0) + (state_velocity(model, 2)(x, t) - v0)
            return v0 + w * P
        if not callable(lam) and lam == 1.0:
            v0 = state_velocity(model, 0)(x, t)
            return v0 + w * (state_velocity(model, 3)(x, t) - v0)
        v0, J, P = terms(model, x, t)
        l = lam(float(t)) if callable(lam) else lam
        return v0 + w * (l * J + (1 - l) * P)
    return v


def schedule_from_grid(ts, lams):
    """Piecewise-linear lam(t) through (ts, lams); held at the end values outside the grid."""
    def lam(t):
        return float(np.interp(t, ts, lams))
    return lam


# Guidance methods to compare. The float is the fixed lam; None marks a schedule defined elsewhere.
METHODS: dict[str, float | None] = {
    "product": 0.0,
    "joint": 1.0,
    "mix0.25": 0.25,
    "mix0.5": 0.5,
    "mix0.75": 0.75,
    "mix1.5": 1.5,
    "theory_const": None,
    "theory_sched": None,
}

# Constant lam on a fine grid, plus the two theory methods.
FINE_LAMS = [i / 8 for i in range(13)] + [1.75, 2.0]
FINE_METHODS: dict[str, float | None] = {f"lam{l:g}": l for l in FINE_LAMS} | {"theory_const": None, "theory_sched": None}
