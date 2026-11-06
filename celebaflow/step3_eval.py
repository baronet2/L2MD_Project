"""Step 3, Task 6: evaluate product vs joint guidance.

Per cell (design, method, group, w): hit rate under the t = 1 judge classifier, and KID (FID when the group
has >= 2,000 real images) against the group's val+test images.
Trajectory diagnostics at w = 1:
- velocity_gap: ||v_product - v_joint|| relative to ||v_joint - v_u|| along the product's trajectory;
- uncond_mismatch (design c): ||M(0) - v_u|| of each separately trained model M relative to its guidance
  term ||M(y) - M(0)||, along that method's trajectory.
"""
import numpy as np
import torch

from celebaflow.data import SPLITS
from celebaflow.sample import model_velocity
from celebaflow.step3_sample import velocity


def hit_rate(probs, literals):
    """Fraction of samples on which the judge's p > 0.5 for every literal (p < 0.5 for an absent one)."""
    ok = [probs[:, a] > 0.5 if value else probs[:, a] < 0.5 for a, value in literals.items()]
    return float(torch.stack(ok, 1).all(1).float().mean())


def has_group(attrs, literals):
    """(N,) bool: the images whose labels match every literal."""
    return torch.stack([attrs[:, a] == value for a, value in literals.items()], 1).all(1)


def valtest_reference(data, literals):
    """uint8 (N, 3, 64, 64) val+test images of the group: the KID / FID reference, never training images."""
    d = np.load(data)
    valtest = np.isin(d["split"], [SPLITS["val"], SPLITS["test"]])
    keep = valtest & has_group(torch.from_numpy(d["attrs"]), literals).numpy()
    return torch.from_numpy(d["images"][keep]).permute(0, 3, 1, 2).contiguous()


def mean_norm(v):
    return float(v.flatten(1).norm(dim=1).mean())


@torch.no_grad()
def velocity_gap(v_product, v_joint, v_uncond, x0, n_steps=100):
    """Euler-integrate the product field from x0; at each step, mean ||v_product - v_joint|| and its size
    relative to mean ||v_joint - v_u|| (the joint's guidance term)."""
    rows, x, dt = [], x0.clone(), 1.0 / n_steps
    for i in range(n_steps):
        t = i * dt
        vp, vj, vu = v_product(x, t), v_joint(x, t), v_uncond(x, t)
        gap, guidance = mean_norm(vp - vj), mean_norm(vj - vu)
        rows.append({"t": t, "gap": gap, "guidance": guidance, "relative": gap / guidance})
        x = x + dt * vp
    return rows


@torch.no_grad()
def uncond_mismatch(terms, base, x0, n_steps=100, names=None):
    """Design (c): along the w = 1 trajectory of velocity(terms, 1, base), for each term's model M,
    mean ||M(0) - base|| (mismatch) and mean ||M(y) - M(0)|| (its guidance term)."""
    names = names or [str(i) for i in range(len(terms))]
    vfn = velocity(terms, 1.0, base)
    rows, x, dt = [], x0.clone(), 1.0 / n_steps
    for i in range(n_steps):
        t = i * dt
        vb = model_velocity(base)(x, t)
        for name, (model, y) in zip(names, terms):
            v0 = model_velocity(model, torch.zeros_like(y, device=x.device))(x, t)
            vy = model_velocity(model, y.to(x.device))(x, t)
            rows.append({"t": t, "model": name, "mismatch": mean_norm(v0 - vb), "guidance": mean_norm(vy - v0)})
        x = x + dt * vfn(x, t)
    return rows
