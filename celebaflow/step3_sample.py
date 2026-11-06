"""Step-3 guided velocity fields: product vs joint guidance, for the three training designs.

Every method is   v = base + w * sum_i (M_i(y_i) - M_i(0)),
one term per condition, each difference taken inside one model M_i:
- product: one term per literal of the group, y_i = that literal alone;
- joint:   one term, y = all literals of the group;
- single:  the product of a one-literal group.
In designs (a) and (b) every M_i is the one conditional model. In design (c) the product uses the
single-attribute model P_a for literal a, and the joint uses the subset model J_T.

base is the stage-1 model in design (c), or, when None, the mean of the unconditional outputs of the
models the method uses: the conditional model's own v(0) in (a) and (b), and the c-sym variant in (c).
"""
import torch

from celebaflow.conditions import make_y
from celebaflow.sample import model_velocity


def guidance_terms(models, literals, method):
    """models: {"cond": m} for designs (a), (b); {"joint": J_T, "single": {a: P_a}} for (c).
    literals: {attribute: value}. Returns a list of (model, y)."""
    if method == "joint":
        return [(models["cond"] if "cond" in models else models["joint"], make_y(literals))]
    if method == "product":
        return [(models["cond"] if "cond" in models else models["single"][a], make_y({a: v}))
                for a, v in literals.items()]
    raise ValueError(method)


def velocity(terms, w, base=None):
    """v(x, t) = base + w * sum over terms of (model(y) - model(0)); see the module docstring for base."""
    def v(x, t):
        uncond = {}                                 # one v(0) per distinct model
        guidance = 0.0
        for model, y in terms:
            if id(model) not in uncond:
                uncond[id(model)] = model_velocity(model, torch.zeros_like(y, device=x.device))(x, t)
            guidance = guidance + model_velocity(model, y.to(x.device))(x, t) - uncond[id(model)]
        b = sum(uncond.values()) / len(uncond) if base is None else model_velocity(base)(x, t)
        return b + w * guidance
    return v


def fixed_noise(n, seed=0, shape=(3, 64, 64)):
    """The same x0 for every design, method, group and w."""
    return torch.randn(n, *shape, generator=torch.Generator().manual_seed(seed))
