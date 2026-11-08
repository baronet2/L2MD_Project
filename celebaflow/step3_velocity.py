"""Step 3: how different are the joint and product guidance fields, and where along the sampling path?

For a group S = {a_1, ..., a_k} and one conditional model M (designs a and b), with M(∅) its unconditional output:
    single terms  T_i = M(x, t | a_i) − M(x, t | ∅)
    product term  P   = Σ_i T_i
    joint term    J   = M(x, t | S) − M(x, t | ∅)
For x_t = (1 − t) x0 + t x1, v(x | c) − v(x) = (1 − t)/t · ∇ log p_t(c | x), so J and P estimate
∇ log p_t(S | x) and Σ_i ∇ log p_t(a_i | x) times the same factor, and D = J − P is the part of the joint
guidance that comes from dependence between the literals given x_t. Ratios and cosines below do not depend on
the factor.

Along the trajectories of each method at each w (the fixed noise set), per Euler step, over samples:
    norm_joint, norm_product, norm_diff   mean ‖J‖, ‖P‖, ‖D‖
    relative                              mean ‖D‖ / mean ‖J‖
    cos                                   mean cos(J, P)
    single_norm, single_cos               mean ‖T_i‖, mean cos(T_i, T_j) over pairs i < j

    python -m celebaflow.step3_velocity --model results/celeba/step3/natural/ckpt.pt --design natural \
        --out results/celeba/step3_full/velocity/natural.csv
"""
import argparse
import itertools
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from celebaflow.conditions import group_literals, make_y
from celebaflow.sample import model_velocity
from celebaflow.step3_sample import fixed_noise
from celebaflow.unet import load_ema


def norm(v):
    return v.flatten(1).norm(dim=1)


def cosine(a, b):
    return F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)


@torch.no_grad()
def guidance_fields(model, literals, x, t):
    """M(∅), J, and the single terms T_i at (x, t)."""
    at = lambda y: model_velocity(model, y.to(x.device))(x, t)
    v0 = at(torch.zeros(2 * 40))
    joint = at(make_y(literals)) - v0
    singles = [at(make_y({a: v})) - v0 for a, v in literals.items()]
    return v0, joint, singles


def field_stats(joint, singles):
    product = sum(singles)
    diff = joint - product
    pairs = list(itertools.combinations(singles, 2))
    return {"norm_joint": float(norm(joint).mean()), "norm_product": float(norm(product).mean()),
            "norm_diff": float(norm(diff).mean()), "relative": float(norm(diff).mean() / norm(joint).mean()),
            "cos": float(cosine(joint, product).mean()),
            "single_norm": float(torch.stack([norm(s) for s in singles]).mean()),
            "single_cos": float(torch.stack([cosine(a, b) for a, b in pairs]).mean()) if pairs else float("nan")}


@torch.no_grad()
def trajectory_stats(model, literals, method, w, x0, n_steps=100):
    """Euler-integrate v = M(∅) + w·(J or P) from x0, recording field_stats at every step. Returns (rows, x at t = 1)."""
    rows, x, dt = [], x0.clone(), 1.0 / n_steps
    for i in range(n_steps):
        t = i * dt
        v0, joint, singles = guidance_fields(model, literals, x, t)
        rows.append({"t": t, "method": method, "w": w, **field_stats(joint, singles)})
        x = x + dt * (v0 + w * (joint if method == "joint" else sum(singles)))
    return rows, x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--design", required=True)
    p.add_argument("--groups", default="figures/celeba/step3/groups.csv")
    p.add_argument("--ws", default="1,8")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--noise_seed", type=int, default=0)
    p.add_argument("--n_steps", type=int, default=100)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out.with_suffix(".json"), "w"), indent=1)
    model = load_ema(args.model)[0]
    x0 = fixed_noise(args.n, args.noise_seed).cuda()
    rows = []
    for g in pd.read_csv(args.groups).itertuples():
        lits = group_literals(g.subset, g.cell)
        for method in ("product", "joint"):
            for w in (float(w) for w in args.ws.split(",")):
                rows += [{"design": args.design, "group": g.name, "kind": g.kind, "k": g.k, **r}
                         for r in trajectory_stats(model, lits, method, w, x0, args.n_steps)[0]]
        print(g.name, json.dumps(rows[-1]), flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
