"""Step 3, Task 6: evaluate product vs joint guidance.

Per cell (design, method, group, w): hit rate under the t = 1 judge classifier, and KID (FID when the group
has >= 2,000 real images) against the group's val+test images.
Trajectory diagnostics at w = 1:
- velocity_gap: ||v_product - v_joint|| relative to ||v_joint - v_u|| along the product's trajectory;
- uncond_mismatch (design c): ||M(0) - v_u|| of each separately trained model M relative to its guidance
  term ||M(y) - M(0)||, along that method's trajectory.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from celebaflow.classifier import load_classifier, predict
from celebaflow.conditions import group_literals
from celebaflow.data import SPLITS, to_uint8
from celebaflow.fid import Inception, frechet_distance, kid, stats
from celebaflow.sample import generate, model_velocity
from celebaflow.step3_sample import fixed_noise, guidance_terms, velocity
from celebaflow.unet import load_ema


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


def evaluate_cell(imgs, literals, judge, features, ref_feats, min_fid=2000, probs_path=None):
    """judge: uint8 images -> (N, 40) probabilities; features: uint8 images -> Inception features.
    probs_path: also save the judge's per-sample probabilities there (float16), for paired tests."""
    feats = features(imgs)
    probs = judge(imgs)
    if probs_path is not None:
        np.save(probs_path, probs.numpy().astype(np.float16))
    score = None
    if len(ref_feats) >= min_fid:
        score = frechet_distance(*stats(feats), *stats(ref_feats))
    return {"hit_rate": hit_rate(probs, literals), "kid": kid(feats, ref_feats), "fid": score,
            "n_samples": len(imgs)}


def load_design(design, step3_dir, stage1, compile=False):
    """(models for guidance_terms, base for velocity). separate_sym is design (c) with the c-sym base."""
    def load(path):
        model = load_ema(path)[0]
        return torch.compile(model) if compile else model

    d = Path(step3_dir)
    if design in ("natural", "balanced"):
        return {"cond": load(d / design / "ckpt.pt")}, None
    models = {"joint": {}, "single": {}}
    for run in sorted((d / "separate").glob("*/ckpt.pt")):
        attrs = tuple(sorted(int(a) for a in run.parent.name.split("-")))     # groups.csv subsets are ascending
        model = load(run)
        if len(attrs) == 1:
            models["single"][attrs[0]] = model
        else:
            models["joint"][attrs] = model
    return models, (load(stage1) if design == "separate" else None)


def group_models(models, subset):
    """Design (c) keeps one joint model per subset; pick the one for this group."""
    return models if "cond" in models else {"joint": models["joint"][subset], "single": models["single"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--design", required=True, choices=["natural", "balanced", "separate", "separate_sym"])
    p.add_argument("--groups", default="figures/celeba/step3/groups_small.csv")
    p.add_argument("--group_ids", help="comma-separated rows of groups.csv (default: all)")
    p.add_argument("--ws", default="1,1.5,2,3,4,5,6,8,10,12,15,20")
    p.add_argument("--grid_ws", default="1,3,8")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--noise_seed", type=int, default=0)
    p.add_argument("--n_steps", type=int, default=100)
    p.add_argument("--n_diag", type=int, default=200, help="samples for the w = 1 trajectory diagnostics")
    p.add_argument("--judge", default="celeba_aug")
    p.add_argument("--data", default="data/celeba/celeba64.npz")
    p.add_argument("--step3_dir", default="results/celeba/step3")
    p.add_argument("--stage1", default="results/celeba/flow/uncond/ckpt.pt")
    p.add_argument("--out", default="results/celeba/step3/eval")
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    out = Path(args.out) / args.design
    (out / "grids").mkdir(parents=True, exist_ok=True)
    (out / "probs").mkdir(exist_ok=True)
    json.dump(vars(args), open(out / f"args_{args.group_ids or 'all'}.json", "w"), indent=1)
    groups = pd.read_csv(args.groups)
    if args.group_ids:
        groups = groups.iloc[[int(i) for i in args.group_ids.split(",")]]
    ws, grid_ws = [float(w) for w in args.ws.split(",")], [float(w) for w in args.grid_ws.split(",")]

    models, base = load_design(args.design, args.step3_dir, args.stage1, args.compile)
    net, layout, _ = load_classifier(args.judge, 1.0)
    judge = lambda imgs: predict(net, layout, imgs).cpu()
    inc = Inception()
    x0 = fixed_noise(args.n, args.noise_seed).cuda()

    cells_path = out / "cells.csv"
    done = set()
    if cells_path.exists():
        done = {(r.group, r.method, r.w) for r in pd.read_csv(cells_path).itertuples()}
    for g in groups.itertuples():
        lits = group_literals(g.subset, g.cell)
        subset = tuple(int(a) for a in g.subset.split("-"))
        gm = group_models(models, subset)
        ref = valtest_reference(args.data, lits)
        ref_feats = inc.features(ref)
        hit_real = hit_rate(judge(ref), lits)         # the judge's rate on real images of the group
        grids = {"real": ref[:16]}
        for method in ("product", "joint"):
            terms = guidance_terms(gm, lits, method)
            for w in ws:
                if (g.name, method, w) in done:
                    continue
                t0 = time.time()
                imgs = to_uint8(generate(velocity(terms, w, base), x0, args.n_steps))
                row = {"design": args.design, "group": g.name, "kind": g.kind, "k": g.k, "method": method, "w": w,
                       "n_real": len(ref), "hit_real": hit_real,
                       **evaluate_cell(imgs, lits, judge, inc.features, ref_feats,
                                       probs_path=out / "probs" / f"{g.name}__{method}_w{w:g}.npy"),
                       "seconds": round(time.time() - t0, 1)}
                print(json.dumps(row), flush=True)
                pd.DataFrame([row]).to_csv(cells_path, mode="a", header=not cells_path.exists(), index=False)
        for w in grid_ws:
            for method in ("product", "joint"):        # regenerated so a resumed run still writes full grids
                imgs = generate(velocity(guidance_terms(gm, lits, method), w, base), x0[:16], args.n_steps)
                grids[f"{method}_w{w:g}"] = to_uint8(imgs).cpu()
            for a, v in lits.items():
                imgs = generate(velocity(guidance_terms(gm, {a: v}, "product"), w, base), x0[:16], args.n_steps)
                grids[f"single{a}_w{w:g}"] = to_uint8(imgs).cpu()
        torch.save(grids, out / "grids" / f"{g.name}.pt")

        gap_path = out / "velocity_gap.csv"
        if args.design == "separate_sym" or (gap_path.exists() and g.name in set(pd.read_csv(gap_path).group)):
            continue                      # separate_sym: not computed (its base differs from separate's)
        x_diag = x0[:args.n_diag]
        prod_terms, joint_terms = guidance_terms(gm, lits, "product"), guidance_terms(gm, lits, "joint")
        # v_u: the stage-1 model in (c); the conditional model's own v(0) in (a), (b), which is velocity at w = 0
        v_u = model_velocity(base) if base is not None else velocity(joint_terms, 0.0)
        rows = velocity_gap(velocity(prod_terms, 1.0, base), velocity(joint_terms, 1.0, base), v_u, x_diag,
                            args.n_steps)
        pd.DataFrame(rows).assign(group=g.name).to_csv(gap_path, mode="a", header=not gap_path.exists(), index=False)
        if args.design == "separate":
            path = out / "uncond_mismatch.csv"
            for method, terms in (("product", prod_terms), ("joint", joint_terms)):
                names = [f"P{a}" for a in lits] if method == "product" else ["J" + g.subset]
                rows = uncond_mismatch(terms, base, x_diag, args.n_steps, names)
                pd.DataFrame(rows).assign(group=g.name, method=method).to_csv(path, mode="a",
                                                                              header=not path.exists(), index=False)


if __name__ == "__main__":
    main()
