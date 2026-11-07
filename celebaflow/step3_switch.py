"""Step 3: when along the sampling path does joint guidance beat product guidance?

On the balanced-design model, sample with joint guidance for t < tau and product guidance after
("joint early"), or the reverse ("joint late"); t = 0 is noise, t = 1 data. tau = 0 is pure product and
tau = 1 pure joint, so the two schedules share their end points. Same noise for every cell.

    python -m celebaflow.step3_switch            # writes results/celeba/step3/switch/cells.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from celebaflow.classifier import load_classifier, predict
from celebaflow.conditions import group_literals
from celebaflow.data import to_uint8
from celebaflow.fid import Inception
from celebaflow.sample import generate
from celebaflow.step3_eval import evaluate_cell, load_design, valtest_reference
from celebaflow.step3_sample import fixed_noise, guidance_terms, velocity


def switched(v_before, v_after, tau):
    """v_before for t < tau, v_after from tau on."""
    return lambda x, t: v_before(x, t) if t < tau else v_after(x, t)


def schedules(taus):
    """(schedule, tau) cells: joint early at every tau including the pure end points, joint late inside."""
    return [("joint_early", tau) for tau in [0.0, *taus, 1.0]] + [("joint_late", tau) for tau in taus]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", default="figures/celeba/step3/groups_small.csv")
    p.add_argument("--w_by_k", default="2:8,4:20", help="guidance weight per group size: the pilot's largest gap")
    p.add_argument("--taus", default="0.2,0.4,0.6,0.8")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--n_steps", type=int, default=100)
    p.add_argument("--data", default="data/celeba/celeba64.npz")
    p.add_argument("--step3_dir", default="results/celeba/step3")
    p.add_argument("--out", default="results/celeba/step3/switch")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    models, base = load_design("balanced", args.step3_dir, stage1=None, compile=True)
    net, layout, _ = load_classifier("celeba_aug", 1.0)
    judge = lambda imgs: predict(net, layout, imgs).cpu()
    inc = Inception()
    x0 = fixed_noise(args.n).cuda()

    w_by_k = {int(k): float(w) for k, w in (pair.split(":") for pair in args.w_by_k.split(","))}
    rows = []
    for g in pd.read_csv(args.groups).itertuples():
        lits = group_literals(g.subset, g.cell)
        ref_feats = inc.features(valtest_reference(args.data, lits))
        w = w_by_k[g.k]
        v_joint = velocity(guidance_terms(models, lits, "joint"), w, base)
        v_prod = velocity(guidance_terms(models, lits, "product"), w, base)
        for schedule, tau in schedules([float(t) for t in args.taus.split(",")]):
            v = switched(v_joint, v_prod, tau) if schedule == "joint_early" else switched(v_prod, v_joint, tau)
            imgs = to_uint8(generate(v, x0, args.n_steps))
            row = {"group": g.name, "kind": g.kind, "w": w, "schedule": schedule, "tau": tau,
                   **evaluate_cell(imgs, lits, judge, inc.features, ref_feats)}
            print(json.dumps(row), flush=True)
            rows.append(row)
        pd.DataFrame(rows).to_csv(out / "cells.csv", index=False)


if __name__ == "__main__":
    main()
