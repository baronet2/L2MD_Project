"""Pair study, figures by guidance weight in the first study's format (see mix_by_w): test KID and hit rate
against w with one line per constant lambda plus the two theory methods, lambda*(t) from the moments, and a
sample grid per condition.

    python -m celebaflow.pair_by_w samples   # GPU; writes results/celeba/mix_pairs/by_w_samples/samples_<condition>.npz
    python -m celebaflow.pair_by_w plot      # CPU; writes figures/celeba/mix_pairs/by_w/ and the sample grids

Sample grids go to results/celeba/mix_pairs/figures/samples/, not figures/, so they stay out of git.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from celebaflow import kid_baseline, mix_by_w
from celebaflow.guidance_mix import FINE_LAMS
from celebaflow.pair_sets import PAIRS, ROOT, base_pair

SAMPLES = ROOT / "by_w_samples"
FIGS = Path("figures/celeba/mix_pairs/by_w")
SAMPLE_FIGS = ROOT / "figures" / "samples"
LAM_MAX = 2.0

PAIR_TITLES = {
    "black_smile": "Black Hair & Smiling",
    "bangs_smile": "Bangs & Smiling",
    "bangs_blond": "Bangs & Blond Hair",
    "bangs_male": "Bangs & Male",
    "male_wavy": "Male & Wavy Hair",
    "blond_male": "Blond Hair & Male",
}

CONST_METHODS = [f"lam{lam:g}" for lam in FINE_LAMS]
METHODS = CONST_METHODS + ["theory_sched", "theory_const"]

# Light-to-dark blue ramp over the 15 constant lambdas. Color carries the order, so markers just cycle.
RAMP_LIGHT, RAMP_DARK = "#a9d1fb", "#041a3d"
MARKERS = ["o", "s", "D", "^", "v", "P"]
THEORY_COLOR = "#f47230"


def blue_ramp(n):
    light = np.array([int(RAMP_LIGHT[i:i + 2], 16) for i in (1, 3, 5)])
    dark = np.array([int(RAMP_DARK[i:i + 2], 16) for i in (1, 3, 5)])
    return ["#" + "".join(f"{round(c):02x}" for c in light + (dark - light) * k / (n - 1)) for k in range(n)]


RAMP = blue_ramp(len(CONST_METHODS))
REP_COLORS = blue_ramp(7)[1:6]  # five replicates, light to dark


def label(method):
    if method == "theory_sched":
        return "theory λ̂*(t) schedule"
    if method == "theory_const":
        return "theory λ̂* (constant)"
    lam = FINE_LAMS[CONST_METHODS.index(method)]
    name = {0.0: " (product)", 1.0: " (joint)"}.get(lam, "")
    return f"λ = {lam:g}{name}"


def style(method):
    if method == "theory_sched":
        return dict(color=THEORY_COLOR, marker="*", ms=6, lw=1.4, ls="-")
    if method == "theory_const":
        return dict(color=THEORY_COLOR, marker="D", ms=3.5, lw=1.2, ls="--")
    i = CONST_METHODS.index(method)
    return dict(color=RAMP[i], marker=MARKERS[i % len(MARKERS)], ms=3.5, lw=1.0, ls="-")


def load_test_cells():
    frames = [pd.read_csv(p) for p in sorted(glob.glob(str(ROOT / "eval" / "*" / "w*" / "cells.csv")))]
    cells = pd.concat(frames, ignore_index=True)
    cells = cells.drop_duplicates(["model", "method", "w", "noise"])
    return cells[(cells.noise == "test") & cells.method.isin(METHODS)]


@torch.no_grad()
def run_samples(conditions, n_steps):
    from celebaflow.data import to_uint8
    from celebaflow.guidance_mix import mix_velocity
    from celebaflow.pair_mix_eval import theory_lambdas
    from celebaflow.sample import generate
    from celebaflow.unet import load_ema

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    SAMPLES.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(mix_by_w.TEST_SEED)
    x0 = torch.randn(1000, 3, 64, 64, generator=g)[:mix_by_w.N_SAMPLES].to(dev)  # first 10 of the 1000 test draws
    for condition in conditions:
        path = SAMPLES / f"samples_{condition}.npz"
        if path.exists():
            print("exists:", path, flush=True)
            continue
        model, _ = load_ema(ROOT / "models" / f"{condition}_r{mix_by_w.SAMPLE_REP}" / "last.pt", dev)
        const, sched = theory_lambdas(condition, mix_by_w.SAMPLE_REP, ROOT / "moments", lam_max=LAM_MAX)
        lams = {m: lam for m, lam in zip(CONST_METHODS, FINE_LAMS)} | {"theory_sched": sched, "theory_const": const}
        out = {}
        for method in METHODS:
            if lams[method] is None:
                raise SystemExit(f"{condition}: no lambda for {method}, so the grid would have an empty row")
            for w in mix_by_w.WS:
                imgs = to_uint8(generate(mix_velocity(model, w, lams[method]), x0, n_steps=n_steps)).cpu().numpy()
                out[f"{method}_w{w}"] = imgs  # (N, 3, 64, 64) uint8
                print(condition, method, w, flush=True)
        # Write then rename, so a concurrent reader never sees a half-written file.
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **out)
        tmp.rename(path)


def run_plots(conditions, figs=FIGS, sample_figs=SAMPLE_FIGS, root=ROOT, samples=SAMPLES, cells=None):
    figs.mkdir(parents=True, exist_ok=True)
    sample_figs.mkdir(parents=True, exist_ok=True)
    if cells is None:
        cells = load_test_cells()
    if conditions is None:
        conditions = sorted(set(cells.condition))
    for condition in conditions:
        subject = PAIR_TITLES[base_pair(condition)]
        mix_by_w.plot_lambda_star_t(root / "moments" / f"{condition}.json", figs / f"lambda_star_t_{condition}.png", REP_COLORS,
                                     legend_outside=True)
        for metric, name in (("kid", "kid_vs_w"), ("hit", "hit_vs_w")):
            mix_by_w.plot_metric(cells, condition, metric, figs / f"{name}_{condition}.png", methods=METHODS,
                                 label_fn=label, style_fn=style, subject=subject, legend_outside=True,
                                 baseline=kid_baseline.load(base_pair(condition)) if metric == "kid" else None)
        npz = samples / f"samples_{condition}.npz"
        if npz.exists():
            mix_by_w.plot_samples(npz, sample_figs / f"samples_{condition}.png", methods=METHODS, label_fn=label)
        else:
            print("no samples yet for", condition, flush=True)
        print("plotted", condition, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["samples", "plot"])
    ap.add_argument("--conditions", default=None, help="comma-separated; default: six pairs (samples), every condition with cells (plot)")
    ap.add_argument("--n_steps", type=int, default=100)
    args = ap.parse_args()
    conditions = args.conditions.split(",") if args.conditions else None
    if args.command == "samples":
        run_samples(conditions or list(PAIRS), args.n_steps)
    else:
        run_plots(conditions)


if __name__ == "__main__":
    main()
