"""Blond x Male study, figures by guidance weight: test KID and test hit rate against w (one line per lambda,
plus the theory schedule), a sample grid per condition with 10 images per (lambda, w), and the theory lambda*(t)
schedules from the moments.

    python -m celebaflow.mix_by_w samples   # GPU or CPU; writes results/celeba/mix_by_w/samples_<condition>.npz
    python -m celebaflow.mix_by_w plot      # CPU; writes figures/celeba/mix_by_w/

Reads the first study's outputs under results/celeba/mix/ and never writes there.
"""
import argparse
import glob
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from celebaflow import kid_baseline

MIX = Path("results/celeba/mix")
OUT = Path("results/celeba/mix_by_w")
FIGS = Path("figures/celeba/mix_by_w")
CONDITIONS = ["center", "m_low", "m_high", "n_low", "n_high", "A_scarce", "B_scarce"]
WS = [1, 2, 4, 8]
LAMBDAS = {"product": 0.0, "mix0.25": 0.25, "mix0.5": 0.5, "mix0.75": 0.75, "joint": 1.0, "mix1.5": 1.5}
METHODS = list(LAMBDAS) + ["theory_sched"]
N_SAMPLES = 10
SAMPLE_REP = 1  # sample grids show replicate 1 of each condition
TEST_SEED = 3   # pair_mix_eval's test-noise seed, so the first 8 images match the saved ones
DPI = 300

# lambda is ordered, so its lines use one blue ramp, light (product) to dark (1.5); markers differ too, so
# lines are not told apart by color alone. The theory schedule is a different kind of method: orange.
LAMBDA_COLORS = ["#a9d1fb", "#6db3f2", "#2f8ee6", "#1563b8", "#0b3d80", "#041a3d"]
LAMBDA_MARKERS = ["o", "s", "D", "^", "v", "P"]
SCHED_COLOR = "#f47230"
TEXT, GRID = "#333333", "#dddddd"


def label(method):
    if method == "theory_sched":
        return "theory λ*(t) schedule"
    lam = LAMBDAS[method]
    name = {0.0: " (product)", 1.0: " (joint)"}.get(lam, "")
    return f"λ = {lam:g}{name}"


def style(method):
    if method == "theory_sched":
        return dict(color=SCHED_COLOR, marker="*", ms=6, lw=1.4, ls="-")
    i = list(LAMBDAS).index(method)
    return dict(color=LAMBDA_COLORS[i], marker=LAMBDA_MARKERS[i], ms=4, lw=1.0, ls="-")


@torch.no_grad()
def run_samples(conditions, n_steps):
    from celebaflow.data import to_uint8
    from celebaflow.guidance_mix import mix_velocity
    from celebaflow.pair_mix_eval import theory_lambdas
    from celebaflow.sample import generate
    from celebaflow.unet import load_ema

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(TEST_SEED)
    x0 = torch.randn(1000, 3, 64, 64, generator=g)[:N_SAMPLES].to(dev)  # same draw as the 1000 test samples
    for condition in conditions:
        path = OUT / f"samples_{condition}.npz"
        if path.exists():
            print("exists:", path, flush=True)
            continue
        model, _ = load_ema(MIX / "models" / f"{condition}_r{SAMPLE_REP}" / "last.pt", dev)
        _, sched = theory_lambdas(condition, SAMPLE_REP, MIX / "moments")
        out = {}
        for method in METHODS:
            lam = sched if method == "theory_sched" else LAMBDAS[method]
            for w in WS:
                imgs = to_uint8(generate(mix_velocity(model, w, lam), x0, n_steps=n_steps)).cpu().numpy()
                out[f"{method}_w{w}"] = imgs  # (N, 3, 64, 64) uint8
                print(condition, method, w, flush=True)
        # Write then rename, so a second job working through the conditions never reads a half-written file.
        tmp = path.with_suffix(f".{torch.cuda.is_available()}.tmp.npz")
        np.savez(tmp, **out)
        tmp.rename(path)


def load_test_cells():
    frames = [pd.read_csv(p) for p in sorted(glob.glob(str(MIX / "eval" / "*" / "cells.csv")))]
    cells = pd.concat(frames)
    return cells[(cells.noise == "test") & cells.method.isin(METHODS)]


def plot_metric(cells, condition, metric, path, methods=METHODS, label_fn=label, style_fn=style, subject="Blond Men",
                legend_outside=False, ylabel=None, ymin=0.5, baseline=None):
    """baseline is the raw KID of real training images, drawn as a dashed grey line on the KID panel."""
    d_cond = cells[cells.condition == condition].copy()
    if metric == "kid":
        d_cond["kid"] *= 1e3  # plotted in units of 10^-3 so tick labels stay short
    by = d_cond.groupby(["method", "w"])[metric].agg(["mean", "std", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.4 if legend_outside else 5.2, 4.3))
    for method in methods:
        d = by[by.method == method].sort_values("w")
        if d.empty:
            continue
        # clip_on=False keeps markers at a hit rate of exactly 1.0 whole on the top edge of the axes
        ax.errorbar(d.w, d["mean"], yerr=d["std"], label=label_fn(method), capsize=1.8, elinewidth=0.6, clip_on=False,
                    **style_fn(method))
    ax.set_xscale("log", base=2)
    ax.set_xticks(WS, [str(w) for w in WS])
    ax.minorticks_off()
    ax.set_xlabel("guidance weight w", color=TEXT)
    if metric == "kid":
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 1.5, 2, 2.5, 3, 4, 5, 6, 8)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylabel(f"Test KID ({subject}, ×10⁻³)", color=TEXT)
        if baseline is not None:
            ax.axhline(baseline * 1e3, color="#888888", lw=1.0, ls="--", label="real training images (baseline)")
            ax.autoscale_view()  # axhline alone leaves the limits at the data's range
    else:
        ax.set_ylim(ymin, 1.0)
        ax.set_yticks(np.round(np.arange(ymin, 1.0001, 0.05), 2))
        ax.set_ylabel(ylabel or f"Mean Test Classifier Rate ({subject})", color=TEXT)
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)
    if legend_outside:
        ax.legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    else:
        ax.legend(fontsize=7.5, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_samples(npz_path, path, methods=METHODS, label_fn=label, gap=6, rows_per_cell=2):
    d = np.load(npz_path)
    per_row = N_SAMPLES // rows_per_cell
    size = 64
    cell_h, cell_w = rows_per_cell * size, per_row * size
    H = len(methods) * cell_h + (len(methods) - 1) * gap
    W = len(WS) * cell_w + (len(WS) - 1) * gap
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    for i, method in enumerate(methods):
        for j, w in enumerate(WS):
            imgs = d[f"{method}_w{w}"].transpose(0, 2, 3, 1)
            y0, x0 = i * (cell_h + gap), j * (cell_w + gap)
            for k in range(N_SAMPLES):
                r, c = divmod(k, per_row)
                canvas[y0 + r * size:y0 + (r + 1) * size, x0 + c * size:x0 + (c + 1) * size] = imgs[k]
    inch = 1 / 100  # 100 canvas pixels per inch of figure, before labels
    fig = plt.figure(figsize=(W * inch + 1.5, H * inch + 0.6))
    ax = fig.add_axes([1.3 / (W * inch + 1.5), 0.1 / (H * inch + 0.6), W * inch / (W * inch + 1.5), H * inch / (H * inch + 0.6)])
    ax.imshow(canvas, interpolation="nearest")
    ax.set_xticks([j * (cell_w + gap) + cell_w / 2 for j in range(len(WS))], [f"w = {w}" for w in WS], fontsize=11)
    ax.xaxis.tick_top()
    ax.set_yticks([i * (cell_h + gap) + cell_h / 2 for i in range(len(methods))],
                  [label_fn(m).replace(" (", "\n(").replace("theory ", "theory\n") for m in methods],
                  fontsize=10)
    ax.tick_params(length=0, colors=TEXT)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_lambda_star_t(moments_path, path, rep_colors=LAMBDA_COLORS[2:], legend_outside=False):
    """The theory lambda*(t) from the moments: the pooled estimate over all replicates, and each replicate's
    leave-one-out schedule (the one its theory_sched samples used, before clipping to [0, 1.5])."""
    import json
    from celebaflow.bias_variance import TS
    m = json.load(open(moments_path))
    fig, ax = plt.subplots(figsize=(7.4 if legend_outside else 5.2, 4.3))
    for rep, sched in zip(m["reps"], m["lambda_star_t_loo"]):
        ax.plot(TS, sched, color=rep_colors[rep - 1], lw=0.9, marker=".", ms=3,
                label=f"leave-one-out λ̂*(t), used by replicate {rep}")
    ax.plot(TS, m["lambda_star_t"], color=SCHED_COLOR, marker="*", ms=6, lw=1.4,
            label=f"λ̂*(t), all replicates  (constant λ̂* = {m['lambda_star']:.2f})")
    ax.set_xlim(0, 1)
    ax.set_xlabel("flow time t (0 = noise, 1 = data)", color=TEXT)
    ax.set_ylabel("λ̂*  (0 = product, 1 = joint)", color=TEXT)
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)
    if legend_outside:
        ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    else:
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight" if legend_outside else None)
    plt.close(fig)


def run_plots(conditions):
    FIGS.mkdir(parents=True, exist_ok=True)
    cells = load_test_cells()
    for condition in conditions:
        plot_lambda_star_t(MIX / "moments" / f"{condition}.json", FIGS / f"lambda_star_t_{condition}.png")
        plot_metric(cells, condition, "kid", FIGS / f"kid_vs_w_{condition}.png",
                    baseline=kid_baseline.load("blond_male"))
        plot_metric(cells, condition, "hit", FIGS / f"hit_vs_w_{condition}.png")
        if (OUT / f"samples_{condition}.npz").exists():
            plot_samples(OUT / f"samples_{condition}.npz", FIGS / f"samples_{condition}.png")
        else:
            print("no samples yet for", condition, flush=True)
        print("plotted", condition, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["samples", "plot"])
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--n_steps", type=int, default=100)
    args = ap.parse_args()
    conditions = args.conditions.split(",")
    if args.command == "samples":
        run_samples(conditions, args.n_steps)
    else:
        run_plots(conditions)


if __name__ == "__main__":
    main()
