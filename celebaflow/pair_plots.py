"""Report for the six-pair study: test KID and hit rate for every method and w, sample grids over every
lambda, and lambda-hat* from the moments. Nothing here selects or ranks lambda from the grid's metrics.

    python -m celebaflow.pair_plots [--eval_root results/celeba/mix_pairs/eval] [--moments .../moments]
                                    [--judges .../judges] [--fig_dir figures/celeba/mix_pairs]

Pairs with no cells or no moments are listed under "exclusions" in summary.json.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from celebaflow.bias_variance import TS
from celebaflow.guidance_mix import FINE_LAMS
from celebaflow.independence_plots import BLUE, GRID, MUTED
from celebaflow.mix_plots import (IMG, SAMPLE_GAP, TILE_COLS, TILE_ROWS, W_COLORS, git_commit, jsonable,
                                  sample_mosaic, save_with_caption, spread_labels)
from celebaflow.pair_sets import LOG_LIFT, PAIRS, ROOT, SPARE_FOR

FIG_DIR = Path("figures/celeba/mix_pairs")
WS = [1, 2, 4, 8]
CONST_METHODS = {f"lam{l:g}": l for l in FINE_LAMS}
SAMPLE_METHODS = tuple(CONST_METHODS) + ("theory_const", "theory_sched")

def load_cells(eval_root):
    paths = sorted(Path(eval_root).glob("*/w*/cells.csv"))
    if not paths:
        return pd.DataFrame()
    cells = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    return cells.drop_duplicates(["model", "method", "w", "noise"])


def load_moments(moments_dir, pairs):
    paths = {p: Path(moments_dir) / f"{p}.json" for p in pairs}
    return {p: json.load(open(path)) for p, path in paths.items() if path.exists()}


def kid_hit_grid(cells):
    """Test-noise KID and hit rate per pair x method x w: mean and SD over the replicates."""
    test = cells[cells.noise == "test"]
    out = test.groupby(["condition", "method", "w"]).agg(
        lam=("lam", "mean"), kid_mean=("kid", "mean"), kid_sd=("kid", "std"), kid_se_mean=("kid_se", "mean"),
        hit_mean=("hit", "mean"), hit_sd=("hit", "std"), n_replicates=("model", "nunique")).reset_index()
    return out.rename(columns={"condition": "pair"}).sort_values(["pair", "w", "lam"]).reset_index(drop=True)


# ---------------------------------------------------------------- figures


def moments_table(pairs, moments, judges):
    """Moment-derived lambda-hat* and judge numbers per pair; nothing computed from the grid's metrics."""
    rows = []
    for pair in pairs:
        m, j = moments.get(pair, {}), judges.get(pair, {})
        rows.append({"pair": pair, "log_lift": LOG_LIFT.get(pair, np.nan), "lambda_star": m.get("lambda_star", np.nan),
                     "se_jack": m.get("se_jack", np.nan), "lambda_star_sens": m.get("lambda_star_sens", np.nan),
                     "ab_recall": j.get("ab_recall"), "balanced_acc": j.get("balanced_acc"),
                     "train_ab_rate": j.get("train_ab_rate"), "passes_gate": j.get("passes_gate")})
    return pd.DataFrame(rows)


def plot_metric_vs_lambda(grid, pair, metric, path):
    rows = grid[(grid.pair == pair) & grid.method.isin(CONST_METHODS)]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for w, r in rows.groupby("w"):
        ax.errorbar(r.lam, r[f"{metric}_mean"], yerr=r[f"{metric}_sd"].fillna(0), marker="o", ms=3.5, lw=1.4,
                    capsize=2.5, color=W_COLORS.get(int(w), MUTED), label=f"w = {w:g}")
    ax.set_xlabel("λ  (0 = product, 1 = joint)")
    ax.set_ylabel("test KID (lower is better)" if metric == "kid" else "hit rate")
    if metric == "hit":
        ax.set_ylim(0, 1)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    save_with_caption(fig, f"{pair}: mean over {int(rows.n_replicates.max())} replicates; bars are the replicate SD.", path)


def sample_figure(model, eval_root, path, missing):
    """Rows are lambda, columns are w. Each w has its own samples directory, so one mosaic per w is joined."""
    methods = SAMPLE_METHODS
    columns = []
    for w in WS:
        try:
            columns.append(sample_mosaic(Path(eval_root) / model / f"w{w:g}" / "samples", methods, (w,)))
        except FileNotFoundError:
            missing.append(f"{model} w={w:g}")
            return
    gap = np.full((columns[0].shape[0], SAMPLE_GAP, 3), 255, np.uint8)
    mosaic = np.hstack([part for c in columns for part in (c, gap)][:-1])
    cell_h, cell_w = TILE_ROWS * IMG, TILE_COLS * IMG
    fig, ax = plt.subplots(figsize=(mosaic.shape[1] / 150 + 0.8, mosaic.shape[0] / 150 + 0.7))
    ax.imshow(mosaic, interpolation="nearest")
    ax.set_xticks([j * (cell_w + SAMPLE_GAP) + cell_w / 2 for j in range(len(WS))], [f"w = {w:g}" for w in WS])
    ax.set_yticks([i * (cell_h + SAMPLE_GAP) + cell_h / 2 for i in range(len(methods))],
                  [f"λ = {m[3:]}" if m in CONST_METHODS else m for m in methods], rotation=90, va="center",
                  fontsize=7)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, labelsize=10)
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_with_caption(fig, f"{model}: the same 8 test starting points in every cell.", path)


def plot_lambda_star_t(moments, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    label_y = spread_labels({p: m["lambda_star_t"][-1] for p, m in moments.items()}, gap=0.03)
    for p, m in moments.items():
        ax.plot(TS, m["lambda_star_t"], color=BLUE if p == "blond_male" else MUTED, lw=1.8 if p == "blond_male" else 1)
        ax.annotate(p, (TS[-1], m["lambda_star_t"][-1]), xytext=(TS[-1] + 0.04, label_y[p]), fontsize=7, va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax.set_xlim(right=TS[-1] + 0.2)
    ax.axhspan(0, 1, color=GRID, alpha=0.35, lw=0)
    ax.set_xlabel("t")
    ax.set_ylabel("λ̂*(t)")
    save_with_caption(fig, "Shaded band: λ between product (0) and joint (1). Blue: blond_male.", path)


# ---------------------------------------------------------------- CLI


def judge_results(judges_dir):
    out = {}
    for path in sorted(Path(judges_dir).glob("*/val_metrics.json")):
        m = json.load(open(path))
        out[path.parent.name] = {k: m.get(k) for k in ("ab_recall", "balanced_acc", "train_ab_rate", "passes_gate")}
    return out


def choose_pairs(have_cells, judges):
    """(pairs analysed, spares used, exclusions). A pair is analysed only if it has cells and its judge passed
    the gate (a missing val_metrics.json counts as not passing). A spare stands in for its main pair only
    when the main pair is not analysable."""
    def analysable(pair):
        return pair in have_cells and judges.get(pair, {}).get("passes_gate") is True

    pairs, spares_used = [], []
    excl = {"judge_failed": [], "judge_missing": [], "spare_unused": []}
    for main_pair in PAIRS:
        spare = next((s for s, m in SPARE_FOR.items() if m == main_pair), None)
        for pair in (main_pair, spare):
            if pair in have_cells and pair not in judges:
                excl["judge_missing"].append(pair)
            elif pair in have_cells and not judges[pair].get("passes_gate"):
                excl["judge_failed"].append(pair)
        if analysable(main_pair):
            pairs.append(main_pair)
            if spare in have_cells:
                excl["spare_unused"].append(spare)
        elif analysable(spare):
            pairs.append(spare)
            spares_used.append(spare)
    return pairs, spares_used, excl


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_root", type=Path, default=ROOT / "eval")
    ap.add_argument("--moments", type=Path, default=ROOT / "moments")
    ap.add_argument("--judges", type=Path, default=ROOT / "judges")
    ap.add_argument("--fig_dir", type=Path, default=FIG_DIR)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cells = load_cells(args.eval_root)
    if cells.empty:
        raise SystemExit(f"no cells.csv under {args.eval_root}")
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    judges = judge_results(args.judges)
    pairs, spares_used, exclusions = choose_pairs(set(cells.condition), judges)
    exclusions["no_cells"] = [p for p in PAIRS if p not in set(cells.condition)]
    if not pairs:
        raise SystemExit(f"no pair has cells and a passing judge; exclusions: {exclusions}")
    cells = cells[cells.condition.isin(pairs)]
    moments = load_moments(args.moments, pairs)
    exclusions |= {"no_moments": [p for p in pairs if p not in moments], "no_samples": []}

    grid = kid_hit_grid(cells)
    grid.to_csv(args.fig_dir / "kid_hit_grid.csv", index=False)
    moments_table(pairs, moments, judges).to_csv(args.fig_dir / "moments.csv", index=False)

    for pair in pairs:
        for metric in ("kid", "hit"):
            plot_metric_vs_lambda(grid, pair, metric, args.fig_dir / f"{metric}_vs_lambda_{pair}.png")
    for model in sorted(set(cells.model)):
        sample_figure(model, args.eval_root, args.fig_dir / f"samples_{model}.png", exclusions["no_samples"])
    if moments:
        plot_lambda_star_t(moments, args.fig_dir / "lambda_star_t.png")

    models_per_pair = cells.groupby("condition").model.nunique().to_dict()
    summary = {"pairs": pairs, "spares_used": spares_used, "exclusions": exclusions,
               "n_models_per_pair": models_per_pair, "git_commit": git_commit()}
    with open(args.fig_dir / "summary.json", "w") as f:
        json.dump(jsonable(summary), f, indent=1)
    print(json.dumps(jsonable(summary), indent=1))


if __name__ == "__main__":
    main()
