"""Analysis and figures for the six-pair study: KID and hit rate over the (w, lambda) grid per pair, sample
grids, and the test of whether the predicted lambda-hat* orders the pairs by their best lambda.

    python -m celebaflow.pair_plots [--eval_root results/celeba/mix_pairs/eval] [--moments .../moments]
                                    [--judges .../judges] [--fig_dir figures/celeba/mix_pairs]

Pairs with no cells or no moments are listed under "exclusions" in tests.json.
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
from celebaflow.mix_plots import (IMG, SAMPLE_GAP, TILE_COLS, TILE_ROWS, W_COLORS, git_commit, holm, jsonable,
                                  sample_mosaic, save_with_caption, spread_labels, spearman_perm)
from celebaflow.pair_sets import LOG_LIFT, PAIRS, ROOT, SPARE_FOR

FIG_DIR = Path("figures/celeba/mix_pairs")
WS = [1, 2, 4, 8]
CONST_METHODS = {f"lam{l:g}": l for l in FINE_LAMS}
SAMPLE_LAMS = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]
LAM_MAX = max(FINE_LAMS)


def best_lambda_fine(lams, kids):
    """(best lambda, censored). Argmin over the grid; at an edge the edge value with censored=True. Otherwise the
    vertex of a quadratic through the argmin and up to 2 neighbours each side, clipped to that window."""
    lams, kids = np.asarray(lams, float), np.asarray(kids, float)
    if not np.isfinite(kids).all():
        return float("nan"), False
    order = np.argsort(lams)
    lams, kids = lams[order], kids[order]
    i = int(np.argmin(kids))
    if i in (0, len(lams) - 1):
        return float(lams[i]), True
    window = slice(max(i - 2, 0), i + 3)
    a, b, _ = np.polyfit(lams[window], kids[window], 2)
    if a <= 0:
        return float(lams[i]), False
    vertex = np.clip(-b / (2 * a), lams[window][0], lams[window][-1])
    return float(vertex), False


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


def tune_kid_table(cells):
    """Replicate-mean tune KID, one row per (pair, w), one column per constant lambda. A model missing any of
    the 15 constants at that w is left out."""
    tune = cells[(cells.noise == "tune") & cells.method.isin(CONST_METHODS)]
    per_model = tune.pivot_table(index=["condition", "model", "w"], columns="lam", values="kid").dropna()
    return per_model.groupby(["condition", "w"]).mean()


def best_lambda_table(cells, moments):
    rows = []
    for (pair, w), kids in tune_kid_table(cells).iterrows():
        best, censored = best_lambda_fine(kids.index, kids.to_numpy())
        m = moments.get(pair, {})
        rows.append({"pair": pair, "w": w, "best_lambda": best, "censored": censored,
                     "lam_star": m.get("lambda_star", np.nan), "se_jack": m.get("se_jack", np.nan),
                     "lam_star_sens": m.get("lambda_star_sens", np.nan), "log_lift": LOG_LIFT.get(pair, np.nan)})
    return pd.DataFrame(rows, columns=["pair", "w", "best_lambda", "censored", "lam_star", "se_jack",
                                       "lam_star_sens", "log_lift"])


def rank_test(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho, p = spearman_perm(x, y, "greater")
    ok = np.isfinite(x) & np.isfinite(y)
    return {"n": int(ok.sum()), "rho": rho, "p": p, "calibration": float((x[ok] - y[ok]).mean()) if ok.any() else float("nan")}


def primary_and_secondary(best, moments):
    """Spearman of lambda-hat* against the best lambda: w = 1 primary; w = 2, 4, 8 secondary with Holm. A best
    lambda at a grid edge enters at the edge value, tied with other edge values. The overlap-corrected
    lambda-hat* at w = 1 is reported alongside."""
    def at(w, key):
        sub = best[best.w == w]
        x = [moments[p][key] if p in moments else np.nan for p in sub.pair]
        return rank_test(x, sub.best_lambda)

    secondary = {f"w{w}": at(w, "lambda_star") for w in WS[1:]}
    adjusted = holm({k: v["p"] for k, v in secondary.items()})
    for k, v in secondary.items():
        v["p_holm"] = adjusted[k]
    return {"primary": at(1, "lambda_star"), "secondary": secondary, "primary_sens": at(1, "lambda_star_sens")}


def within_model(cells):
    """Per (pair, w): over the pair's models, how often the constant lambda picked on tune-noise KID beats the
    joint (lam1) and the product (lam0) on test-noise KID."""
    rows = []
    const = cells[cells.method.isin(CONST_METHODS)]
    for (pair, model, w), g in const.groupby(["condition", "model", "w"]):
        tune = g[g.noise == "tune"].set_index("lam").kid
        test = g[g.noise == "test"].set_index("lam").kid
        if min(len(tune), len(test)) < len(CONST_METHODS) or tune.isna().any() or test.isna().any():
            continue
        picked = tune.idxmin()
        rows.append({"pair": pair, "w": w, "model": model, "picked_lambda": picked,
                     "beats_joint": test[picked] < test[1.0], "beats_product": test[picked] < test[0.0]})
    columns = ["pair", "w", "model", "picked_lambda", "beats_joint", "beats_product"]
    return pd.DataFrame(rows, columns=columns).groupby(["pair", "w"]).agg(
        n_models=("model", "size"), beats_joint=("beats_joint", "sum"), beats_product=("beats_product", "sum"),
        median_picked_lambda=("picked_lambda", "median")).reset_index()


# ---------------------------------------------------------------- figures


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
    methods = tuple(f"lam{l:g}" for l in SAMPLE_LAMS)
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
                  [f"λ = {l:g}" for l in SAMPLE_LAMS], rotation=90, va="center")
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_with_caption(fig, f"{model}: the same 8 test starting points in every cell.", path)


def plot_best_vs_predicted(best, tests, path):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), sharex=True, sharey=True)
    for ax, w in zip(axes, WS):
        sub = best[best.w == w].dropna(subset=["lam_star", "best_lambda"])
        ax.plot([0, LAM_MAX], [0, LAM_MAX], color=GRID, lw=1.5, zorder=0)
        label_y = spread_labels(dict(zip(sub.pair, sub.best_lambda)), gap=0.1)
        for r in sub.itertuples():
            ax.errorbar(r.lam_star, r.best_lambda, xerr=1.96 * r.se_jack if np.isfinite(r.se_jack) else None, fmt="o",
                        color=BLUE, mfc="white" if r.censored else BLUE, ms=6, capsize=3, lw=1.2, zorder=3)
            ax.annotate(r.pair, (r.lam_star, r.best_lambda), xytext=(sub.lam_star.max() + 0.1, label_y[r.pair]),
                        fontsize=7, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
        t = tests["primary"] if w == 1 else tests["secondary"][f"w{w}"]
        ax.set_title(f"w = {w}: ρ = {t['rho']:.2f}, p = {t['p']:.3f}", fontsize=9)
        ax.set_xlabel("predicted λ̂*")
    axes[0].set_ylabel("best λ from tune KID")
    save_with_caption(fig, "Hollow markers: best λ at a grid edge (censored, entered at the edge value). Bars: ±1.96 "
                      "jackknife SE. Grey line: best λ = λ̂*. p is one-sided and exact; only w = 1 is primary.", path)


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
    best = best_lambda_table(cells, moments)
    grid.to_csv(args.fig_dir / "kid_hit_grid.csv", index=False)
    best.to_csv(args.fig_dir / "best_lambda.csv", index=False)
    within_model(cells).to_csv(args.fig_dir / "within_model.csv", index=False)
    tests = primary_and_secondary(best, moments)

    for pair in pairs:
        for metric in ("kid", "hit"):
            plot_metric_vs_lambda(grid, pair, metric, args.fig_dir / f"{metric}_vs_lambda_{pair}.png")
    for model in sorted(set(cells.model)):
        sample_figure(model, args.eval_root, args.fig_dir / f"samples_{model}.png", exclusions["no_samples"])
    plot_best_vs_predicted(best, tests, args.fig_dir / "best_vs_predicted.png")
    if moments:
        plot_lambda_star_t(moments, args.fig_dir / "lambda_star_t.png")

    tests |= {"exclusions": exclusions, "spares_used": spares_used, "judges": judges, "git_commit": git_commit()}
    with open(args.fig_dir / "tests.json", "w") as f:
        json.dump(jsonable(tests), f, indent=1)
    print(json.dumps(jsonable({k: tests[k] for k in ("primary", "secondary", "primary_sens", "exclusions")}), indent=1))


if __name__ == "__main__":
    main()
