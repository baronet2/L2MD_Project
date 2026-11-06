"""Figures for the label-independence results (steps 1 and 2). Each figure reads saved tables only.

    python -m celebaflow.independence_plots            # writes figures/celeba/independence/fig*.png

The printed numbers in the JSON summaries are the evidence; these figures are for reading them.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.utils as vutils

from celebaflow.classifier import RUNS, noisy
from celebaflow.data import SPLITS, to_float

# Reference palette (dataviz skill), first three categorical slots: distinguishable for all CVD types.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
K_COLORS = {2: BLUE, 3: ORANGE, 4: AQUA}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150, "legend.frameon": False,
})


def _panels(n, width=3.2, height=2.8):
    fig, axes = plt.subplots(1, n, figsize=(width * n, height), sharey=True, squeeze=False)
    return fig, axes[0]


def _save(fig, out):
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_gaussian_variance(sim, sigma2, out):
    """Gaussian counterexample: final variance of naive composition vs w, against the target."""
    w = np.linspace(1, 20, 200)
    s2 = sigma2 / (1 + sigma2)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot(w, sigma2 / (sigma2 + 2 * w), color=BLUE, lw=2, label="target  σ²/(σ²+2w)")
    ax.plot(w, s2 ** (2 * w), color=ORANGE, lw=2, label="naive, theory  (s²)^(2w)")
    ax.scatter(sim.w, sim.simulated, color=ORANGE, s=36, edgecolor="white", lw=1.5, zorder=3, label="naive, simulated")
    ax.set_yscale("log")
    ax.set_xlabel("guidance weight w")
    ax.set_ylabel("final variance (log scale)")
    ax.set_title(f"Gaussian counterexample, σ² = {sigma2:g}")
    ax.legend(fontsize=8)
    _save(fig, out)


def plot_label_lift(table, out):
    """Step 1: distribution of log lift = log P(S) - sum log P(a) per group size."""
    fig, axes = _panels(3)
    bins = np.linspace(-6, 6, 61)
    for ax, k in zip(axes, (2, 3, 4)):
        t = table[table.k == k]
        frac = (t.log_lift.abs() > np.log(2)).mean()
        ax.hist(t.log_lift.clip(-6, 6), bins=bins, color=K_COLORS[k], density=True)
        for x in (-np.log(2), np.log(2)):
            ax.axvline(x, color=MUTED, lw=1, ls="--")
        ax.set_title(f"groups of {k}: {len(t):,} groups, {frac:.0%} beyond ×2 / ×½")
        ax.set_xlabel("log lift (label table, train)")
    axes[0].set_ylabel("density")
    _save(fig, out)


def _gap_lines(ax, bg, color, ls, label, min_n_test):
    g = bg[bg.n_test >= min_n_test].groupby("t").abs_gap_pos
    ax.plot(g.median().index, g.median().values, color=color, ls=ls, lw=2, marker="o", ms=5, label=f"{label} median")
    ax.plot(g.quantile(0.9).index, g.quantile(0.9).values, color=color, ls=ls, lw=1, alpha=0.6, label=f"{label} 90th pct")


def plot_gap_vs_t(real, control, out, min_n_test=30):
    """Step 2 main result: |log p_joint - log prod p| on images that have the group, vs noise level t."""
    fig, axes = _panels(3)
    for ax, k in zip(axes, (2, 3, 4)):
        _gap_lines(ax, real[real.k == k], BLUE, "-", "CelebA labels", min_n_test)
        if control is not None:
            _gap_lines(ax, control[control.k == k], ORANGE, "--", "control", min_n_test)
        ax.set_title(f"groups of {k}")
        ax.set_xlabel("t  (0 = noise, 1 = image)")
    axes[0].set_ylabel("|gap| per image, nats")
    axes[1].legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _save(fig, out)


def plot_joint_wins_vs_t(real, control, out):
    """Fraction of attribute subsets whose joint output predicts held-out labels better than the product
    (bootstrap interval above 0), and the reverse."""
    fig, axes = _panels(3)
    for ax, k in zip(axes, (2, 3, 4)):
        for df, ls, label in [(real, "-", "CelebA labels"), (control, "--", "control")]:
            if df is None:
                continue
            g = df[df.k == k].groupby("t")
            ax.plot(g.nll_diff_lo.apply(lambda s: (s > 0).mean()), color=BLUE, ls=ls, lw=2, marker="o", ms=5,
                    label=f"joint better ({label})")
            ax.plot(g.nll_diff_hi.apply(lambda s: (s < 0).mean()), color=ORANGE, ls=ls, lw=2, marker="o", ms=5,
                    label=f"product better ({label})")
        ax.set_title(f"subsets of {k} attributes")
        ax.set_xlabel("t  (0 = noise, 1 = image)")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("fraction of subsets")
    axes[1].legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _save(fig, out)


def plot_lift_vs_gap(table, real, out, t=1.0, min_n_test=30):
    """Does dataset-level dependence (step 1) predict dependence given the image (step 2, at t)?"""
    fig, axes = _panels(3, height=3.0)
    g = real[(real.t == t) & (real.n_test >= min_n_test)].merge(table[["name", "log_lift"]], on="name")
    for ax, k in zip(axes, (2, 3, 4)):
        d = g[g.k == k]
        ax.scatter(d.log_lift, d.mean_gap_pos, s=4, color=K_COLORS[k], alpha=0.4, lw=0)
        r = np.corrcoef(d.log_lift, d.mean_gap_pos)[0, 1] if len(d) > 2 else float("nan")
        ax.set_title(f"groups of {k}: {len(d):,} groups, r = {r:.2f}")
        ax.set_xlabel("log lift (label table)")
    axes[0].set_ylabel(f"mean gap at t = {t:g}, nats")
    _save(fig, out)


def plot_score_error_vs_t(err, out):
    """Size of naive guidance's direction error relative to the joint guidance direction, top groups."""
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for _, d in err.groupby("name"):
        ax.plot(d.t, d.relative_error, color=GRID, lw=0.8)
    med = err.groupby("t").relative_error.median()
    ax.plot(med.index, med.values, color=BLUE, lw=2, marker="o", ms=5, label=f"median over {err['name'].nunique()} groups")
    ax.set_xlabel("t  (0 = noise, 1 = image)")
    ax.set_ylabel("‖∇ gap‖ / ‖∇ log p_joint‖")
    ax.legend(fontsize=8)
    _save(fig, out)


def plot_classifier_performance(acc, out):
    """Validation performance of the per-t classifiers (val_accuracy.json written by classifier --accuracy)."""
    rows = sorted(((float(key[1:4]), m) for key, m in acc.items()), key=lambda r: r[0])
    ts = [t for t, _ in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 4.0))
    left.plot(ts, [100 * m["single_acc"] for _, m in rows], color=BLUE, lw=2, marker="o", ms=5, label="accuracy")
    left.plot(ts, [100 * m["single_balanced_acc"] for _, m in rows], color=ORANGE, lw=2, marker="o", ms=5,
              label="balanced accuracy")
    left.axhline(100 * rows[0][1]["single_majority_acc"], color=BLUE, lw=1, ls=":", label="always majority (accuracy)")
    left.axhline(50, color=ORANGE, lw=1, ls=":", label="always majority (balanced)")
    left.set_title("single outputs, mean over 40 attributes")
    left.set_ylabel("validation %")
    left.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.2))
    for k in (2, 3, 4):
        right.plot(ts, [100 * m[f"k{k}"]["joint_acc"] for _, m in rows], color=K_COLORS[k], lw=2, marker="o", ms=5,
                   label=f"{k} attributes, joint head")
        right.plot(ts, [100 * m[f"k{k}"]["product_acc"] for _, m in rows], color=K_COLORS[k], lw=1.5, ls="--",
                   label=f"{k} attributes, product")
        right.axhline(100 * rows[0][1][f"k{k}"]["majority_acc"], color=K_COLORS[k], lw=1, ls=":")
    right.set_title("exact pattern correct  (dotted: most common pattern)")
    right.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.2))
    for ax in (left, right):
        ax.set_xlabel("t  (0 = noise, 1 = image)")
    _save(fig, out)


def plot_noise_levels(imgs_uint8, ts, x0, out):
    """What each classifier sees: the same images at each noise level t."""
    x1 = to_float(imgs_uint8)
    rows = [noisy(x1, t, x0).clamp(-1, 1) for t in ts]
    grid = vutils.make_grid(torch.cat(rows), nrow=len(x1), padding=2, pad_value=1, normalize=True, value_range=(-1, 1))
    fig, ax = plt.subplots(figsize=(0.9 * len(x1) + 0.8, 0.9 * len(ts)))
    ax.imshow(grid.permute(1, 2, 0).numpy())
    ax.set_yticks([(i + 0.5) * 66 for i in range(len(ts))], [f"t={t:g}" for t in ts])
    ax.set_xticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    _save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/celeba/independence")
    ap.add_argument("--data", default="data/celeba/celeba64.npz")
    ap.add_argument("--real", default="celeba")
    ap.add_argument("--control", default="ci")
    ap.add_argument("--out", default="figures/celeba/independence")
    ap.add_argument("--performance_only", action="store_true", help="only the classifier-performance figure")
    args = ap.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    acc = json.load(open(RUNS / args.real / "val_accuracy.json"))
    plot_classifier_performance(acc, out / "fig7_classifier_performance.png")
    for key, m in sorted(acc.items()):
        print(f"{key}: step {m['step']}  acc {100 * m['single_acc']:.2f}  balanced {100 * m['single_balanced_acc']:.2f}  "
              + "  ".join(f"k{k} joint {100 * m[f'k{k}']['joint_acc']:.2f} product {100 * m[f'k{k}']['product_acc']:.2f}"
                          for k in (2, 3, 4)))
    if args.performance_only:
        return

    from flowtoy.gaussian_composition import naive_final_variance
    sim = pd.DataFrame({"w": [1, 2, 4, 8], "simulated": [naive_final_variance(1.0, w) for w in (1, 2, 4, 8)]})
    print("fig0 simulated naive variances:", sim.to_dict("records"))
    plot_gaussian_variance(sim, 1.0, out / "fig0_gaussian_variance.png")

    table = pd.read_csv(res / "label_table.csv.gz")
    plot_label_lift(table, out / "fig1_label_lift.png")

    def load(name, f):
        p = res / name / f
        return pd.read_csv(p) if p.exists() else None
    real_g, real_s = load(args.real, "by_group.csv.gz"), load(args.real, "by_subset.csv.gz")
    ci_g, ci_s = load(args.control, "by_group.csv.gz"), load(args.control, "by_subset.csv.gz")
    if real_g is not None:
        plot_gap_vs_t(real_g, ci_g, out / "fig2_gap_vs_t.png")
        plot_joint_wins_vs_t(real_s, ci_s, out / "fig3_joint_wins_vs_t.png")
        plot_lift_vs_gap(table, real_g, out / "fig4_lift_vs_gap.png")
        plot_score_error_vs_t(load(args.real, "score_error.csv"), out / "fig5_score_error_vs_t.png")
        for name in (args.real, args.control):
            p = out / f"step2_{name}.json"
            if p.exists():
                print(name, json.dumps(json.load(open(p)), indent=1))

    d = np.load(args.data)
    te = np.nonzero(d["split"] == SPLITS["test"])[0][:8]
    imgs = torch.from_numpy(d["images"][te]).permute(0, 3, 1, 2)
    plot_noise_levels(imgs, [0.2, 0.4, 0.6, 0.8, 0.9, 1.0], torch.randn(imgs.shape, generator=torch.Generator().manual_seed(0)),
                      out / "fig6_noise_levels.png")
    print("wrote figures to", out)


if __name__ == "__main__":
    main()
