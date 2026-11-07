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
from celebaflow.independence import load_test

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
    axes[0].set_ylabel(r"$|\log p(S \mid x_t) - \sum_{a \in S} \log p(a \mid x_t)|$" + "\nper image")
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
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1)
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
    axes[0].set_ylabel(r"mean of $\log p(S \mid x) - \sum_{a \in S} \log p(a \mid x)$" + f"\n(t = {t:g})")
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


BOTH = 3   # cell index of "both attributes present" (bit i = attribute i of the pair)


def plot_pair_examples(probs, x1, attrs, x0, attr_names, out):
    """One test image per attribute pair, at each noise level, with the probability that both attributes are
    present from the joint output and from the product of the two single outputs. The image is a typical one:
    among those labelled with both, the one with the median gap |log joint - log product| averaged over t."""
    ts, pairs = probs["ts"], probs["pairs"]
    fig = plt.figure(figsize=(1.25 * len(ts) + 0.6, 3.0 * len(pairs)))
    gs = fig.add_gridspec(2 * len(pairs), len(ts), height_ratios=[1, 1.25] * len(pairs), hspace=0.6)
    for j, (a, b) in enumerate(pairs):
        pj, pp = np.exp(probs["joint"][:, j, :, BOTH]), np.exp(probs["prod"][:, j, :, BOTH])     # (T, N)
        labelled = (attrs[:, a] & attrs[:, b]).numpy()
        gap = np.abs(probs["joint"][:, j, :, BOTH] - probs["prod"][:, j, :, BOTH]).mean(0)
        idx = np.nonzero(labelled)[0]
        i = int(idx[np.argsort(gap[idx])[len(idx) // 2]])
        for c, t in enumerate(ts):
            ax = fig.add_subplot(gs[2 * j, c])
            img = noisy(to_float(x1[i:i + 1]), float(t), x0[i:i + 1]).clamp(-1, 1)[0]
            ax.imshow(((img + 1) / 2).permute(1, 2, 0).numpy())
            ax.set_axis_off()
            ax.set_title(f"t = {t:g}")
        ax = fig.add_subplot(gs[2 * j + 1, :])
        x = np.arange(len(ts))                         # one position per image column above
        ax.plot(x, pj[:, i], color=BLUE, marker="o", ms=6, lw=2, label="joint output   p(A, B | x_t)")
        ax.plot(x, pp[:, i], color=ORANGE, marker="o", ms=6, lw=2, label="product   p(A | x_t) · p(B | x_t)")
        ax.set_xlim(-0.5, len(ts) - 0.5)
        ax.set_xticks(x, [f"{t:g}" for t in ts])
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1)
        if j == len(pairs) - 1:
            ax.set_xlabel("t  (0 = noise, 1 = image)")
        ax.set_ylabel("p(both present), log")
        ax.set_title(f"A = {attr_names[a]},  B = {attr_names[b]}")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=9)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_pair_scatter(real, control, attr_names, j, out, lo=-5):
    """Every test image: log10 p(both present | x_t) from the joint output vs from the product, per t, for the
    real labels and the control. Points on the dashed diagonal are images where the two agree."""
    ts, (a, b) = real["ts"], real["pairs"][j]
    fig, axes = plt.subplots(2, len(ts), figsize=(1.9 * len(ts), 4.4), sharex=True, sharey=True, squeeze=False)
    for r, (probs, label) in enumerate([(real, "CelebA labels"), (control, "control")]):
        for c, t in enumerate(ts):
            ax = axes[r, c]
            lj, lp = probs["joint"][c, j, :, BOTH], probs["prod"][c, j, :, BOTH]
            ax.hexbin(np.clip(lp / np.log(10), lo, 0), np.clip(lj / np.log(10), lo, 0), gridsize=35, bins="log",
                      cmap="Blues", mincnt=1, extent=(lo, 0, lo, 0), linewidths=0)
            ax.plot([lo, 0], [lo, 0], color=MUTED, lw=0.8, ls="--")
            med = np.median(np.abs(lj - lp))
            ax.text(0.04, 0.96, r"median $|\ln p(A,B \mid x_t) - \ln p(A \mid x_t)p(B \mid x_t)|$" + f"\n= {med:.2f}",
                    transform=ax.transAxes,
                    va="top", fontsize=7, color=MUTED)
            if r == 0:
                ax.set_title(f"t = {t:g}")
            if r == 1:
                ax.set_xlabel(r"$\log_{10} p(A \mid x_t)\,p(B \mid x_t)$")
            if c == 0:
                ax.set_ylabel(f"{label}\n" + r"$\log_{10} p(A, B \mid x_t)$")
    fig.suptitle(f"A = {attr_names[a]}=1,  B = {attr_names[b]}=1;  one point per test image ({lj.shape[0]:,})")
    _save(fig, out)


def subset_title(subset, attr_names, cell=None):
    """'Gray_Hair, Receding_Hairline', or with a cell 'Gray_Hair=1, Receding_Hairline=0'."""
    attrs = [int(a) for a in str(subset).split("-")]
    if cell is None:
        return ", ".join(attr_names[a] for a in attrs)
    return ", ".join(f"{attr_names[a]}={(int(cell) >> i) & 1}" for i, a in enumerate(attrs))


def exact_accuracy(lp, cell):
    """lp (T, N, 2^k) log-probs, cell (N,) true cells -> (T,) fraction of images whose most likely cell is right."""
    return (lp.argmax(-1) == cell[None]).mean(-1)


def plot_joint_vs_product_aggregate(acc, by_subset, out):
    """All subsets with a joint output, per size k: exact-pattern accuracy (validation) and mean held-out
    log-loss (test) of the joint output and of the product, vs noise level t."""
    rows = sorted(((float(key[1:4]), m) for key, m in acc.items()), key=lambda r: r[0])
    ts = [t for t, _ in rows]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.6), sharex=True, squeeze=False)
    for c, k in enumerate((2, 3, 4)):
        ax = axes[0, c]
        ax.plot(ts, [100 * m[f"k{k}"]["joint_acc"] for _, m in rows], color=BLUE, lw=2, marker="o", ms=5,
                label="joint output")
        ax.plot(ts, [100 * m[f"k{k}"]["product_acc"] for _, m in rows], color=ORANGE, lw=2, marker="o", ms=5,
                ls="--", label="product of single outputs")
        ax.set_title(f"subsets of {k} attributes")
        g = by_subset[by_subset.k == k].groupby("t")
        ax = axes[1, c]
        ax.plot(g.nll_joint.mean(), color=BLUE, lw=2, marker="o", ms=5)
        ax.plot(g.nll_prod.mean(), color=ORANGE, lw=2, marker="o", ms=5, ls="--")
        ax.set_xlabel("t  (0 = noise, 1 = image)")
    axes[0, 0].set_ylabel("exact-pattern accuracy, %\n(validation)")
    axes[1, 0].set_ylabel(r"mean $-\log p(\mathrm{true\ pattern} \mid x_t)$" + "\n(test, lower is better)")
    axes[0, 1].legend(fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.12))
    _save(fig, out)


def plot_subset_accuracy(d, attr_names, out):
    """One panel per chosen subset: exact-pattern accuracy on the test images of the joint output and of the
    product, vs noise level t."""
    ts, n = d["ts"], len(d["subsets"])
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.0 * ((n + 1) // 2), 7.6), sharex=True, squeeze=False)
    for j, ax in enumerate(axes.flat):
        if j >= n:
            ax.set_visible(False)
            continue
        ax.plot(ts, 100 * exact_accuracy(d[f"joint_{j}"], d[f"cell_{j}"]), color=BLUE, lw=2, marker="o", ms=5,
                label="joint output")
        ax.plot(ts, 100 * exact_accuracy(d[f"prod_{j}"], d[f"cell_{j}"]), color=ORANGE, lw=2, marker="o", ms=5,
                ls="--", label="product of single outputs")
        title = subset_title(d["subsets"][j], attr_names).replace(", ", "\n")
        ax.set_title(f"{title}\n({d['kinds'][j]})", fontsize=8)
        if j >= (n + 1) // 2:
            ax.set_xlabel("t")
        if j % ((n + 1) // 2) == 0:
            ax.set_ylabel("exact-pattern accuracy, %")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
    fig.savefig(out)
    plt.close(fig)


def fmt_p(p):
    return f"{p:.2f}" if p >= 0.01 else f"{p:.0e}"


def true_pattern_example(d, j, strongest):
    """Log-probs of each image's true pattern, joint and product (T, N), and the example image: a typical one
    (median over images of |log J - log P| averaged over t), or with strongest=True the one where the joint gives
    the true pattern the most extra probability, max over images of mean_t (J - P) in probability. (A log ratio
    would favour images where both are tiny, which are mostly label errors.) Only images whose true pattern gets
    p >= 0.5 from both at the last t (clean image) are eligible, so the label is one the classifiers agree with."""
    cell = d[f"cell_{j}"]
    lj = np.take_along_axis(d[f"joint_{j}"], cell[None, :, None], -1)[..., 0]
    lp = np.take_along_axis(d[f"prod_{j}"], cell[None, :, None], -1)[..., 0]
    if strongest:
        agrees = (lj[-1] > np.log(0.5)) & (lp[-1] > np.log(0.5))        # the clean-image classifiers back the label
        i = int(np.where(agrees, (np.exp(lj) - np.exp(lp)).mean(0), -np.inf).argmax())
    else:
        gap = np.abs(lj - lp).mean(0)
        i = int(np.argsort(gap)[len(gap) // 2])
    return lj, lp, i


def plot_subset_curves(d, x1, x0, attr_names, out, strongest=True):
    """Per subset: the example test image at each noise level, and below it the probability of its true pattern
    from the joint output and from the product, vs t (log scale)."""
    ts, n = d["ts"], len(d["subsets"])
    fig = plt.figure(figsize=(1.25 * len(ts) + 0.6, 2.7 * n))
    gs = fig.add_gridspec(2 * n, len(ts), height_ratios=[1.3, 1] * n, hspace=0.75, top=0.975, bottom=0.03)
    for j in range(n):
        lj, lp, i = true_pattern_example(d, j, strongest)
        for c, t in enumerate(ts):
            ax = fig.add_subplot(gs[2 * j, c])
            img = noisy(to_float(x1[i:i + 1]), float(t), x0[i:i + 1]).clamp(-1, 1)[0]
            ax.imshow(((img + 1) / 2).permute(1, 2, 0).numpy())
            ax.set_axis_off()
            if j == 0:
                ax.set_title(f"t = {t:g}")
        ax = fig.add_subplot(gs[2 * j + 1, :])
        x = np.arange(len(ts))
        ax.plot(x, np.exp(lj[:, i]), color=BLUE, marker="o", ms=6, lw=2, label="joint output")
        ax.plot(x, np.exp(lp[:, i]), color=ORANGE, marker="o", ms=6, lw=2, ls="--", label="product of single outputs")
        ax.set_xlim(-0.5, len(ts) - 0.5)
        ax.set_xticks(x, [f"{t:g}" for t in ts])
        ax.set_yscale("log")
        ax.set_ylim(min(1e-2, np.exp(min(lj[:, i].min(), lp[:, i].min())) / 2), 1.2)
        ax.set_ylabel("p(true pattern)")
        ax.set_title(subset_title(d["subsets"][j], attr_names, d[f"cell_{j}"][i]), fontsize=8)
        if j == n - 1:
            ax.set_xlabel("t  (0 = noise, 1 = image)")
    which = "strongest example per subset (selected for the largest joint − product probability)" if strongest \
        else "typical example per subset"
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=2,
               fontsize=9, title=which, title_fontsize=9)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_subset_examples(d, x1, x0, attr_names, out, strongest=False):
    """One test image per chosen subset (rows) at each noise level (columns), each with the probability of the
    image's true pattern from the joint output (J) and from the product (P); see true_pattern_example for which
    image."""
    ts, n = d["ts"], len(d["subsets"])
    fig, axes = plt.subplots(n, len(ts), figsize=(1.35 * len(ts) + 2.6, 1.75 * n), squeeze=False)
    for j in range(n):
        lj, lp, i = true_pattern_example(d, j, strongest)
        cell = d[f"cell_{j}"]
        for c, t in enumerate(ts):
            ax = axes[j, c]
            img = noisy(to_float(x1[i:i + 1]), float(t), x0[i:i + 1]).clamp(-1, 1)[0]
            ax.imshow(((img + 1) / 2).permute(1, 2, 0).numpy())
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_xlabel(f"J {fmt_p(np.exp(lj[c, i]))}   P {fmt_p(np.exp(lp[c, i]))}", fontsize=7.5)
            if j == 0:
                ax.set_title(f"t = {t:g}")
        label = subset_title(d["subsets"][j], attr_names, cell[i]).replace(", ", "\n")
        axes[j, 0].set_ylabel(f"{label}\n({d['kinds'][j]})", fontsize=7, rotation=0, ha="right", va="center",
                              labelpad=6)
    fig.tight_layout(h_pad=0.6)
    which = "strongest example per subset (selected for the largest J − P)" if strongest else "typical example per subset"
    fig.suptitle(f"p(true pattern | x_t):  J = joint output,  P = product of single outputs\n{which}", y=1.01)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


SINGLE_GRAY = "#a3a29e"


def true_log_probs(d, j, r, ti, i):
    """For subset j, run r, noise level index ti and test image i, at the image's true pattern: the single
    outputs' log p(attribute = its value) (k,), their sum (the product's log-prob) and the joint log-prob."""
    cell = int(d[f"cell_{j}"][i])
    single = d[f"single_{j}"][r, ti, i]                                                  # (k, 2)
    singles = np.array([single[a, (cell >> a) & 1] for a in range(len(single))])
    return singles, singles.sum(), float(d[f"joint_{j}"][r, ti, i, cell])


def pick_example(d, j, r, ti, guard_ti, baseline_ti=None, sign=1):
    """The test image with the largest joint - product gap at its true pattern (run r, noise index ti), or with
    baseline_ti the largest increase of that gap from baseline_ti to ti. Only images whose true pattern gets
    joint p >= 0.5 from run r on the clean image (guard_ti) are eligible: labels the classifier agrees with, so
    the example is not a label error. sign=-1 picks the most negative instead (product above the joint)."""
    cell = d[f"cell_{j}"]
    bits = (cell[:, None] >> np.arange(d[f"single_{j}"].shape[-2])) & 1

    def gap(t_index):
        joint = np.take_along_axis(d[f"joint_{j}"][r, t_index], cell[:, None], 1)[:, 0]
        prod = np.take_along_axis(d[f"single_{j}"][r, t_index], bits[..., None], 2)[..., 0].sum(1)
        return joint - prod

    score = sign * (gap(ti) if baseline_ti is None else gap(ti) - gap(baseline_ti))
    clean_joint = np.take_along_axis(d[f"joint_{j}"][r, guard_ti], cell[:, None], 1)[:, 0]
    return int(np.where(clean_joint >= np.log(0.5), score, -np.inf).argmax())


def draw_log_probs(ax, singles, prod, joint, labels, x="x", ticklabels=True):
    """Horizontal bars for one image: log p(a_i | x) per attribute, their sum (the product's log-prob) and the
    joint log p(a_1, ..., a_k | x); each value written at its bar, Delta = joint - sum above the panel, right."""
    vals = list(singles) + [prod, joint]
    names = [f"log p({lab} | {x})" for lab in labels] + \
        [rf"$\Sigma_i \log p(a_i \mid {x})$", rf"$\log p(a_1, \ldots, a_k \mid {x})$"]
    colors = [SINGLE_GRAY] * len(singles) + [ORANGE, BLUE]
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=colors, height=0.72)
    for yy, v in zip(y, vals):
        ax.text(v, yy, f"{v:.2f} ", va="center", ha="right", fontsize=6)
    ax.set_yticks(y, names if ticklabels else [])
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=2, pad=1.5)
    ax.set_title(rf"$\Delta$ = {joint - prod:+.2f}", loc="right", fontsize=6.5, pad=1.5)


def plot_clean_dependence(d, x1, attr_names, out):
    """Labels dependent given the clean face: per subset (rows), the selected test image (pick_example on the
    CelebA-label classifier at t = 1) and the log-probs of its labelled pattern from the CelebA-label classifier
    and from the control classifier, trained on labels drawn independently per attribute given the image, whose
    Delta is classifier error alone."""
    n, t1 = len(d["subsets"]), list(d["ts"]).index(1.0)
    height = 0.95 * n + 0.55
    with plt.rc_context({"font.size": 6.5, "axes.titlesize": 7, "axes.linewidth": 0.6, "grid.linewidth": 0.4,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6}):
        fig = plt.figure(figsize=(7.0, height))
        top, bottom = 1 - 0.3 / height, 0.62 / height
        img_gs = fig.add_gridspec(n, 1, left=0.03, right=0.14, top=top, bottom=bottom, hspace=0.45)
        bar_gs = fig.add_gridspec(n, 2, left=0.37, right=0.965, top=top, bottom=bottom, hspace=0.45, wspace=0.08)
        for j in range(n):
            i = pick_example(d, j, 0, t1, t1)
            labels = subset_title(d["subsets"][j], attr_names, d[f"cell_{j}"][i]).split(", ")
            ax_img = fig.add_subplot(img_gs[j, 0])
            ax_img.imshow(((to_float(x1[i]) + 1) / 2).permute(1, 2, 0).numpy())
            ax_img.set_axis_off()
            rows = [true_log_probs(d, j, r, t1, i) for r in (0, 1)]
            lo = min(min(s.min(), p, jn) for s, p, jn in rows) * 1.25 - 0.4
            for r in (0, 1):
                ax = fig.add_subplot(bar_gs[j, r])
                draw_log_probs(ax, *rows[r], labels, ticklabels=(r == 0))
                ax.set_xlim(lo, 0)
                if j == n - 1:
                    ax.set_xlabel(r"$\log p(\cdot \mid x)$,  x = clean image (t = 1)")
        for c, header in ((0.52, "classifier trained on CelebA labels"),
                          (0.82, "control: trained on labels independent given x")):
            fig.text(c, 1 - 0.06 / height, header, ha="center", va="top", fontsize=7)
        fig.text(0.67, 0.04 / height, r"$\Delta = \log p(a_1, \ldots, a_k \mid x) - \Sigma_i \log p(a_i \mid x)$",
                 ha="center", va="bottom", fontsize=6.5)
        fig.savefig(out, dpi=300)
        plt.close(fig)


def label_line_ends(ax, items, x_end, x, min_gap=0.17):
    """Direct labels right of the line ends (at x_end): items = [(y, text, color)]; a thin leader in the line's
    color joins each line end to its label at x. Labels closer than min_gap (fraction
    of the y range) are pushed down so they do not overlap."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi)                      # keep the leaders from rescaling the axis
    gap = (hi - lo) * min_gap
    placed = None
    for y_end, text, color in sorted(items, key=lambda it: -it[0]):
        y = y_end if placed is None else min(y_end, placed - gap)
        ax.plot([x_end, x - 0.04], [y_end, y], color=color, lw=0.7, clip_on=False)
        ax.text(x, y, text, color=INK, fontsize=6, va="center", ha="left", clip_on=False)
        placed = y


def random_example(d, j, seed=0):
    """A random test image with group j's pattern (d["group_cells"]) whose pattern the CelebA-label classifier
    backs on the clean image (joint p >= 0.5): chosen without looking at the joint - product gap."""
    cell, t1 = d["group_cells"][j], list(d["ts"]).index(1.0)
    idx = np.nonzero(d[f"cell_{j}"] == cell)[0]
    backed = idx[d[f"joint_{j}"][0, t1, idx, cell] >= np.log(0.5)]
    return int(np.random.default_rng(seed + j).choice(backed if len(backed) else idx))


def plot_example_rows(d, x1, x0, attr_names, out, mode="logp"):
    """Per random example group (rows; see pick_by_lift and random_example): the test image at every noise level,
    and under it, vs t, from the classifier trained on CelebA labels:
    mode "logp": log p(a_i | x_t) per attribute, their sum (the product) and log p(a_1..a_k | x_t) (the joint);
    mode "grad": the joint's and the product's guidance directions, g_J = grad log p(a_1..a_k | x_t) and
    g_P = sum_i grad log p(a_i | x_t), compared by ||g_J - g_P|| / ||g_J|| and the cosine distance 1 - cos."""
    ts = list(d["ts"])
    n, T = len(d["subsets"]), len(ts)
    with plt.rc_context({"font.size": 7, "axes.titlesize": 7, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.linewidth": 0.4}):
        height = 1.5 * n + (0.55 if mode == "grad" else 0.35)
        fig = plt.figure(figsize=(7.0, height))
        gs = fig.add_gridspec(2 * n, T, height_ratios=[1, 1.1] * n, hspace=0.12, wspace=0.04,
                              left=0.24, right=0.8, top=0.985, bottom=(0.55 if mode == "grad" else 0.35) / height + 0.03)
        x = np.arange(T)
        for j in range(n):
            i = random_example(d, j)
            names = subset_title(d["subsets"][j], attr_names, d["group_cells"][j]).split(", ")
            for c, t in enumerate(ts):
                ax = fig.add_subplot(gs[2 * j, c])
                img = noisy(to_float(x1[i:i + 1]), float(t), x0[i:i + 1]).clamp(-1, 1)[0]
                ax.imshow(((img + 1) / 2).permute(1, 2, 0).numpy())
                ax.set_axis_off()
                if j == 0:
                    ax.set_title(f"t = {t:g}", pad=2)
                if c == 0:
                    ax.text(-0.08, 0.5, "\n".join(names) + f"\n{d['kinds'][j]}\n(log lift {d['lifts'][j]:+.2f})",
                            transform=ax.transAxes, ha="right", va="center", fontsize=6.5)
            ax = fig.add_subplot(gs[2 * j + 1, :])
            if mode == "logp":
                parts = [true_log_probs(d, j, 0, ti, i) for ti in range(T)]
                singles = np.array([p[0] for p in parts])
                prod, joint = np.array([p[1] for p in parts]), np.array([p[2] for p in parts])
                for a in range(singles.shape[1]):
                    ax.plot(x, singles[:, a], color=SINGLE_GRAY, lw=0.9)
                ax.fill_between(x, prod, joint, where=joint >= prod, interpolate=True, color=BLUE, alpha=0.12, lw=0)
                ax.fill_between(x, prod, joint, where=joint < prod, interpolate=True, color=ORANGE, alpha=0.12, lw=0)
                ax.plot(x, prod, color=ORANGE, lw=1.6, marker="o", ms=2.5)
                ax.plot(x, joint, color=BLUE, lw=1.6, marker="o", ms=2.5)
                items = [(singles[-1, a], names[a], MUTED) for a in range(len(names))] + \
                    [(prod[-1], r"$\Sigma_i$", ORANGE), (joint[-1], "joint", BLUE)]
                ax.set_ylabel(r"$\log p(\cdot \mid x_t)$")
            else:
                pos = int(np.nonzero(d[f"grad_index_{j}"] == i)[0][0])
                rel = d[f"grad_norm_diff_{j}"][:, pos] / d[f"grad_norm_joint_{j}"][:, pos]
                cos_dist = 1 - d[f"grad_cos_{j}"][:, pos]
                ax.axhline(0, color=MUTED, lw=0.6)
                ax.plot(x, rel, color=INK, lw=1.6, marker="o", ms=2.5)
                ax.plot(x, cos_dist, color=AQUA, lw=1.6, marker="o", ms=2.5)
                items = [(rel[-1], "relative difference", INK), (cos_dist[-1], "cosine distance", AQUA)]
                ax.set_ylim(bottom=-0.05)
            ax.set_xlim(-0.5, T - 0.5)
            ax.set_xticks(x, [f"{t:g}" for t in ts] if j == n - 1 else [])
            ax.tick_params(length=2, pad=1.5)
            label_line_ends(ax, items, x_end=T - 1, x=T - 0.4)
        ax.set_xlabel("t")
        if mode == "logp":
            handles = [plt.Line2D([], [], color=SINGLE_GRAY, lw=0.9),
                       plt.Line2D([], [], color=ORANGE, lw=1.6, marker="o", ms=2.5),
                       plt.Line2D([], [], color=BLUE, lw=1.6, marker="o", ms=2.5)]
            texts = [r"$\log p(a_i \mid x_t)$", r"$\Sigma_i \log p(a_i \mid x_t)$", r"$\log p(a_1, \ldots, a_k \mid x_t)$"]
        else:
            handles = [plt.Line2D([], [], color=INK, lw=1.6, marker="o", ms=2.5),
                       plt.Line2D([], [], color=AQUA, lw=1.6, marker="o", ms=2.5)]
            texts = [r"relative difference $\|g_J - g_P\| \,/\, \|g_J\|$", r"cosine distance $1 - \cos(g_J, g_P)$"]
            fig.text(0.52, 0.0, r"$g_J = \nabla_{x_t} \log p(a_1, \ldots, a_k \mid x_t)$,   "
                                r"$g_P = \Sigma_i \nabla_{x_t} \log p(a_i \mid x_t)$", ha="center", va="bottom")
        fig.legend(handles, texts, loc="lower center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.52, 0.02 if mode == "grad" else 0.0))
        fig.savefig(out, dpi=300)
        plt.close(fig)


def plot_gradient_groups(g, out):
    """Random groups by kind (pick_by_lift), comparing the joint's and the product's guidance directions
    g_J = grad log p(a_1..a_k | x_t) and g_P = sum_i grad log p(a_i | x_t) on test images with the group: per group
    the median over images of ||g_J - g_P|| / ||g_J||, and the mean over images of the cosine distance 1 - cos;
    lines are the median over groups, shading the interquartile range; CelebA-label classifier solid, control
    dashed."""
    g = g.assign(cos_dist=1 - g.cos_mean)
    kinds = list(g.kind.unique())
    colors = dict(zip(["co-occur more than chance", "co-occur less than chance", "independent"], [BLUE, ORANGE, AQUA]))
    with plt.rc_context({"font.size": 7, "axes.linewidth": 0.6, "grid.linewidth": 0.4}):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
        for ax, col, ylabel in ((axes[0], "rel_error_median", r"relative difference $\|g_J - g_P\| \,/\, \|g_J\|$"),
                                (axes[1], "cos_dist", r"cosine distance $1 - \cos(g_J, g_P)$")):
            for kind in kinds:
                for run, ls in zip(g.run.unique(), ("-", "--")):
                    q = g[(g.kind == kind) & (g.run == run)].groupby("t")[col].quantile([0.25, 0.5, 0.75]).unstack()
                    ax.plot(q.index, q[0.5], color=colors[kind], ls=ls, lw=1.5, marker="o", ms=2.5)
                    if ls == "-":
                        ax.fill_between(q.index, q[0.25], q[0.75], color=colors[kind], alpha=0.12, lw=0)
            ax.set_xlabel("t")
            ax.set_ylabel(ylabel)
            ax.set_ylim(bottom=0)
            ax.tick_params(length=2, pad=1.5)
        handles = [plt.Line2D([], [], color=colors[k], lw=1.5) for k in kinds] + \
            [plt.Line2D([], [], color=MUTED, lw=1.5, ls=ls) for ls in ("-", "--")]
        labels = kinds + ["classifier trained on CelebA labels", "control (labels independent given x)"]
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.06))
        fig.text(0.5, 0.0, r"$g_J = \nabla_{x_t} \log p(a_1, \ldots, a_k \mid x_t)$,   "
                           r"$g_P = \Sigma_i \nabla_{x_t} \log p(a_i \mid x_t)$", ha="center", va="bottom")
        fig.tight_layout(rect=(0, 0.2, 1, 1))
        fig.savefig(out, dpi=300)
        plt.close(fig)


def plot_lift_vs_gap_by_t(table, real, control, out, min_n_test=30):
    """Every group (sizes 2-4 pooled), one panel per t: the classifier's mean gap on test images with the group,
    log p(S | x_t) - sum_a log p(a | x_t), against the count-based log lift on training labels,
    log P(S) - sum_a log P(a). Rows: CelebA-label classifier, control. Dashed: the diagonal."""
    ts = sorted(real.t.unique())
    with plt.rc_context({"font.size": 7, "axes.linewidth": 0.6, "grid.linewidth": 0.4}):
        fig, axes = plt.subplots(2, len(ts), figsize=(7.0, 2.7), sharex=True, sharey=True, squeeze=False)
        for r, (df, label) in enumerate(((real, "CelebA labels"), (control, "control"))):
            g = df[df.n_test >= min_n_test].merge(table[["name", "log_lift"]], on="name")
            for c, t in enumerate(ts):
                ax, d = axes[r, c], g[g.t == t]
                ax.hexbin(d.log_lift, d.mean_gap_pos, gridsize=30, bins="log", cmap="Blues", mincnt=1,
                          extent=(-3, 3, -3, 3), linewidths=0)
                ax.plot([-3, 3], [-3, 3], color=MUTED, lw=0.6, ls="--")
                ax.text(0.04, 0.96, f"r = {np.corrcoef(d.log_lift, d.mean_gap_pos)[0, 1]:.2f}",
                        transform=ax.transAxes, va="top", fontsize=6.5)
                ax.tick_params(length=2, pad=1.5)
                if r == 0:
                    ax.set_title(f"t = {t:g}", pad=2)
                if r == 1:
                    ax.set_xlabel(r"$\log P(S) - \Sigma_a \log P(a)$", fontsize=6)
            axes[r, 0].set_ylabel(f"{label}\n" + r"$\log p(S \mid x_t) - \Sigma_a \log p(a \mid x_t)$", fontsize=6)
        fig.tight_layout(pad=0.3)
        fig.savefig(out, dpi=300)
        plt.close(fig)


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
        if ci_g is not None:
            plot_lift_vs_gap_by_t(table, real_g, ci_g, out / "fig18_lift_vs_gap_by_t.png")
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

    paths = [res / "pairs" / f"{n}.npz" for n in (args.real, args.control)]
    if all(p.exists() for p in paths):
        real_p, ci_p = (dict(np.load(p)) for p in paths)
        names = [str(n) for n in d["attr_names"]]
        x1, attrs, x0 = load_test(args.data, dev="cpu")
        plot_pair_examples(real_p, x1, attrs, x0, names, out / "fig8_pair_examples.png")
        for j, (a, b) in enumerate(real_p["pairs"]):
            plot_pair_scatter(real_p, ci_p, names, j, out / f"fig9_pair_scatter_{names[a]}_{names[b]}.png")
            for label, p in (("real", real_p), ("control", ci_p)):
                gap = np.abs(p["joint"][:, j, :, BOTH] - p["prod"][:, j, :, BOTH])                 # (T, N)
                print(f"{names[a]} & {names[b]} {label}: median |gap| per t",
                      np.round(np.median(gap, 1), 3).tolist(), "| frac > log 2:",
                      np.round((gap > np.log(2)).mean(1), 3).tolist())
    sub_path = res / "subsets" / f"{args.real}.npz"
    if sub_path.exists() and real_s is not None:
        sd = dict(np.load(sub_path))
        names = [str(n) for n in d["attr_names"]]
        x1, _, x0 = load_test(args.data, dev="cpu")
        plot_joint_vs_product_aggregate(acc, real_s, out / "fig10_joint_vs_product_aggregate.png")
        plot_subset_accuracy(sd, names, out / "fig11_subset_accuracy.png")
        plot_subset_examples(sd, x1, x0, names, out / "fig12_subset_examples.png")
        plot_subset_examples(sd, x1, x0, names, out / "fig13_subset_examples_strongest.png", strongest=True)
        for j, s in enumerate(sd["subsets"]):
            aj, ap_ = (np.round(100 * exact_accuracy(sd[f"{m}_{j}"], sd[f"cell_{j}"]), 1).tolist() for m in ("joint", "prod"))
            print(f"{sd['kinds'][j]:11s} {subset_title(s, names)}: joint {aj} product {ap_}")
    ex_path = res / "subsets" / "examples.npz"
    lift_path = res / "subsets" / "examples_lift.npz"
    if ex_path.exists():
        ed = dict(np.load(ex_path))
        names = [str(n) for n in d["attr_names"]]
        x1, _, x0 = load_test(args.data, dev="cpu")
        plot_clean_dependence(ed, x1, names, out / "fig14_clean_dependence_examples.png")

    if lift_path.exists():
        ld = dict(np.load(lift_path))
        names = [str(n) for n in d["attr_names"]]
        x1, _, x0 = load_test(args.data, dev="cpu")
        plot_example_rows(ld, x1, x0, names, out / "fig15_logp_examples.png", mode="logp")
        plot_example_rows(ld, x1, x0, names, out / "fig16_gradient_examples.png", mode="grad")
    grad_path = res / "subsets" / "gradient_groups.csv"
    if grad_path.exists():
        gg = pd.read_csv(grad_path)
        plot_gradient_groups(gg, out / "fig17_gradient_groups.png")
        print(gg.assign(cos_dist=1 - gg.cos_mean).groupby(["run", "kind", "t"])[["rel_error_median", "cos_dist"]]
              .median().round(3).to_string())

    gain_path = res / "subsets" / f"{args.real}_gain.npz"
    if gain_path.exists():
        gd, top = dict(np.load(gain_path)), out / "top_gain"
        top.mkdir(exist_ok=True)
        names = [str(n) for n in d["attr_names"]]
        x1, _, x0 = load_test(args.data, dev="cpu")
        plot_subset_curves(gd, x1, x0, names, top / "fig8_subset_curves_strongest.png")
        plot_subset_accuracy(gd, names, top / "fig11_subset_accuracy.png")
        plot_subset_examples(gd, x1, x0, names, top / "fig12_subset_examples.png")
        plot_subset_examples(gd, x1, x0, names, top / "fig12_subset_examples_strongest.png", strongest=True)
        for j, s in enumerate(gd["subsets"]):
            lj, lp, _ = true_pattern_example(gd, j, False)
            print(f"top gain {subset_title(s, names)}: test mean log J - log P per t",
                  np.round((lj - lp).mean(1), 3).tolist())
    print("wrote figures to", out)


if __name__ == "__main__":
    main()
