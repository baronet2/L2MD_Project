"""Poster figure: KID vs real Blond & Male images (left, log scale) and classifier P(Blond & Male) (right)
against guidance weight w, naive composition vs multi-label guidance.

Reads results.json written by celebaflow.experiments (5000 samples per method, same noise x0, 100 Euler steps).
w = 0 is the unconditional model for both methods; w = 1, 2, 4 are the naive A+B and direct y={A,B} rows.
Colors match fig_poster.py: gold = naive (Blond), green = multi-label (Blond & Male).

    python -m celebaflow.fig_poster_curve --run figures/celeba/blond_male_bal_pj0.3 --out figures/celeba/poster_curve
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
GOLD, GREEN = "#eda100", "#1baf7a"
WEIGHTS = (1, 2, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="figures/celeba/blond_male_bal_pj0.3")
    ap.add_argument("--out", default="figures/celeba/poster_curve")
    args = ap.parse_args()

    res = json.load(open(Path(args.run) / "results.json"))["results"]
    ws = [0, *WEIGHTS]
    keys = {"Naive Composition": ("naive A+B (w={})", GOLD), "Joint Guidance": ("direct y={{A,B}} (w={})", GREEN)}
    metric = {"ab": lambda k: res[k]["categories"]["A & B"], "kid": lambda k: res[k]["kid_vs_real_AB"] * 1e3}

    plt.rcParams.update({"font.size": 30, "axes.labelsize": 37.5, "xtick.labelsize": 32.5, "ytick.labelsize": 32.5,
                         "legend.fontsize": 32.5, "axes.labelcolor": INK, "legend.frameon": False,
                         "axes.titlesize": 40, "axes.titleweight": "bold", "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(1, 2, figsize=(24, 8.5), gridspec_kw={"wspace": 0.3})
    for ax, m in zip(axes, ["kid", "ab"]):
        f = metric[m]
        for name, (fmt, c) in keys.items():
            ys = [f("uncond")] + [f(fmt.format(w)) for w in WEIGHTS]
            ax.plot(ws, ys, color=c, lw=5, marker="o", ms=15, label=name, clip_on=False, zorder=3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
            ax.spines[sp].set_linewidth(1.5)
        ax.tick_params(colors=INK, width=1.5, length=9)
        ax.tick_params(which="minor", colors=MUTED, width=1.2, length=5)
        ax.grid(axis="y", which="major", color=GRID, lw=1.2)
        ax.set_axisbelow(True)
        ax.set_xticks(ws)
        ax.set_xlim(-0.15, 4.15)
        ax.set_xlabel("Guidance Weight w")

    ax = axes[1]
    ax.set_title("Classifier Score (↑)", pad=40)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_yticks([k / 10 for k in range(11)], minor=True)
    ax.set_ylabel("P(Blond) × P(Male)")

    ax = axes[0]
    ax.set_title("Distribution Score (↓)", pad=40)
    ax.set_yscale("log")
    ax.set_ylim(1.5, 60)
    ax.set_yticks([3, 10, 30])
    ax.set_yticklabels(["3", "10", "30"])
    ax.set_yticks([2, 4, 5, 6, 7, 8, 9, 20, 40, 50, 60], minor=True)
    ax.set_yticklabels([], minor=True)
    ax.set_ylabel("KID")
    ax.text(0, 1.02, "×10⁻³", transform=ax.transAxes, ha="center", va="bottom", fontsize=26)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.915, 0.5), handlelength=1.6, labelspacing=1.0,
               title="Method", title_fontproperties={"size": 37.5}, alignment="center")
    out = Path(args.out)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", transparent=(ext != "png"))
    print("saved", out)


if __name__ == "__main__":
    main()
