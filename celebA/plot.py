import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
GOLD, GREEN = "#eda100", "#1baf7a"
WEIGHTS = (1, 2, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="celebA/results.json")
    ap.add_argument("--out", default="figures/poster_curve")
    args = ap.parse_args()

    res = json.load(open(args.results))
    ws = [0, *WEIGHTS]
    keys = {"Naive Composition": ("naive_w{}", GOLD), "Joint Guidance": ("joint_w{}", GREEN)}
    metric = {"ab": lambda k: res[k]["frac_blond_male"], "kid": lambda k: res[k]["kid"] * 1e3}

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
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight", transparent=(ext == "pdf"))
    print("saved", args.out)


if __name__ == "__main__":
    main()
