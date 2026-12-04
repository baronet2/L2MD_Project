"""Poster figure: fig_poster_naive (top row) stacked on fig_poster_trajectories (bottom row).

    python -m flowtoy.fig_poster_stacked --ckpt runs/model.pt --out figures/poster_stacked
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flowtoy import fig_poster_naive, fig_poster_trajectories
from flowtoy.fig_poster_naive import INK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/model.pt")
    ap.add_argument("--out", default="figures/poster_stacked")
    args = ap.parse_args()

    plt.rcParams.update({"font.size": 26, "text.color": INK})
    fig, axes = plt.subplots(2, 4, figsize=(28, 15.5))
    fracs = fig_poster_naive.draw(axes[0], args.ckpt)
    fig_poster_trajectories.draw(axes[1], args.ckpt, heading=None)
    fig.subplots_adjust(wspace=0.2, hspace=0.25)

    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    left, right = axes[1, 0].get_position().x0, axes[1, -1].get_position().x1
    top = max(inv.transform(ax.title.get_window_extent().corners())[:, 1].max() for ax in axes[1])
    # one shared bold heading, centred over the bottom row, a little above its panel titles
    fig.text((left + right) / 2, top + 0.02, "Naive Composition with Exact Marginal Fields", fontsize=30, fontweight="bold",
                    ha="center", va="bottom")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight", transparent=(ext != "png"))
    print("saved", args.out, fracs)


if __name__ == "__main__":
    main()
