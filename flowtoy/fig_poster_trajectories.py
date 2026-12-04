"""Poster figure: naive composition with the exact (oracle) marginal fields, trajectories + velocity field over time.

Poster-styled version of fig3_trajectories (oracle panels only), matching fig_poster_naive. First panel: Euler
trajectories (200 steps, w=1) of the naive composition from n_show noise points x0 (black dots), coloured by the blob
they land on (grey = off-support). Remaining panels: the composed velocity v*_0 + (v*_A - v*_0) + (v*_B - v*_0) on a
grid at t = 0.1, 0.5, 0.9.

    python -m flowtoy.fig_poster_trajectories --ckpt runs/model.pt --out figures/poster_trajectories
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from flowtoy.analytic import oracle_velocity
from flowtoy.data import make_mixture
from flowtoy.sample import assign, compose, euler

INK, MUTED = "#0b0b0b", "#52514e"
CAT = ["#2a78d6", "#eda100", "#1baf7a"]  # A only, B only (gold), A & B
OFF = "#a3a29c"
LIM = 2.1


def two_line_title(ax, top, bottom, **bottom_kw):
    """Bold first line, regular-weight second line (pass bottom=None to leave room for a custom second line)."""
    ax.set_title(top, fontsize=30, fontweight="bold", pad=14 + 39)
    if bottom is not None:
        ax.annotate(bottom, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 14), textcoords="offset points",
                    ha="center", va="bottom", fontsize=30, **bottom_kw)


def draw(axes, ckpt="runs/model.pt", n_show=60, n_steps=200, ts=(0.1, 0.5, 0.9), heading="Naive Composition"):
    """Draw the trajectory panel + one velocity-field panel per t onto `axes` (1 + len(ts) of them).

    Each panel title is `heading` (bold) over the panel name; heading=None gives just the panel name (for a
    caller that adds one shared heading over the row)."""
    def title(ax, name):
        if heading is None:
            ax.set_title(name, fontsize=30, pad=14)
        else:
            two_line_title(ax, heading, name)

    a = torch.load(ckpt, map_location="cpu")["args"]
    mix = make_mixture(a["p_ab"], a["sigma"], a["distractors"])
    ov = lambda c: oracle_velocity(mix, c)
    v_naive = compose(ov([]), [ov(["A"]), ov(["B"])], [1.0, 1.0])

    torch.manual_seed(0)  # same x0 as flowtoy.experiments (first n_show of its 4000 points)
    x0 = torch.randn(4000, 2)[:n_show]
    _, tr = euler(v_naive, x0, n_steps, return_traj=True)
    end = assign(tr[-1], mix).tolist()

    g = np.linspace(-LIM + 0.15, LIM - 0.15, 10)
    gx, gy = np.meshgrid(g, g)
    grid = torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1), dtype=torch.float32)

    for k in range(n_show):
        axes[0].plot(tr[:, k, 0], tr[:, k, 1], lw=2, alpha=0.85, color=CAT[end[k]] if end[k] >= 0 else OFF, zorder=2)
    axes[0].scatter(tr[0, :, 0], tr[0, :, 1], s=30, color=INK, lw=0, zorder=4)
    title(axes[0], f"Flows (n={n_show})")
    for ax, t in zip(axes[1:], ts):
        v = v_naive(grid, t).numpy()
        q = ax.quiver(gx, gy, v[:, 0], v[:, 1], color=MUTED, angles="xy", width=0.006,
                  headlength=3.5, headaxislength=3, zorder=2)
        q._init()  # resolve matplotlib's per-panel autoscale, then shorten arrows by 20%
        q.scale *= 1.25
        title(ax, f"Velocity Field at t={t:g}")
    for ax in axes:
        for m, c in zip(mix.means.tolist(), CAT):
            ax.add_patch(plt.Circle(m, 4.5 * mix.sigma, fill=False, lw=2.5, ls="--", color=c, zorder=3))
        ax.set_xlim(-LIM, LIM)
        ax.set_ylim(-LIM, LIM)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(MUTED)
            sp.set_linewidth(1.2)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/model.pt")
    ap.add_argument("--out", default="figures/poster_trajectories")
    ap.add_argument("--n_show", type=int, default=60)
    ap.add_argument("--n_steps", type=int, default=200)
    ap.add_argument("--ts", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    args = ap.parse_args()

    plt.rcParams.update({"font.size": 26, "text.color": INK})
    n = 1 + len(args.ts)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 8))
    draw(axes, args.ckpt, args.n_show, args.n_steps, args.ts)
    fig.subplots_adjust(wspace=0.2)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight", transparent=(ext != "png"))
    print("saved", args.out)


if __name__ == "__main__":
    main()
