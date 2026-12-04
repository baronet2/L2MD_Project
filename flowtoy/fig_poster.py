"""Poster figure: typical (single-label) guidance vs naive composition vs multi-label guidance.

Each panel integrates the trained network's guided velocity from the same noise x0 (Euler, 200 steps, w=1)
and shows the trajectories (grey) and final samples, coloured by the blob they land on (grey = off-support).
Dashed circles mark the three data blobs: {A} at (1,1), {B} at (1,-1), {A,B} at (-1,0).

    Typical guidance:      v_0 + w (v_A - v_0)
    Naive composition:     v_0 + w (v_A - v_0) + w (v_B - v_0)
    Joint guidance:        v_0 + w (v_{A,B} - v_0)

    python -m flowtoy.fig_poster --ckpt runs/model.pt --out figures/poster_guidance
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from flowtoy.data import make_mixture
from flowtoy.experiments import load_model
from flowtoy.sample import assign, compose, euler, model_velocity

INK, MUTED = "#0b0b0b", "#52514e"
CAT = ["#2a78d6", "#eda100", "#1baf7a"]  # A only, B only (gold), A & B
OFF = "#a3a29c"
LIM = 2.1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/model.pt")
    ap.add_argument("--out", default="figures/poster_guidance")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n_traj", type=int, default=120)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--n_steps", type=int, default=200)
    args = ap.parse_args()

    a = torch.load(args.ckpt, map_location="cpu")["args"]
    mix = make_mixture(a["p_ab"], a["sigma"], a["distractors"])
    model = load_model(args.ckpt, len(mix.classes))
    v = lambda c: model_velocity(model, mix.labels_to_y(c))
    vu, w = v([]), args.w
    panels = {
        "Typical Guidance": (compose(vu, [v(["A"])], [w]),
                             r"$v_\varnothing + w\,(v_A - v_\varnothing)$"),
        "Naive Composition": (compose(vu, [v(["A"]), v(["B"])], [w, w]),
                              r"$v_\varnothing + w\,(v_A - v_\varnothing) + w\,(v_B - v_\varnothing)$"),
        "Joint Guidance": (compose(vu, [v(["A", "B"])], [w]),
                                 r"$v_\varnothing + w\,(v_{A,B} - v_\varnothing)$"),
    }

    torch.manual_seed(0)
    x0 = torch.randn(args.n, 2)

    plt.rcParams.update({"font.size": 26, "text.color": INK, "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(1, 3, figsize=(21, 8.4))
    for ax, (name, (vfn, eq)) in zip(axes, panels.items()):
        _, tr = euler(vfn, x0, args.n_steps, return_traj=True)
        end = assign(tr[-1], mix)
        cols = [CAT[k] if k >= 0 else OFF for k in end.tolist()]
        for i in range(args.n_traj):
            ax.plot(tr[:, i, 0], tr[:, i, 1], color=cols[i], lw=0.9, alpha=0.35, zorder=1)
        ax.scatter(tr[-1, :, 0], tr[-1, :, 1], s=10, c=cols, alpha=0.7, lw=0, zorder=2)
        for m, c in zip(mix.means, CAT):
            ax.add_patch(plt.Circle(m.tolist(), 4.5 * mix.sigma, fill=False, lw=2.5, ls="--", color=c, zorder=3))
        ax.set_xlim(-LIM, LIM)
        ax.set_ylim(-LIM, LIM)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(MUTED)
            sp.set_linewidth(1.2)
        ax.set_title(name, fontsize=32, fontweight="bold", pad=14)
        ax.set_xlabel(eq, fontsize=25, labelpad=14)

    names = ["A Only", "B Only", "A & B", "Off-Support"]
    handles = [plt.Line2D([], [], marker="o", ls="", ms=16, color=c, label=n) for c, n in zip(CAT + [OFF], names)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=28,
               bbox_to_anchor=(0.5, -0.01), columnspacing=2.0, handletextpad=0.3)
    fig.subplots_adjust(wspace=0.18)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight", transparent=(ext != "png"))
    print("saved", args.out)


if __name__ == "__main__":
    main()
