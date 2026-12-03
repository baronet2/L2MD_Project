"""Poster figure: data vs t=1 samples of naive composition (exact fields / network) vs multi-label guidance.

Simplified version of fig5_overview (data panel + the t=1 column). Each sample panel integrates the velocity
from the same noise x0 (Euler, 200 steps, w=1); points are coloured by the blob they land on (grey = off-support,
i.e. further than 4 sigma from every blob). Each dashed circle is labelled with the fraction of points inside it
(mixture weight for the data panel, rounded to sum to 1).

    Naive composition (exact):   v*_0 + (v*_A - v*_0) + (v*_B - v*_0), closed-form marginal fields
    Naive composition (network): same with the trained network
    Multi-label guidance:        v_{A,B} from the network

    python -m flowtoy.fig_poster_naive --ckpt runs/model.pt --out figures/poster_naive
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

from flowtoy.analytic import oracle_velocity
from flowtoy.data import make_mixture
from flowtoy.experiments import load_model
from flowtoy.sample import assign, compose, euler, model_velocity

INK, MUTED = "#0b0b0b", "#52514e"
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]  # A only, B only, A & B
OFF = "#a3a29c"
LIM = 2.1
# label position offsets from each blob centre: A above, B below, A&B above
LABEL_OFFSETS = [(0.0, 0.72), (0.0, -0.72), (0.0, 0.72)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/model.pt")
    ap.add_argument("--out", default="figures/poster_naive")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--n_steps", type=int, default=200)
    args = ap.parse_args()

    a = torch.load(args.ckpt, map_location="cpu")["args"]
    mix = make_mixture(a["p_ab"], a["sigma"], a["distractors"])
    model = load_model(args.ckpt, len(mix.classes))
    ov = lambda c: oracle_velocity(mix, c)
    nv = lambda c: model_velocity(model, mix.labels_to_y(c))

    torch.manual_seed(0)
    x0 = torch.randn(args.n, 2)
    xd, idx = mix.sample(args.n, generator=torch.Generator().manual_seed(1))
    # data weights rounded to 2 decimals so they sum to 1 (A&B takes the remainder: 0.44 + 0.44 + 0.12)
    wa, wb = (round(w, 2) for w in mix.weights.tolist()[:2])
    panels = {"Data": (xd, idx, [wa, wb, round(1 - wa - wb, 2)])}
    fields = {
        "Naive Composition\n(exact marginal fields)": compose(ov([]), [ov(["A"]), ov(["B"])], [1.0, 1.0]),
        "Naive Composition\n(neural network)": compose(nv([]), [nv(["A"]), nv(["B"])], [1.0, 1.0]),
        "Multi-label Guidance\n(neural network)": nv(["A", "B"]),
    }
    for name, v in fields.items():
        x = euler(v, x0, args.n_steps)
        end = assign(x, mix)
        panels[name] = (x, end, [(end == k).float().mean().item() for k in range(len(CAT))])

    plt.rcParams.update({"font.size": 26, "text.color": INK})
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 8))
    for ax, (name, (x, lab, frac)) in zip(axes, panels.items()):
        cols = [CAT[k] if k >= 0 else OFF for k in lab.tolist()]
        ax.scatter(x[:, 0], x[:, 1], s=6, c=cols, alpha=0.5, lw=0, zorder=2)
        for m, c, f, (dx, dy) in zip(mix.means.tolist(), CAT, frac, LABEL_OFFSETS):
            ax.add_patch(plt.Circle(m, 4.5 * mix.sigma, fill=False, lw=2.5, ls="--", color=c, zorder=3))
            ax.text(m[0] + dx, m[1] + dy, f"{f:.2f}", color=c, fontsize=34, fontweight="bold",
                    ha="center", va="center", zorder=4)
        ax.set_xlim(-LIM, LIM)
        ax.set_ylim(-LIM, LIM)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(MUTED)
            sp.set_linewidth(1.2)
        if name == "Data":
            # same two-line height as the other titles; second line is a coloured legend of the blobs
            ax.set_title("Data\n ", fontsize=30, fontweight="bold", pad=14, linespacing=1.3)
            words = [TextArea(w, textprops=dict(color=c, fontsize=30, fontweight="bold"))
                     for w, c in zip(["A", "B", "A and B"], CAT)]
            ax.add_artist(AnchoredOffsetbox(loc="lower center", child=HPacker(children=words, sep=28, pad=0),
                                            bbox_to_anchor=(0.5, 1.0), bbox_transform=ax.transAxes,
                                            frameon=False, pad=0, borderpad=0.25))
        else:
            ax.set_title(name, fontsize=30, fontweight="bold", pad=14, linespacing=1.3)

    fig.subplots_adjust(wspace=0.08)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight", transparent=(ext != "png"))
    print("saved", args.out, {k: [round(f, 3) for f in v[2]] for k, v in panels.items()})


if __name__ == "__main__":
    main()
