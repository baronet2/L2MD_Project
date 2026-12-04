"""Poster figure: data vs t=1 samples of naive composition (exact fields / network) vs multi-label guidance.

Simplified version of fig5_overview (data panel + the t=1 column). Each sample panel integrates the velocity
from the same noise x0 (Euler, 200 steps, w=1); points are grey; blob assignment
(within 4 sigma) is only used for the fractions. Each dashed circle is labelled with the fraction of points inside it
(mixture weight for the data panel, rounded to sum to 1).

    Naive composition (exact):   v*_0 + (v*_A - v*_0) + (v*_B - v*_0), closed-form marginal fields
    Naive composition (network): same with the trained network
    Joint guidance:              v_{A,B} from the network

    python -m flowtoy.fig_poster_naive --ckpt runs/model.pt --out figures/poster_naive
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

from flowtoy.analytic import oracle_velocity
from flowtoy.data import make_mixture
from flowtoy.experiments import load_model
from flowtoy.sample import assign, compose, euler, model_velocity

INK, MUTED = "#0b0b0b", "#52514e"
CAT = ["#2a78d6", "#eda100", "#1baf7a"]  # A only, B only (gold), A & B
OFF = "#a3a29c"
LIM = 2.1
# label position offsets from each blob centre: A above, B below, A&B above
LABEL_OFFSETS = [(0.0, 0.72), (0.0, -0.72), (0.0, 0.72)]

DENSITY_CMAP = LinearSegmentedColormap.from_list("grey_density", ["#ffffff", OFF, MUTED])


def density(ax, x, bins=240, smooth=1.5):
    """Smoothed 2-D histogram of the points, white (empty) to dark grey (dense); power-0.4 colour scale per panel."""
    from scipy.ndimage import gaussian_filter
    h, _, _ = np.histogram2d(x[:, 0].numpy(), x[:, 1].numpy(), bins=bins, range=[[-LIM, LIM], [-LIM, LIM]])
    h = gaussian_filter(h, smooth)
    h = np.ma.masked_less(h, 1e-3 * h.max())  # leave empty space transparent
    ax.imshow(h.T, origin="lower", extent=(-LIM, LIM, -LIM, LIM), cmap=DENSITY_CMAP,
              norm=PowerNorm(0.4, vmin=0, vmax=h.max()), interpolation="bilinear", zorder=1)


def two_line_title(ax, top, bottom, **bottom_kw):
    """Bold first line, regular-weight second line (pass bottom=None to leave room for a custom second line)."""
    ax.set_title(top, fontsize=30, fontweight="bold", pad=14 + 39)
    if bottom is not None:
        ax.annotate(bottom, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 14), textcoords="offset points",
                    ha="center", va="bottom", fontsize=30, **bottom_kw)


def draw(axes, ckpt="runs/model.pt", n=4000, n_steps=200, style="density", jitter=0.02):
    """Draw the four panels onto `axes`; returns {panel title: fractions in A, B, A&B}."""
    a = torch.load(ckpt, map_location="cpu")["args"]
    mix = make_mixture(a["p_ab"], a["sigma"], a["distractors"])
    model = load_model(ckpt, len(mix.classes))
    ov = lambda c: oracle_velocity(mix, c)
    nv = lambda c: model_velocity(model, mix.labels_to_y(c))

    torch.manual_seed(0)
    x0 = torch.randn(n, 2)
    xd, idx = mix.sample(n, generator=torch.Generator().manual_seed(1))
    # data weights rounded to 2 decimals so they sum to 1 (A&B takes the remainder: 0.44 + 0.44 + 0.12)
    wa, wb = (round(w, 2) for w in mix.weights.tolist()[:2])
    panels = {"Data": (xd, idx, [wa, wb, round(1 - wa - wb, 2)])}
    fields = {
        "Naive Composition\nExact Marginal Fields": compose(ov([]), [ov(["A"]), ov(["B"])], [1.0, 1.0]),
        "Naive Composition\nNeural Network": compose(nv([]), [nv(["A"]), nv(["B"])], [1.0, 1.0]),
        "Joint Guidance\nNeural Network": nv(["A", "B"]),
    }
    for name, v in fields.items():
        x = euler(v, x0, n_steps)
        end = assign(x, mix)
        panels[name] = (x, end, [(end == k).float().mean().item() for k in range(len(CAT))])

    for ax, (name, (x, lab, frac)) in zip(axes, panels.items()):
        if style == "density":
            density(ax, x)
        else:
            # small display-only Gaussian jitter (std `jitter`, same seed every panel) so collapsed points stay
            # visible; the fractions are computed on the un-jittered samples
            xj = x + jitter * torch.randn(x.shape, generator=torch.Generator().manual_seed(2))
            ax.scatter(xj[:, 0], xj[:, 1], s=20, c=OFF, alpha=0.4, lw=0, zorder=2)
        for m, c, f, (dx, dy) in zip(mix.means.tolist(), CAT, frac, LABEL_OFFSETS):
            ax.add_patch(plt.Circle(m, 4.5 * mix.sigma, fill=False, lw=2.5, ls="--", color=c, zorder=3))
            ax.text(m[0] + dx, m[1] + dy, "0.99" if 0.99 < f < 1 else f"{f:.2f}", color=c,  # never show 1.00 unless exact
                    fontsize=34, fontweight="bold",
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
            two_line_title(ax, f"Data (n={len(x)})", None)
            words = [TextArea(w, textprops=dict(color=c, fontsize=30, fontweight="bold"))
                     for w, c in zip(["A", "B", "A and B"], CAT)]
            ax.add_artist(AnchoredOffsetbox(loc="lower center", child=HPacker(children=words, sep=28, pad=0),
                                            bbox_to_anchor=(0.5, 1.0), bbox_transform=ax.transAxes,
                                            frameon=False, pad=0, borderpad=0.25))
        else:
            two_line_title(ax, *name.split("\n"))

    return {k: [round(f, 3) for f in v[2]] for k, v in panels.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/model.pt")
    ap.add_argument("--out", default="figures/poster_naive")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--n_steps", type=int, default=200)
    ap.add_argument("--style", choices=["density", "scatter"], default="density")
    ap.add_argument("--jitter", type=float, default=0.02)
    args = ap.parse_args()

    plt.rcParams.update({"font.size": 26, "text.color": INK})
    fig, axes = plt.subplots(1, 4, figsize=(28, 8))
    fracs = draw(axes, args.ckpt, args.n, args.n_steps, args.style, args.jitter)
    fig.subplots_adjust(wspace=0.08)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight", transparent=(ext != "png"))
    print("saved", args.out, fracs)


if __name__ == "__main__":
    main()
