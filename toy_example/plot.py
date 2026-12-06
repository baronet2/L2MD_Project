import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from scipy.ndimage import gaussian_filter

from analytic import oracle_velocity
from data import Mixture, labels_to_y
from model import load_model
from sample import assign, compose, euler, model_velocity

INK, MUTED, OFF = "#0b0b0b", "#52514e", "#a3a29c"
CAT = ["#2a78d6", "#eda100", "#1baf7a"]  # A only, B only, A and B
LIM = 2.1
LABEL_OFFSETS = [(0.0, 0.72), (0.0, -0.72), (0.0, 0.72)]
DENSITY_CMAP = LinearSegmentedColormap.from_list("grey_density", ["#ffffff", OFF, MUTED])


def style(ax, mix):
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


def density(ax, x, bins=240, smooth=1.5):
    h, _, _ = np.histogram2d(x[:, 0].numpy(), x[:, 1].numpy(), bins=bins, range=[[-LIM, LIM], [-LIM, LIM]])
    h = gaussian_filter(h, smooth)
    h = np.ma.masked_less(h, 1e-3 * h.max())
    ax.imshow(h.T, origin="lower", extent=(-LIM, LIM, -LIM, LIM), cmap=DENSITY_CMAP,
              norm=PowerNorm(0.4, vmin=0, vmax=h.max()), interpolation="bilinear", zorder=1)


def two_line_title(ax, top, bottom=None):
    ax.set_title(top, fontsize=30, fontweight="bold", pad=53)
    if bottom is not None:
        ax.annotate(bottom, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 14), textcoords="offset points",
                    ha="center", va="bottom", fontsize=30)


def draw_samples(axes, mix, model, n=4000, n_steps=200):
    """Data, then t=1 samples of naive composition (exact / network) and joint guidance."""
    ov = lambda c: oracle_velocity(mix, c)
    nv = lambda c: model_velocity(model, labels_to_y(c))

    torch.manual_seed(0)
    x0 = torch.randn(n, 2)
    xd, _ = mix.sample(n, generator=torch.Generator().manual_seed(1))
    wa, wb = (round(w, 2) for w in mix.weights.tolist()[:2])
    panels = [(xd, [wa, wb, round(1 - wa - wb, 2)])]
    fields = [
        compose(ov([]), [ov(["A"]), ov(["B"])], [1.0, 1.0]),
        compose(nv([]), [nv(["A"]), nv(["B"])], [1.0, 1.0]),
        nv(["A", "B"]),
    ]
    for v in fields:
        x = euler(v, x0, n_steps)
        end = assign(x, mix)
        panels.append((x, [(end == k).float().mean().item() for k in range(3)]))

    for ax, (x, frac) in zip(axes, panels):
        density(ax, x)
        style(ax, mix)
        for m, c, f, (dx, dy) in zip(mix.means.tolist(), CAT, frac, LABEL_OFFSETS):
            ax.text(m[0] + dx, m[1] + dy, "0.99" if 0.99 < f < 1 else f"{f:.2f}", color=c,
                    fontsize=34, fontweight="bold", ha="center", va="center", zorder=4)

    two_line_title(axes[0], f"Data (n={n})")
    words = [TextArea(w, textprops=dict(color=c, fontsize=30, fontweight="bold"))
             for w, c in zip(["A", "B", "A and B"], CAT)]
    axes[0].add_artist(AnchoredOffsetbox(loc="lower center", child=HPacker(children=words, sep=28, pad=0),
                                         bbox_to_anchor=(0.5, 1.0), bbox_transform=axes[0].transAxes,
                                         frameon=False, pad=0, borderpad=0.25))
    two_line_title(axes[1], "Naive Composition", "Exact Marginal Fields")
    two_line_title(axes[2], "Naive Composition", "Neural Network")
    two_line_title(axes[3], "Joint Guidance", "Neural Network")


def draw_flows(axes, mix, n_show=60, n_steps=200, ts=(0.1, 0.5, 0.9)):
    """Trajectories of naive composition with the exact fields, then its velocity field at a few t."""
    ov = lambda c: oracle_velocity(mix, c)
    v_naive = compose(ov([]), [ov(["A"]), ov(["B"])], [1.0, 1.0])

    torch.manual_seed(0)
    x0 = torch.randn(4000, 2)[:n_show]
    _, tr = euler(v_naive, x0, n_steps, return_traj=True)
    end = assign(tr[-1], mix).tolist()
    for k in range(n_show):
        axes[0].plot(tr[:, k, 0], tr[:, k, 1], lw=2, alpha=0.85, color=CAT[end[k]] if end[k] >= 0 else OFF, zorder=2)
    axes[0].scatter(tr[0, :, 0], tr[0, :, 1], s=30, color=INK, lw=0, zorder=4)
    axes[0].set_title(f"Flows (n={n_show})", fontsize=30, pad=14)

    g = np.linspace(-LIM + 0.15, LIM - 0.15, 10)
    gx, gy = np.meshgrid(g, g)
    grid = torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1), dtype=torch.float32)
    for ax, t in zip(axes[1:], ts):
        v = v_naive(grid, t).numpy()
        q = ax.quiver(gx, gy, v[:, 0], v[:, 1], color=MUTED, angles="xy", width=0.006,
                      headlength=3.5, headaxislength=3, zorder=2)
        q._init()
        q.scale *= 1.25
        ax.set_title(f"Velocity Field at t={t:g}", fontsize=30, pad=14)
    for ax in axes:
        style(ax, mix)


def main():
    project = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(project / "model.pt"))
    ap.add_argument("--out", default=str(project / "figures" / "poster_stacked"))
    args = ap.parse_args()

    model, train_args = load_model(args.ckpt)
    mix = Mixture(train_args["p_ab"], train_args["sigma"])

    plt.rcParams.update({"font.size": 26, "text.color": INK})
    fig, axes = plt.subplots(2, 4, figsize=(28, 15.5))
    draw_samples(axes[0], mix, model)
    draw_flows(axes[1], mix)
    fig.subplots_adjust(wspace=0.2, hspace=0.25)

    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    left, right = axes[1, 0].get_position().x0, axes[1, -1].get_position().x1
    top = max(inv.transform(ax.title.get_window_extent().corners())[:, 1].max() for ax in axes[1])
    fig.text((left + right) / 2, top + 0.02, "Naive Composition with Exact Marginal Fields",
             fontsize=30, fontweight="bold", ha="center", va="bottom")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight", transparent=(ext == "pdf"))
    print("saved", args.out)


if __name__ == "__main__":
    main()
