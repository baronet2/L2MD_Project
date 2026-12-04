"""Poster figure: CelebA samples for typical guidance, naive composition and multi-label guidance, stacked.

Reads the 8x8 sample grids written by celebaflow.experiments (every method starts from the same noise x0) and
shows one sample per method, all from the same x0 (--idx, default 5: a typical outcome for each method). Default run is blond_male_bal_pj0.3
(A = Blond, B = Male), where the classifier puts 10% / 70% / 86% of samples on Blond & Male for the three rows.

    Typical guidance:      CFG on Blond,                    w = 1
    Naive composition:     v_0 + w (v_A - v_0) + w (v_B - v_0),  w = 2
    Multi-label guidance:  v_0 + w (v_{A,B} - v_0),               w = 2

    python -m celebaflow.fig_poster --run figures/celeba/blond_male_bal_pj0.3 --out figures/celeba/poster_samples
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker
from PIL import Image

INK, MUTED = "#0b0b0b", "#52514e"
BLUE, GOLD, GREEN = "#2a78d6", "#eda100", "#1baf7a"  # Male, Blond, Blond & Male (house palette)
TILE, PAD = 64, 2  # torchvision save_image defaults used by experiments.py


def tiles(path, n):
    g = np.asarray(Image.open(path).convert("RGB"))
    out = []
    for k in range(n):
        r, c = divmod(k, 8)
        y, x = PAD + r * (TILE + PAD), PAD + c * (TILE + PAD)
        out.append(g[y:y + TILE, x:x + TILE])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="figures/celeba/blond_male_bal_pj0.3")
    ap.add_argument("--out", default="figures/celeba/poster_samples")
    ap.add_argument("--idx", type=int, default=5, help="which sample (same noise x0) to show")
    args = ap.parse_args()

    run = Path(args.run)
    # Equations as (text, color) pieces so the guided velocity can be colored; packed on one baseline.
    guided = lambda lab, c: (r"$\mathbfit{v}_{\mathbf{%s}}$" % lab, c)
    head, tail = (r"$v_\varnothing + w\,($", INK), (r"$\,-\,v_\varnothing)$", INK)
    rows = [
        ("Typical Guidance", [head, guided("Blond", GOLD), tail], "grid_CFG_A_w1.png"),
        ("Naive Composition", [head, guided("Blond", GOLD), (r"$\,-\,v_\varnothing) + w\,($", INK),
                               guided("Male", BLUE), tail], "grid_naive_A+B_w2.png"),
        ("Joint Guidance", [head, guided(r"Blond,\,Male", GREEN), tail], "grid_direct_yAB_w2.png"),
    ]

    plt.rcParams.update({"text.color": INK, "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(len(rows), 2, figsize=(10.5, 3.2 * len(rows)),
                             gridspec_kw={"width_ratios": [2.4, 1], "wspace": 0.04, "hspace": 0.1})
    for (tax, ax), (name, eq, fn) in zip(axes, rows):
        ax.imshow(tiles(run / fn, args.idx + 1)[args.idx], interpolation="lanczos")
        ax.axis("off")
        tax.axis("off")
        title = TextArea(name, textprops=dict(fontsize=26, fontweight="bold", color=INK))
        line = HPacker(children=[TextArea(t, textprops=dict(fontsize=24, color=c)) for t, c in eq],
                       align="baseline", pad=0, sep=0)
        block = VPacker(children=[title, line], align="center", pad=0, sep=14)
        tax.add_artist(AnchoredOffsetbox(loc="center", child=block, frameon=False,
                                         bbox_to_anchor=(0.5, 0.5), bbox_transform=tax.transAxes))
    out = Path(args.out)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", transparent=(ext != "png"))
    print("saved", out)


if __name__ == "__main__":
    main()
