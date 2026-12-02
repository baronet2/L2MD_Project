"""Naive composition with separate weights per label: v_u + w_A (v_A - v_u) + w_B (v_B - v_u).

The sweep is parameterized by total weight w_A + w_B and the share of it on label A (Blond for blond_male).
The old symmetric naive composition at weight w is total 2w, share 0.5. Every config starts from the same noise x0
(seed 0, as in celebaflow.experiments) and uses 100 Euler steps. Samples are judged by the attribute classifier and
by KID against real images carrying both labels (CelebA and classifier agree).

    # sample + evaluate every share for one total weight (one Slurm array task)
    python -m celebaflow.weight_sweep run --ckpt runs/celeba/blond_male_bal_pj0.3/ckpt.pt \
        --out figures/celeba/blond_male_bal_pj0.3/weight_sweep --total 2
    # merge the per-total JSONs and draw the bubble heatmap
    python -m celebaflow.weight_sweep plot --dir figures/celeba/blond_male_bal_pj0.3/weight_sweep
"""
import argparse
import json
from pathlib import Path

TOTALS = (0.5, 1.0, 2.0, 4.0, 8.0)
SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
GREEN = "#1baf7a"  # the "A & B" category color used across flowtoy / celebaflow figures
DARK_GREEN = "#0a5c3f"  # best end of the grey -> green colormap


def run(args):
    import torch
    import torchvision.utils as vutils

    from celebaflow.classifier import load_classifier, predict
    from celebaflow.data import LABEL_NAMES, CelebA64, to_uint8
    from celebaflow.experiments import categorize, kid, label_tests
    from celebaflow.fid import Inception, load_ema
    from celebaflow.sample import compose, generate, model_velocity

    out = Path(args.out)
    (out / "grids").mkdir(parents=True, exist_ok=True)
    model, ck = load_ema(args.ckpt)
    pair = ck["args"]["pair"]
    clf, attr_names = load_classifier(args.classifier)
    tests = label_tests(pair, attr_names)
    inc = Inception()

    ds = CelebA64(args.data, "all")
    real_ab = ds.images[ds.pair_labels(pair).all(1) & ds.pair_agrees(pair)]
    f_real = inc.features(real_ab)

    y = lambda a, b: torch.tensor([a, b], dtype=torch.float, device="cuda")
    vu, va, vb = (model_velocity(model, y(*c)) for c in [(0, 0), (1, 0), (0, 1)])
    x0 = torch.randn(args.n, 3, 64, 64, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))

    rows = []
    for share in SHARES:
        w_a, w_b = share * args.total, (1 - share) * args.total
        x = to_uint8(generate(model, x0, vfn=compose(vu, [va, vb], [w_a, w_b]), n_steps=args.n_steps))
        p = predict(clf, x)
        r = {"total": args.total, "share_A": share, "w_A": w_a, "w_B": w_b,
             "categories": categorize(p, tests),
             "frac_A": tests[0](p).float().mean().item(), "frac_B": tests[1](p).float().mean().item(),
             "kid_vs_real_AB": kid(inc.features(x), f_real)}
        rows.append(r)
        print(f"total {args.total:g} share_A {share:.2f}  " + " ".join(f"{k} {v:.3f}" for k, v in r["categories"].items())
              + f"  KID {r['kid_vs_real_AB'] * 1e3:.2f}e-3", flush=True)
        vutils.save_image(x[:64].float() / 255, out / "grids" / f"total{args.total:g}_shareA{share:g}.png", nrow=8)
    json.dump({"pair": pair, "names": LABEL_NAMES[pair], "ckpt": args.ckpt, "step": ck["step"], "n": args.n,
               "n_steps": args.n_steps, "rows": rows}, open(out / f"total{args.total:g}.json", "w"), indent=2)


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = Path(args.dir)
    parts = [json.load(open(f)) for f in sorted(d.glob("total*.json"))]
    names = parts[0]["names"]
    rows = [r for p in parts for r in p["rows"]]
    json.dump({"names": names, "rows": rows}, open(d / "results.json", "w"), indent=2)

    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

    totals = sorted({r["total"] for r in rows})
    xi = {t: i for i, t in enumerate(totals)}
    a, b = names[0][0], names[1][0]
    grey_green = LinearSegmentedColormap.from_list("grey_green", [GRID, GREEN, DARK_GREEN])  # worst -> best
    kids = [r["kid_vs_real_AB"] * 1e3 for r in rows]
    # (title, value, colormap, norm, colorbar label); green = best in both panels (high fraction, low KID)
    panels = [(rf"Classifier $p_\theta$({names[0]} $\wedge$ {names[1]})", lambda r: r["categories"]["A & B"],
               grey_green, Normalize(0, 1), None),
              (f"KID vs ({names[0]}, {names[1]}) Examples", lambda r: r["kid_vs_real_AB"] * 1e3,
               grey_green.reversed(), LogNorm(min(kids), max(kids)), r"$\times 10^{-3}$")]

    figsize = (17, 6.5)
    s = figsize[0] / 10 * 0.75
    plt.rcParams.update({"font.size": 20 * s, "axes.labelsize": 26 * s, "axes.titlesize": 24 * s,
                         "xtick.labelsize": 22 * s, "ytick.labelsize": 22 * s, "axes.labelcolor": INK})
    fig, axes = plt.subplots(1, len(panels), figsize=figsize)
    for ax, (title, get, cmap, norm, cb_label) in zip(axes, panels):
        sc = ax.scatter([xi[r["total"]] for r in rows], [r["share_A"] for r in rows],
                        c=[get(r) for r in rows], cmap=cmap, norm=norm, s=800, edgecolors=MUTED, linewidths=0.8,
                        zorder=3)
        cb = fig.colorbar(sc, ax=ax, pad=0.03)
        if cb_label:
            ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200) if norm.vmin <= t <= norm.vmax]
            cb.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
            cb.ax.minorticks_off()
            cb.set_label(cb_label, fontsize=20 * s)
        cb.outline.set_visible(False)
        ax.set_title(title, pad=12)
        ax.set_xticks(range(len(totals)), [f"{t:g}" for t in totals])
        ax.set_yticks(SHARES, [f"{v:g}" for v in SHARES])
        ax.set_xlim(-0.6, len(totals) - 0.4)
        ax.set_ylim(-0.15, 1.15)
        ax.set_xlabel(f"$w_{a} + w_{b}$")
        ax.set_ylabel(f"$w_{a} / (w_{a} + w_{b})$")
        ax.grid(color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(MUTED)
        ax.tick_params(colors=INK)
    fig.tight_layout(w_pad=3)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"fig_weight_sweep.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {d / 'fig_weight_sweep.png'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--ckpt", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--total", type=float, required=True)
    r.add_argument("--classifier", default="runs/celeba/classifier.pt")
    r.add_argument("--data", default="data/celeba/celeba64.npz")
    r.add_argument("--n", type=int, default=4000)
    r.add_argument("--n_steps", type=int, default=100)
    p = sub.add_parser("plot")
    p.add_argument("--dir", required=True)
    args = ap.parse_args()
    run(args) if args.cmd == "run" else plot(args)


if __name__ == "__main__":
    main()
