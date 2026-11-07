"""Figures for step 3 (product vs joint guidance). Each figure reads the saved evaluation tables only.

    python -m celebaflow.step3_plots            # writes figures/celeba/step3/fig*.png

The printed tables are the evidence; these figures are for reading them.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torchvision.utils as vutils

from celebaflow.independence_plots import AQUA, BLUE, INK, MUTED, ORANGE, _save

DESIGNS = {"natural": "(a) natural", "balanced": "(b) balanced", "separate": "(c) separate",
           "separate_sym": "(c-sym) separate"}
METHODS = {"product": ORANGE, "joint": BLUE}
DESIGN_COLORS = {"natural": MUTED, "balanced": BLUE, "separate": ORANGE, "separate_sym": AQUA}


def group_label(name):
    """'Gray_Hair=1|Receding_Hairline=1' -> 'Gray_Hair, Receding_Hairline'; =0 literals are prefixed 'not '."""
    parts = [lit.split("=") for lit in name.split("|")]
    names = [a if v == "1" else f"not {a}" for a, v in parts]
    return ",\n".join(", ".join(names[i:i + 2]) for i in range(0, len(names), 2))     # two per line


def attr_names(groups):
    """{attribute id: name} from groups.csv, whose subset ids are listed in the same order as the literals in name."""
    names = {}
    for g in groups.itertuples():
        for a, lit in zip(g.subset.split("-"), g.name.split("|")):
            names[int(a)] = lit.split("=")[0]
    return names


def load_cells(eval_dir):
    tables = [pd.read_csv(p) for d in DESIGNS if (p := Path(eval_dir) / d / "cells.csv").exists()]
    return pd.concat(tables, ignore_index=True)


def _design_by_group(cells, plot_cell, xlabel, ylabel, out):
    """Rows = designs, columns = groups; plot_cell(ax, rows of one method) draws one method's curve."""
    designs = [d for d in DESIGNS if d in set(cells.design)]
    groups = list(dict.fromkeys(cells.group))
    fig, axes = plt.subplots(len(designs), len(groups), figsize=(2.6 * len(groups), 2.0 * len(designs)),
                             squeeze=False, sharex="col", sharey="col")
    for i, d in enumerate(designs):
        for j, g in enumerate(groups):
            ax = axes[i, j]
            for method, color in METHODS.items():
                rows = cells[(cells.design == d) & (cells.group == g) & (cells.method == method)].sort_values("w")
                plot_cell(ax, rows, color, label=method)
            if i == 0:
                ax.set_title(f"{group_label(g)}\n({cells[cells.group == g].kind.iloc[0]})", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{DESIGNS[d]}\n{ylabel}")
            if i == len(designs) - 1:
                ax.set_xlabel(xlabel)
    axes[0, 0].legend(loc="best", fontsize=7)
    _save(fig, out)


def plot_hit_vs_kid(cells, out):
    def draw(ax, rows, color, label):
        ax.plot(rows.kid, rows.hit_rate, "-o", color=color, lw=1.5, ms=3, label=label)
        for r in rows.itertuples():
            ax.annotate(f"{r.w:g}", (r.kid, r.hit_rate), fontsize=6, color=MUTED, xytext=(2, 2),
                        textcoords="offset points")
    _design_by_group(cells, draw, "KID", "hit rate", out)


def plot_w_vs(cells, column, ylabel, out):
    def draw(ax, rows, color, label):
        ax.plot(rows.w, rows[column], "-o", color=color, lw=1.5, ms=3, label=label)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 4, 8, 20], ["1", "2", "4", "8", "20"])
    _design_by_group(cells, draw, "guidance weight w", ylabel, out)


def plot_design_summary(cells, out):
    """Joint minus product hit rate at each w: one panel per group, one line per design."""
    groups = list(dict.fromkeys(cells.group))
    wide = cells.pivot_table(index=["design", "group", "w"], columns="method", values="hit_rate").reset_index()
    wide["diff"] = wide.joint - wide["product"]
    fig, axes = plt.subplots(1, len(groups), figsize=(2.8 * len(groups), 2.4), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        for d, color in DESIGN_COLORS.items():
            rows = wide[(wide.design == d) & (wide.group == g)].sort_values("w")
            if len(rows):
                ax.plot(rows.w, rows["diff"], "-o", color=color, lw=1.5, ms=3, label=DESIGNS[d])
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 4, 8, 20], ["1", "2", "4", "8", "20"])
        ax.set_xlabel("guidance weight w")
        ax.set_title(group_label(g), fontsize=8)
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].set_ylabel("hit rate, joint − product")
    _save(fig, out)


def plot_velocity_gap(eval_dir, out):
    """‖v_product − v_joint‖ / ‖v_joint − v_u‖ along the w = 1 trajectories, per design and group."""
    tables = {d: pd.read_csv(p) for d in DESIGNS if (p := Path(eval_dir) / d / "velocity_gap.csv").exists()}
    groups = list(dict.fromkeys(pd.concat(tables.values()).group))
    fig, axes = plt.subplots(1, len(groups), figsize=(2.8 * len(groups), 2.4), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        for d, table in tables.items():
            rows = table[table.group == g]
            ax.plot(rows.t, rows.relative, color=DESIGN_COLORS[d], lw=1.5, label=DESIGNS[d])
        ax.set_xlabel("t (0 = noise, 1 = data)")
        ax.set_title(group_label(g), fontsize=8)
    axes[0, 0].set_ylabel("‖v_prod − v_joint‖ / ‖v_joint − v_u‖")
    axes[0, 0].legend(fontsize=7)
    _save(fig, out)


def plot_uncond_mismatch(path, names, out):
    """Design (c): ‖M(∅) − v_u‖ / ‖M(y) − M(∅)‖ per model along the w = 1 trajectories."""
    table = pd.read_csv(path)
    table["relative"] = table.mismatch / table.guidance
    groups = list(dict.fromkeys(table.group))
    fig, axes = plt.subplots(1, len(groups), figsize=(2.8 * len(groups), 2.4), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        for model, rows in table[table.group == g].groupby("model", sort=False):
            joint = model.startswith("J")
            name = "joint model" if joint else names[int(model[1:])]
            ax.plot(rows.t, rows.relative, color=BLUE if joint else ORANGE, lw=1.5 if joint else 1.0,
                    ls="-" if joint else "--", label=name)
        ax.set_yscale("log")
        ax.set_xlabel("t (0 = noise, 1 = data)")
        ax.set_title(group_label(g), fontsize=8)
        ax.legend(fontsize=6)
    axes[0, 0].set_ylabel("‖M(∅) − v_u‖ / ‖M(y) − M(∅)‖")
    _save(fig, out)


def plot_switch(cells, out):
    """Hit rate vs switch time tau: joint guidance for t < tau then product (joint early), or the reverse."""
    groups = list(dict.fromkeys(cells.group))
    fig, axes = plt.subplots(1, len(groups), figsize=(2.8 * len(groups), 2.5), squeeze=False)
    for ax, g in zip(axes[0], groups):
        rows = cells[cells.group == g]
        pure = rows[rows.schedule == "joint_early"].set_index("tau").hit_rate
        ax.axhline(pure[1.0], color=BLUE, lw=0.8, ls=":")
        ax.axhline(pure[0.0], color=ORANGE, lw=0.8, ls=":")
        for schedule, color, label in (("joint_early", BLUE, "joint for t < τ, then product"),
                                       ("joint_late", ORANGE, "product for t < τ, then joint")):
            r = rows[rows.schedule == schedule]
            r = r[(r.tau > 0) & (r.tau < 1)].sort_values("tau")
            ax.plot(r.tau, r.hit_rate, "-o", color=color, lw=1.5, ms=3, label=label)
        lo, hi = ax.get_ylim()
        pad = max(0.0, 0.12 - (hi - lo)) / 2            # same minimum y span in every panel, so noise looks small
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("switch time τ (0 = noise, 1 = data)")
        ax.set_title(f"{group_label(g)}\n(w = {rows.w.iloc[0]:g})", fontsize=8)
    axes[0, 0].set_ylabel("hit rate")
    axes[0, 0].legend(fontsize=6, loc="lower right")
    fig.text(0.99, 0.01, "dotted: pure joint (blue), pure product (orange)", fontsize=6, color=MUTED, ha="right")
    _save(fig, out)


def repro_curves(results):
    """{method: (kid, hit rate, w) per w} from a composition.py results.json."""
    curves = {}
    for name, r in results["results"].items():
        for method, prefix in (("product", "naive A+B"), ("joint", "direct y={A,B}")):
            if name.startswith(prefix):
                w = float(name.split("w=")[1].rstrip(")"))
                curves.setdefault(method, []).append((r["kid_vs_real_AB"], r["categories"]["A & B"], w))
    return {m: sorted(c, key=lambda p: p[2]) for m, c in curves.items()}


def plot_repro(runs, out):
    """runs: [(title, ours results.json, Ethan's results.json)]. Hit rate vs KID; ours solid, Ethan's dashed."""
    fig, axes = plt.subplots(1, len(runs), figsize=(2.8 * len(runs), 2.6), squeeze=False)
    for ax, (title, ours, ethan) in zip(axes[0], runs):
        for results, ls, alpha in ((ethan, "--", 0.5), (ours, "-", 1.0)):
            for method, pts in repro_curves(results).items():
                kid_, hit, w = zip(*pts)
                ax.plot(kid_, hit, ls, marker="o", ms=3, lw=1.5, color=METHODS[method], alpha=alpha)
                if ls == "-":
                    for k, h, ww in pts:
                        ax.annotate(f"{ww:g}", (k, h), fontsize=6, color=MUTED, xytext=(2, -7),
                                    textcoords="offset points")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("KID vs real A&B images")
    axes[0, 0].set_ylabel("fraction judged A & B")
    handles = [plt.Line2D([], [], color=c, lw=1.5, label=m) for m, c in METHODS.items()]
    handles += [plt.Line2D([], [], color=MUTED, ls=ls, label=l) for ls, l in (("-", "rerun"), ("--", "Ethan"))]
    axes[0, 0].legend(handles=handles, fontsize=6, loc="lower right")
    _save(fig, out)


def plot_grid(grids, name, names, out, n=8):
    """Rows: real, each single attribute, product, joint; columns: w. Same noise in every row."""
    ws = sorted({k.split("_w")[1] for k in grids if "_w" in k}, key=float)
    singles = sorted({k.split("_w")[0] for k in grids if k.startswith("single")}, key=lambda s: int(s[6:]))
    rows = [("real", None)] + [(s, names[int(s[6:])]) for s in singles] + [("product", "product"), ("joint", "joint")]
    fig, axes = plt.subplots(len(rows), len(ws), figsize=(2.2 * len(ws), 1.15 * len(rows) + 0.4), squeeze=False)
    for i, (key, label) in enumerate(rows):
        for j, w in enumerate(ws):
            ax = axes[i, j]
            imgs = grids["real"] if key == "real" else grids[f"{key}_w{w}"]
            ax.imshow(vutils.make_grid(imgs[:n], nrow=n // 2, padding=1, pad_value=255).permute(1, 2, 0).numpy())
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title("real (val+test)" if j == 0 else "", fontsize=8)
            if i == 1:
                ax.set_title(f"w = {w}", fontsize=8)
            if j == 0:
                ax.set_ylabel(label or "real", fontsize=7, rotation=0, ha="right", va="center")
        if key == "real":
            for ax in axes[0, 1:]:
                ax.set_visible(False)
    fig.suptitle(group_label(name), fontsize=8, color=INK)
    _save(fig, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", default="results/celeba/step3/eval")
    p.add_argument("--groups", default="figures/celeba/step3/groups_small.csv")
    p.add_argument("--out", default="figures/celeba/step3")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cells = load_cells(args.eval)
    names = attr_names(pd.read_csv(args.groups))
    plot_hit_vs_kid(cells, out / "fig1_hit_vs_kid.png")
    plot_w_vs(cells, "kid", "KID", out / "fig2_w_vs_kid.png")
    plot_w_vs(cells, "hit_rate", "hit rate", out / "fig3_w_vs_hit.png")
    plot_design_summary(cells, out / "fig6_design_summary.png")
    plot_velocity_gap(args.eval, out / "fig5_velocity_gap.png")
    plot_uncond_mismatch(Path(args.eval) / "separate" / "uncond_mismatch.csv", names,
                         out / "fig7_uncond_mismatch.png")
    switch = Path(args.eval).parent / "switch" / "cells.csv"
    if switch.exists():
        plot_switch(pd.read_csv(switch), out / "fig8_switch.png")
    repro = Path("figures/celeba/ethan_repro")
    runs = sorted(p.parent.name for p in repro.glob("*/results.json"))
    if runs:
        load = lambda p: json.load(open(p))
        plot_repro([(n.replace("_bal_pj", ", balanced, pj "), load(repro / n / "results.json"),
                     load(f"figures/celeba/{n}/results.json")) for n in runs], repro / "hit_vs_kid.png")
    for d in DESIGNS:
        for path in sorted((Path(args.eval) / d / "grids").glob("*.pt")):
            (out / "fig4_grids").mkdir(exist_ok=True)
            plot_grid(torch.load(path), path.stem, names, out / "fig4_grids" / f"{d}_{path.stem}.png")

    pd.set_option("display.width", 200)
    print(cells.pivot_table(index=["group", "design", "w"], columns="method", values=["hit_rate", "kid"])
          .round(3).to_string())


if __name__ == "__main__":
    main()
