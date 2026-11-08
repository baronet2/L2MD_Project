"""Figures and tables for the follow-up runs: step 3 on all 12 groups, the guidance-field measurement, and
Ethan's composition rerun over three training seeds. Reads saved tables only; the printed tables are the evidence.

    python -m celebaflow.step3_full_plots     # writes figures/celeba/step3_full/*.png, ethan_cfg/seeds*.png
"""
import argparse
import itertools
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from celebaflow.independence_plots import BLUE, MUTED, ORANGE, _save
from celebaflow.step3_plots import DESIGNS, METHODS, group_label, load_cells

KIND_COLORS = {"dependent": BLUE, "independent": ORANGE}


def hit_gap(cells):
    """One row per (design, group, w): joint − product hit rate and KID, with the hit-rate difference's SE
    treating the two methods' samples as independent (they share noise, so this overstates it)."""
    wide = cells.pivot_table(index=["design", "group", "kind", "k", "w"], columns="method",
                             values=["hit_rate", "kid", "n_samples"]).reset_index()
    hp, hj = wide["hit_rate"]["product"], wide["hit_rate"]["joint"]
    n = wide["n_samples"]["joint"]
    out = wide[["design", "group", "kind", "k", "w"]].droplevel(1, axis=1)
    out["hit_product"], out["hit_joint"], out["hit_diff"] = hp, hj, hj - hp
    out["se_diff"] = ((hp * (1 - hp) + hj * (1 - hj)) / n) ** 0.5
    out["kid_diff"] = wide["kid"]["joint"] - wide["kid"]["product"]
    return out


def matched_kid_gap(cells, min_w=2.0, n_grid=50):
    """The pre-specified per-group summary: joint − product hit rate at matched KID, averaged over the KID range
    both methods cover with w ≥ min_w. Hit rate is interpolated linearly in KID. NaN when the two ranges do not
    overlap. Caveat: the grid is uniform in KID, so the long w = 12 → 20 segment, where hit rate collapses, can
    dominate it, and where KID is not monotone in w, sorting by KID mixes the w order; see equal_w_gap."""
    rows = []
    for (d, g), r in cells[cells.w >= min_w].groupby(["design", "group"], sort=False):
        curve = {m: r[r.method == m].sort_values("kid") for m in ("product", "joint")}
        lo = max(c.kid.min() for c in curve.values())
        hi = min(c.kid.max() for c in curve.values())
        gap = float("nan")
        if lo < hi:
            grid = np.linspace(lo, hi, n_grid)
            at = lambda c: np.interp(grid, c.kid, c.hit_rate)
            gap = float(np.mean(at(curve["joint"]) - at(curve["product"])))
        rows.append({"design": d, "group": g, "kind": r.kind.iloc[0], "k": r.k.iloc[0], "matched_gap": gap,
                     "kid_lo": lo, "kid_hi": hi})
    return pd.DataFrame(rows)


def kind_contrast(summary):
    """Per design: mean matched gap of dependent minus independent groups, with an exact two-sided permutation
    p-value over all relabellings of which groups are dependent."""
    rows = []
    for d, r in summary.dropna(subset=["matched_gap"]).groupby("design"):
        gaps, dep = r.matched_gap.to_numpy(), (r.kind == "dependent").to_numpy()
        stat = lambda mask: gaps[mask].mean() - gaps[~mask].mean()
        observed = stat(dep)
        perms = []
        for idx in itertools.combinations(range(len(gaps)), int(dep.sum())):
            mask = np.zeros(len(gaps), bool)
            mask[list(idx)] = True
            perms.append(stat(mask))
        p = float(np.mean(np.abs(perms) >= abs(observed) - 1e-12))
        rows.append({"design": d, "n_dependent": int(dep.sum()), "n_independent": int((~dep).sum()),
                     "contrast": observed, "p_permutation": p})
    return pd.DataFrame(rows)


def equal_w_gap(gaps, groups, ws=(2.0, 4.0, 8.0, 12.0)):
    """Exploratory, chosen after seeing the results: per (design, group), the mean joint − product hit rate over
    the w in ws, how many of those w the joint is ahead at, and the group's label log-lift
    log P(S) − Σ log P(a)."""
    r = gaps[gaps.w.isin(ws)]
    out = r.groupby(["design", "group", "kind", "k"], sort=False).agg(
        mean_gap=("hit_diff", "mean"), mean_kid_diff=("kid_diff", "mean"),
        n_joint_ahead=("hit_diff", lambda d: int((d > 0).sum())), n_w=("hit_diff", "size")).reset_index()
    return out.merge(groups[["name", "log_lift"]].rename(columns={"name": "group"}), on="group")


def plot_hit_vs_kid_wrapped(cells, design, out, ncols=4):
    """Hit rate vs KID, product and joint, one panel per group (wrapped), points labelled by w."""
    rows_d = cells[cells.design == design]
    groups = list(dict.fromkeys(rows_d.group))
    nrows = math.ceil(len(groups) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.7 * ncols, 2.3 * nrows), squeeze=False)
    for ax, g in zip(axes.flat, groups):
        for method, color in METHODS.items():
            r = rows_d[(rows_d.group == g) & (rows_d.method == method)].sort_values("w")
            ax.plot(r.kid, r.hit_rate, "-o", color=color, lw=1.5, ms=3, label=method)
            for p in r.itertuples():
                ax.annotate(f"{p.w:g}", (p.kid, p.hit_rate), fontsize=6, color=MUTED, xytext=(2, 2),
                            textcoords="offset points")
        ax.set_title(f"{group_label(g)} ({rows_d[rows_d.group == g].kind.iloc[0]})", fontsize=7)
    for ax in axes.flat[len(groups):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("hit rate")
    for ax in axes[-1]:
        ax.set_xlabel("KID")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(DESIGNS[design], fontsize=9)
    _save(fig, out)


def plot_gap_by_group(gaps, groups, out, w=8.0):
    """Joint − product hit rate at one w against each group's count lift, one panel per design."""
    lift = groups.set_index("name").log_lift
    designs = [d for d in DESIGNS if d in set(gaps.design)]
    fig, axes = plt.subplots(1, len(designs), figsize=(3.2 * len(designs), 2.8), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], designs):
        rows = gaps[(gaps.design == d) & (gaps.w == w)]
        for kind, color in KIND_COLORS.items():
            r = rows[rows.kind == kind]
            ax.errorbar(lift[r.group].abs(), r.hit_diff, yerr=1.96 * r.se_diff, fmt="o", ms=4, color=color,
                        elinewidth=0.8, capsize=0, label=kind)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("|log lift| of the group's labels")
        ax.set_title(f"{DESIGNS[d]}, w = {w:g}", fontsize=8)
    axes[0, 0].set_ylabel("hit rate, joint − product")
    axes[0, 0].legend(fontsize=7)
    _save(fig, out)


def plot_velocity_terms(table, out, method="joint", w=1.0):
    """Along one method's trajectories: ‖J − P‖ / ‖J‖ and cos(J, P) vs t, one line per group."""
    table = table[(table.method == method) & (table.w == w)]
    designs = [d for d in DESIGNS if d in set(table.design)]
    metrics = (("relative", "‖J − P‖ / ‖J‖"), ("cos", "cos(J, P)"))
    fig, axes = plt.subplots(len(metrics), len(designs), figsize=(3.2 * len(designs), 2.4 * len(metrics)),
                             sharex=True, sharey="row", squeeze=False)
    for j, d in enumerate(designs):
        for g, rows in table[table.design == d].groupby("group", sort=False):
            for i, (col, _) in enumerate(metrics):
                axes[i, j].plot(rows.t, rows[col], color=KIND_COLORS[rows.kind.iloc[0]], lw=1, alpha=0.8)
        axes[0, j].set_title(f"{DESIGNS[d]}, {method} trajectories, w = {w:g}", fontsize=8)
        axes[-1, j].set_xlabel("t (0 = noise, 1 = data)")
    for i, (_, label) in enumerate(metrics):
        axes[i, 0].set_ylabel(label)
    handles = [plt.Line2D([], [], color=c, label=k) for k, c in KIND_COLORS.items()]
    axes[0, 0].legend(handles=handles, fontsize=7)
    _save(fig, out)


def velocity_summary(table):
    """Per design, group, method, w: the field measures averaged over the noisy (t < 0.5) and clean halves."""
    table = table.assign(half=(table.t >= 0.5).map({False: "t<0.5", True: "t>=0.5"}))
    return (table.groupby(["design", "kind", "group", "method", "w", "half"])[["relative", "cos", "single_cos"]]
            .mean().unstack("half").round(3))


def repro_table(repro_dir):
    """Long table (run, seed, method, w, kid, hit, kid_heldout, hit_judge2) from every composition results.json
    under repro_dir. kid/hit follow Ethan's setup; kid_heldout/hit_judge2 (NaN for older runs) use val+test
    images and the second judge."""
    rows = []
    for path in sorted(Path(repro_dir).glob("*/results.json")):
        name = path.parent.name
        m = re.fullmatch(r"(.*_pj[\d.]+)(?:_s(\d+))?", name)              # <run>[_s<seed>], seed 0 if absent
        run, seed = m.group(1), int(m.group(2) or 0)
        for key, r in json.load(open(path))["results"].items():
            for method, prefix in (("product", "naive A+B"), ("joint", "direct y={A,B}")):
                if key.startswith(prefix):
                    rows.append({"run": run, "seed": seed, "method": method,
                                 "w": float(key.split("w=")[1].rstrip(")")),
                                 "kid": r["kid_vs_real_AB"], "hit": r["categories"]["A & B"],
                                 "kid_heldout": r.get("kid_vs_heldout_AB", np.nan),
                                 "hit_judge2": r.get("categories_judge2", {}).get("A & B", np.nan)})
    return pd.DataFrame(rows).sort_values(["run", "seed", "method", "w"], ignore_index=True)


def plot_repro_seeds(table, out, kid="kid", hit="hit", xlabel="KID vs real A&B images",
                     ylabel="fraction judged A & B"):
    """Hit rate vs KID per run: mean over seeds (line) and each seed (faint points)."""
    runs = list(dict.fromkeys(table.run))
    fig, axes = plt.subplots(1, len(runs), figsize=(2.8 * len(runs), 2.6), squeeze=False)
    for ax, run in zip(axes[0], runs):
        for method, color in METHODS.items():
            r = table[(table.run == run) & (table.method == method)].rename(columns={kid: "x", hit: "y"})
            ax.scatter(r.x, r.y, s=6, color=color, alpha=0.3, lw=0)
            mean = r.groupby("w")[["x", "y"]].mean()
            ax.plot(mean.x, mean.y, "-o", color=color, ms=3, lw=1.5, label=method)
            for w, p in mean.iterrows():
                ax.annotate(f"{w:g}", (p.x, p.y), fontsize=6, color=MUTED, xytext=(2, -7),
                            textcoords="offset points")
        n_seeds = table[table.run == run].seed.nunique()
        ax.set_title(f"{run.replace('_bal_pj', ', balanced, pj ')} ({n_seeds} seeds)", fontsize=8)
        ax.set_xlabel(xlabel)
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=7, loc="lower right")
    _save(fig, out)


def repro_paired(table, kid="kid", hit="hit"):
    """Per run and w: joint − product hit and KID for each seed, and how many seeds favour the joint."""
    wide = table.pivot_table(index=["run", "w", "seed"], columns="method", values=[hit, kid])
    d = pd.DataFrame({"hit_diff": wide[hit]["joint"] - wide[hit]["product"],
                      "kid_diff": wide[kid]["joint"] - wide[kid]["product"]}).reset_index()
    return d.groupby(["run", "w"]).agg(
        n_seeds=("hit_diff", "count"), hit_diff_mean=("hit_diff", "mean"), hit_diff_min=("hit_diff", "min"),
        hit_diff_max=("hit_diff", "max"), kid_diff_mean=("kid_diff", "mean"),
        joint_lower_kid=("kid_diff", lambda x: int((x < 0).sum()))).round(4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full", default="results/celeba/step3_full")
    p.add_argument("--groups", default="figures/celeba/step3/groups.csv")
    p.add_argument("--repro", default="figures/celeba/ethan_cfg,figures/celeba/ethan_repro", help="comma-separated")
    p.add_argument("--out", default="figures/celeba/step3_full")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    full = Path(args.full)

    if list((full / "eval").glob("*/cells.csv")):            # an eval job may not have written any yet
        cells = load_cells(full / "eval")
        cells.to_csv(out / "cells.csv", index=False)
        for d in set(cells.design):
            plot_hit_vs_kid_wrapped(cells, d, out / f"hit_vs_kid_{d}.png")
        gaps = hit_gap(cells)
        gaps.to_csv(out / "hit_gap.csv", index=False)
        plot_gap_by_group(gaps, pd.read_csv(args.groups), out / "gap_by_group.png")
        print(gaps.round(3).to_string(index=False))
        summary = matched_kid_gap(cells)
        summary.to_csv(out / "matched_kid_gap.csv", index=False)
        print(summary.round(4).to_string(index=False))
        print(kind_contrast(summary).round(4).to_string(index=False))
        by_w = equal_w_gap(gaps, pd.read_csv(args.groups)).sort_values(["design", "kind", "log_lift"])
        by_w.to_csv(out / "equal_w_gap.csv", index=False)
        print(by_w.round(4).to_string(index=False))
    velocity = sorted((full / "velocity").glob("*.csv"))
    if velocity:
        table = pd.concat([pd.read_csv(v) for v in velocity], ignore_index=True)
        plot_velocity_terms(table, out / "velocity_terms_joint_w1.png")
        plot_velocity_terms(table, out / "velocity_terms_product_w8.png", method="product", w=8.0)
        summary = velocity_summary(table)
        summary.to_csv(out / "velocity_summary.csv")
        print(summary.to_string())
    for repro in args.repro.split(","):
        table = repro_table(repro)
        if not len(table):
            continue
        table.to_csv(Path(repro) / "seeds.csv", index=False)
        plot_repro_seeds(table, Path(repro) / "seeds.png")
        print(repro, "(Ethan's measures)\n", repro_paired(table).to_string())
        if table.kid_heldout.notna().any():
            plot_repro_seeds(table, Path(repro) / "seeds_heldout.png", "kid_heldout", "hit_judge2",
                             "KID vs held-out A&B images", "fraction judged A & B (second judge)")
            print(repro, "(held-out KID, second judge)\n",
                  repro_paired(table, "kid_heldout", "hit_judge2").to_string())


if __name__ == "__main__":
    main()
