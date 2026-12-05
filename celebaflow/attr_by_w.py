"""Four figures per condition against guidance weight w, one line per lambda: test KID, P(A), P(B), P(A, B).

    python -m celebaflow.attr_by_w [--study blond_male|pairs|all]    # CPU

P(A), P(B), P(A, B) are shares of the 1000 test samples whose judge argmax cell (cell = 1*A + 2*B) contains
A, contains B, or is AB. P(A, B) is the cells.csv hit rate and is asserted to match it. The first study's
constants are the original six lambdas plus the extra runs in mix_extra; pairs use the 15 constants of pair_by_w.
Reads results/celeba/mix, mix_extra and mix_pairs; writes only figures/celeba/by_w_sets/.
"""
import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

from celebaflow import kid_baseline, mix_by_w, pair_by_w
from celebaflow.pair_sets import PAIRS, ROOT as PAIRS_ROOT, base_pair

MIX = mix_by_w.MIX
MIX_EXTRA = Path("results/celeba/mix_extra")
FIGS = Path("figures/celeba/by_w_sets")
WS = mix_by_w.WS

WORDS = {"Blond_Hair": "Blond", "Male": "Male", "Black_Hair": "Black Hair", "Smiling": "Smiling",
         "Bangs": "Bangs", "Wavy_Hair": "Wavy Hair"}

BM_LAMS = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 3, 4]
BM_CONST = [f"lam{lam:g}" for lam in BM_LAMS]
BM_METHODS = BM_CONST + ["theory_sched", "theory_const"]
BM_RAMP = pair_by_w.blue_ramp(len(BM_CONST))


def bm_label(method):
    if method in ("theory_sched", "theory_const"):
        return pair_by_w.label(method)
    lam = float(method[3:])
    return f"λ = {lam:g}" + {0.0: " (product)", 1.0: " (joint)"}.get(lam, "")


def bm_style(method):
    if method in ("theory_sched", "theory_const"):
        return pair_by_w.style(method)
    i = BM_CONST.index(method)
    return dict(color=BM_RAMP[i], marker=pair_by_w.MARKERS[i % len(pair_by_w.MARKERS)], ms=3.5, lw=1.0, ls="-")


def method_key(row):
    """First-study methods are named product/mix0.25/joint/...; the lam column gives the constant."""
    if row.method.startswith("theory_"):
        return row.method
    return f"lam{row.lam:g}"


def metrics_of_source(cells_path, probs_dir, w_filter=None):
    """One row per (model, method, w) of the test noise in a cells.csv, with P(A), P(B), P(A, B) from the saved probs."""
    cells = pd.read_csv(cells_path)
    cells = cells[cells.noise == "test"].drop_duplicates(["model", "method", "w"])
    rows = []
    for r in cells.itertuples():
        w = int(round(r.w))
        probs = np.load(Path(probs_dir) / f"{r.method}_w{w}.npy")
        cell = probs.argmax(1)
        p_ab = float((cell == 3).mean())
        assert abs(p_ab - r.hit) < 1e-9, f"{r.model} {r.method} w={w}: P(A,B)={p_ab} but cells.csv hit={r.hit}"
        rows.append(dict(model=r.model, condition=r.condition, method=method_key(r), w=w, kid=r.kid,
                         pA=float(np.isin(cell, (1, 3)).mean()), pB=float(np.isin(cell, (2, 3)).mean()), pAB=p_ab))
    return rows


def collect_blond_male(mix=MIX, extra=MIX_EXTRA):
    rows = []
    for root in (mix, extra):
        for path in sorted(glob.glob(str(root / "eval" / "*" / "cells.csv"))):
            rows += metrics_of_source(path, Path(path).parent / "probs_test")
    d = pd.DataFrame(rows)
    return d[d.method.isin(BM_METHODS)]


def collect_pairs(root=PAIRS_ROOT):
    rows = []
    for path in sorted(glob.glob(str(root / "eval" / "*" / "w*" / "cells.csv"))):
        rows += metrics_of_source(path, Path(path).parent / "probs_test")
    d = pd.DataFrame(rows)
    return d[d.method.isin(pair_by_w.METHODS)]


def incomplete(d, condition, methods):
    """Why the condition cannot be plotted, or None: every model needs every method at every w."""
    dc = d[d.condition == condition]
    n_models = dc.model.nunique()
    counts = dc.groupby("model").size()
    if n_models == 0 or (counts != len(methods) * len(WS)).any() or set(dc.method) != set(methods):
        return f"{n_models} models, rows per model {sorted(set(counts))}, expected {len(methods) * len(WS)}"
    return None


def prob_ymin(d, condition, metric):
    by = d[d.condition == condition].groupby(["method", "w"])[metric].agg(["mean", "std"])
    low = (by["mean"] - by["std"].fillna(0)).min()
    return 0.5 if low >= 0.5 else float(np.floor(round(low / 0.05, 9)) * 0.05)


def plot_condition(d, condition, a, b, out_dir, methods, label_fn, style_fn, baseline_pair):
    out_dir.mkdir(parents=True, exist_ok=True)
    ylabels = {"pA": f"P({a})", "pB": f"P({b})", "pAB": f"P({a}, {b})"}
    for metric, suffix in (("kid", "kid"), ("pA", "pA"), ("pB", "pB"), ("pAB", "pAB")):
        mix_by_w.plot_metric(d, condition, metric, out_dir / f"{condition}_{suffix}.png", methods=methods,
                             label_fn=label_fn, style_fn=style_fn, subject=f"{a} & {b}", legend_outside=True,
                             ylabel=ylabels.get(metric),
                             ymin=0.5 if metric == "kid" else prob_ymin(d, condition, metric),
                             baseline=kid_baseline.load(baseline_pair) if metric == "kid" else None)
    print("plotted", condition, flush=True)


def run_blond_male(d, out_dir):
    done = []
    for condition in mix_by_w.CONDITIONS:
        why = incomplete(d, condition, BM_METHODS)
        if why:
            print("SKIPPED", condition, why, flush=True)
            continue
        plot_condition(d, condition, "Blond", "Male", out_dir, BM_METHODS, bm_label, bm_style, "blond_male")
        done.append(condition)
    return done


def run_pairs(d, out_dir):
    done = []
    for condition in sorted(set(d.condition)):
        why = incomplete(d, condition, pair_by_w.METHODS)
        if why:
            print("SKIPPED", condition, why, flush=True)
            continue
        a, b = (WORDS[x] for x in PAIRS[base_pair(condition)])
        plot_condition(d, condition, a, b, out_dir, pair_by_w.METHODS, pair_by_w.label, pair_by_w.style,
                       base_pair(condition))
        done.append(condition)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["blond_male", "pairs", "all"], default="all")
    args = ap.parse_args()
    if args.study in ("blond_male", "all"):
        done = run_blond_male(collect_blond_male(), FIGS / "blond_male_study")
        print("blond_male_study:", len(done) * 4, "figures", flush=True)
    if args.study in ("pairs", "all"):
        done = run_pairs(collect_pairs(), FIGS / "pairs")
        print("pairs:", len(done) * 4, "figures", flush=True)


if __name__ == "__main__":
    main()
