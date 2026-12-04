"""Best-lambda rules, the pre-specified tests (spec section 9) and their figures.

    python -m celebaflow.mix_plots [--eval_root results/celeba/mix/eval] [--moments results/celeba/mix/moments]
                                   [--fig_dir figures/celeba/mix]

Reads every eval/<model>/cells.csv and moments/<condition>.json. Writes tests.json, csv
tables, the main-result grid (kid_hit_grid.csv) and figures to fig_dir. Missing conditions or theory cells are skipped and listed in tests.json.
"""
import argparse
import functools
import itertools
import json
import subprocess
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import torch
from scipy.stats import rankdata

from celebaflow.bias_variance import CONDITIONS, TS
from celebaflow.fid import poly_kernel, weighted_mmd2
from celebaflow.independence_plots import AQUA, BLUE, GRID, MUTED, ORANGE

WS_MAIN = [1, 2, 4, 8]
CANDIDATES = {0.0: "product", 0.25: "mix0.25", 0.5: "mix0.5", 0.75: "mix0.75", 1.0: "joint", 1.5: "mix1.5"}
LAMS = np.array(list(CANDIDATES))
LAMBDA_MAX = 1.5
EQUIVALENCE_WS = [1, 2, 4]
EQUIVALENCE_MARGIN = 0.25
KNOBS = {  # axis -> (knob value of each condition, predicted direction of lambda)
    "m": ({"m_low": 250, "center": 500, "m_high": 1000}, "greater"),
    "n": ({"n_low": 5000, "center": 10000, "n_high": 20000}, "less"),
}
PERM_SEED, BOOT_SEED, N_PERM = 0, 0, 10_000
EQUIVALENCE_SHARE = (7, 9)  # spec section 9: at least 7/9 of the conditions with data must pass, rounded up


def best_lambda_kid(lams, kids):
    """Minimizer of a quadratic fit of KID on lambda, clipped to [0, 1.5]; the candidate argmin if the fit is concave."""
    a, b, _ = np.polyfit(lams, kids, 2)
    if a <= 0:
        return float(lams[np.argmin(kids)])
    return float(np.clip(-b / (2 * a), 0, LAMBDA_MAX))


def rising_branch(ws, kids):
    """True from the KID-minimizing w onward, for points in order of ascending ws."""
    ws, kids = np.asarray(ws), np.asarray(kids)
    if (np.diff(ws) <= 0).any():
        raise ValueError("ws must be strictly ascending")
    return ws >= ws[np.argmin(kids)]


def matched_hit(ws, kids, hits, target):
    """Hit rate at KID = target, interpolated linearly in log KID along the rising branch; NaN if never crossed.
    Points with KID <= 0 (the unbiased estimate can go negative) have no log and are dropped."""
    order = np.argsort(ws)
    ws, kids, hits = np.asarray(ws)[order], np.asarray(kids)[order], np.asarray(hits)[order]
    keep = rising_branch(ws, kids) & (kids > 0)
    if target <= 0 or keep.sum() < 2:
        return float("nan")
    log_kid, hit, log_target = np.log(kids[keep]), hits[keep], np.log(target)
    for i in range(len(hit) - 1):
        if min(log_kid[i], log_kid[i + 1]) <= log_target <= max(log_kid[i], log_kid[i + 1]) and log_kid[i] != log_kid[i + 1]:
            return float(hit[i] + (hit[i + 1] - hit[i]) * (log_target - log_kid[i]) / (log_kid[i + 1] - log_kid[i]))
    return float("nan")


def drop_nan_pairs(x, y):
    """(x, y) without the pairs where either is not finite, and the number of pairs dropped."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok], int((~ok).sum())


def spearman_perm(x, y, alternative, n_perm=None, seed=0):
    """Spearman rho (average ranks for ties) and a one-sided permutation p. Exact over all n! permutations when
    n <= 9; otherwise n_perm (default 10^4) random permutations, with the observed ordering counted among them."""
    if alternative not in ("greater", "less"):
        raise ValueError(alternative)
    x, y, _ = drop_nan_pairs(x, y)
    n = len(x)
    rx, ry = rankdata(x) - (n + 1) / 2, rankdata(y) - (n + 1) / 2
    if n < 3 or not rx.any() or not ry.any():
        return float("nan"), float("nan")
    scale = np.linalg.norm(rx) * np.linalg.norm(ry)
    observed = rx @ ry / scale

    def as_extreme(rho):
        return rho >= observed - 1e-9 if alternative == "greater" else rho <= observed + 1e-9

    if n <= 9:
        count = total = 0
        perms = itertools.permutations(range(n))
        while len(chunk := np.array(list(itertools.islice(perms, 50_000)))):
            count += as_extreme(ry[chunk] @ rx / scale).sum()
            total += len(chunk)
        return float(observed), float(count / total)
    rng = np.random.default_rng(seed)
    n_perm = n_perm or N_PERM
    count = sum(as_extreme(ry[rng.permutation(n)] @ rx / scale) for _ in range(n_perm))
    return float(observed), float((count + 1) / (n_perm + 1))


def holm(ps):
    """Holm-adjusted p: monotone, capped at 1. NaN entries stay NaN and still count toward the family size."""
    adjusted = {k: float("nan") for k in ps}
    running = 0.0
    for i, k in enumerate(sorted((k for k in ps if np.isfinite(ps[k])), key=ps.get)):
        running = max(running, (len(ps) - i) * ps[k])
        adjusted[k] = min(1.0, running)
    return adjusted


def boot_best_lambda(feats_by_lam, f_ref, n_boot=200, seed=0):
    """Best lambda in each of n_boot resamples of the sample rows (same indices for every lambda) and of the
    reference rows. Each lambda's KID is kid_full of the resampled features, computed from the precomputed kernel
    matrices through row-multiplicity counts, so resampling costs a matrix-vector product."""
    lams = np.array(sorted(feats_by_lam))
    n, m = len(feats_by_lam[lams[0]]), len(f_ref)
    kxx = {lam: poly_kernel(feats_by_lam[lam], feats_by_lam[lam]) for lam in lams}
    kxy = {lam: poly_kernel(feats_by_lam[lam], f_ref) for lam in lams}
    kyy = poly_kernel(f_ref, f_ref)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        c = np.bincount(rng.integers(0, n, n), minlength=n)
        d = np.bincount(rng.integers(0, m, m), minlength=m)
        kids = [weighted_mmd2(kxx[lam], kyy, kxy[lam], c, d) for lam in lams]
        out[b] = best_lambda_kid(lams, np.array(kids))
    return out


def equivalence_spread(boot_best, margin=EQUIVALENCE_MARGIN):
    """True if the 95th percentile of (max - min over the w columns) of the bootstrap best lambdas is <= margin."""
    spread = boot_best.max(1) - boot_best.min(1)
    return bool(np.percentile(spread, 95) <= margin)


def paired_boot_ci(a, b, n_boot=2000, seed=0):
    """Mean of a - b over units, with a 95% percentile interval from resampling the units."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    if len(diff) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------- tables from the evaluation cells


def load_cells(eval_root):
    paths = sorted(Path(eval_root).glob("*/cells.csv"))
    cells = pd.concat([pd.read_csv(p).assign(source=p.parent.name) for p in paths], ignore_index=True)
    key = ["model", "method", "w", "noise"]
    values = [c for c in cells.columns if c not in key + ["source"]]
    dup = cells[cells.duplicated(key, keep=False)]
    conflict = dup.groupby(key)[values].nunique(dropna=False).gt(1).any(axis=1)
    if conflict.any():
        dirs = sorted(dup.set_index(key).loc[conflict[conflict].index].source.unique())
        raise ValueError(f"cells with the same (model, method, w, noise) but different values in: {dirs}")
    exact = cells.duplicated(key).sum()
    if exact:
        print(f"dropped {exact} exact duplicate cell rows", flush=True)
    return cells.drop_duplicates(key).drop(columns="source")


def kid_by_lambda(cells, noise, w=1.0):
    """models x candidate lambda table of KID at weight w; NaN where a model lacks that method."""
    rows = cells[(cells.noise == noise) & (cells.w == w) & cells.method.isin(CANDIDATES.values())]
    table = rows.pivot(index="model", columns="method", values="kid").reindex(columns=list(CANDIDATES.values()))
    table.columns = LAMS
    return table


def best_or_nan(kids):
    return best_lambda_kid(LAMS, kids.to_numpy()) if kids.notna().all() else float("nan")


def model_table(cells):
    """One row per model: condition, rep, tune KID at each candidate lambda (w = 1), per-model best lambda."""
    info = cells.drop_duplicates("model").set_index("model")[["condition", "rep"]]
    models = info.join(kid_by_lambda(cells, "tune"))
    models["best_lambda"] = models[LAMS].apply(best_or_nan, axis=1)
    return models


def load_moments(moments_dir):
    out = {}
    for c in CONDITIONS:
        path = Path(moments_dir) / f"{c}.json"
        if path.exists():
            out[c] = json.load(open(path))
    return out


def as_float(x):
    return float("nan") if x is None else float(x)


def condition_table(models, moments):
    """One row per condition: replicate-mean tune KID at each lambda (complete models only), its best lambda,
    and the moment estimates."""
    complete = models.dropna(subset=list(LAMS))
    mean_kid = complete.groupby("condition")[list(LAMS)].mean().reindex(CONDITIONS)
    conds = mean_kid.copy()
    conds["n_models"] = complete.groupby("condition").size().reindex(CONDITIONS).fillna(0).astype(int)
    conds["best_lambda"] = mean_kid.apply(best_or_nan, axis=1)
    m = lambda key: [as_float(moments[c][key]) if c in moments else float("nan") for c in CONDITIONS]
    conds["lam_star"], conds["se_jack"], conds["lambda_field"] = m("lambda_star"), m("se_jack"), m("lambda_field")
    conds["lam_star_t"] = [moments[c]["lambda_star_t"] if c in moments else None for c in CONDITIONS]
    return conds


# ---------------------------------------------------------------- the tests


def rank_test(x, y, alternative, n_perm=None):
    x, y, n_excluded = drop_nan_pairs(x, y)
    rho, p = spearman_perm(x, y, alternative, n_perm=n_perm, seed=PERM_SEED)
    return {"n": len(x), "rho": rho, "p": p}, n_excluded


def primary_test(conds, models):
    """Spearman of lambda-hat* against the best lambda (and against lambda_field), calibration, jackknife share."""
    result = {}
    n_excluded = {}
    for name, target in [("primary", "best_lambda"), ("primary_field", "lambda_field")]:
        stats, n_excluded[name] = rank_test(conds.lam_star, conds[target], "greater")
        both = conds[np.isfinite(conds.lam_star) & np.isfinite(conds[target])]
        stats["calibration"] = float((both.lam_star - both[target]).mean()) if len(both) else float("nan")
        result[name] = stats
    # the share is over models whose own best lambda, lambda-hat* and se_jack are all available
    m = models.join(conds[["lam_star", "se_jack"]], on="condition").dropna(subset=["best_lambda", "lam_star", "se_jack"])
    inside = (m.best_lambda - m.lam_star).abs() <= 1.96 * m.se_jack
    result["primary"]["jackknife_share"] = float(inside.mean()) if len(m) else float("nan")
    result["primary"]["jackknife_n_models"] = len(m)
    return result["primary"], result["primary_field"], n_excluded


def knob_test(models, values, alternative):
    sub = models[models.condition.isin(values)]
    stats, n_excluded = rank_test(sub.condition.map(values), sub.best_lambda, alternative)
    stats["alternative"] = alternative
    return stats, n_excluded


def equivalence_needed(n_evaluated):
    """Conditions that must pass: ceil(7/9 * n_evaluated), which is 6 of 7."""
    return -(-EQUIVALENCE_SHARE[0] * n_evaluated // EQUIVALENCE_SHARE[1])


def equivalence_summary(boot_by_condition):
    """Per-condition p_c and pass flags, the pass count, and the combined p = min(1, (n - k + 1) * p_(k)) with
    n conditions evaluated and k = equivalence_needed(n). With 7 conditions that is min(1, 2 * p_(6)): p_c is
    the share of bootstrap spreads (max - min of best lambda over w = 1, 2, 4) above the margin, and the p is a
    valid level-alpha test of '>= k of n conditions equivalent' (Bonferroni over the n - k allowed to fail)."""
    per_condition = {}
    for c in CONDITIONS:
        boot = boot_by_condition.get(c)
        if boot is None:
            per_condition[c] = {"p": float("nan"), "pass": False}
            continue
        spread = boot.max(1) - boot.min(1)
        per_condition[c] = {"p": float((spread > EQUIVALENCE_MARGIN).mean()), "pass": equivalence_spread(boot)}
    ps = sorted(v["p"] for v in per_condition.values() if np.isfinite(v["p"]))
    n, n_pass = len(ps), sum(v["pass"] for v in per_condition.values())
    k = equivalence_needed(n)
    return {
        "n_pass": n_pass, "n_evaluated": n, "n_needed": k, "pass_count_rule": n > 0 and n_pass >= k,
        "p": min(1.0, (n - k + 1) * ps[k - 1]) if n else float("nan"),
        "p_definition": f"p = min(1, {n - k + 1}*p_({k})) over {n} conditions with data; p_c is the share of bootstrap "
                        f"spreads above {EQUIVALENCE_MARGIN}, p_({k}) the {k}th-smallest p_c. Bonferroni over the "
                        f"{n - k} conditions allowed to fail. A condition with no data has no p_c.",
        "per_condition": per_condition,
    }



def run_tests(conds, models, boot_by_condition):
    primary, primary_field, n_excluded = primary_test(conds, models)
    secondary = {}
    for axis, (values, alternative) in KNOBS.items():
        secondary[axis], n_excluded[f"secondary_{axis}"] = knob_test(models, values, alternative)
    secondary["equivalence"] = equivalence_summary(boot_by_condition)
    adjusted = holm({k: v["p"] for k, v in secondary.items()})
    for k, v in secondary.items():
        v["p_holm"] = adjusted[k]
    return {"primary": primary, "primary_field": primary_field, "secondary": secondary, "n_excluded": n_excluded}


# ---------------------------------------------------------------- bootstrap over feature files


def usable_models(eval_root, names):
    """Models whose tune features exist for every candidate lambda at every equivalence w."""
    need = [f"{method}_w{w:g}.npy" for method in CANDIDATES.values() for w in EQUIVALENCE_WS]
    return [m for m in names if all((Path(eval_root) / m / "feats_tune" / f).exists() for f in need)]


def pooled_feats(eval_root, names, w):
    """Candidate lambda -> the models' tune features stacked row-wise (rows stay aligned across lambda)."""
    return {lam: np.concatenate([np.load(Path(eval_root) / m / "feats_tune" / f"{method}_w{w:g}.npy") for m in names])
            .astype(np.float64) for lam, method in CANDIDATES.items()}


def reference_features(cache, data_path, sets_dir):
    if Path(cache).exists():
        return np.load(cache).astype(np.float64)
    from celebaflow.fid import Inception  # needs pytorch_fid; only reached when the cache is missing
    images = np.load(data_path)["images"]
    val_ab = torch.from_numpy(images[np.load(Path(sets_dir) / "val.npz")["joint"]]).permute(0, 3, 1, 2).contiguous()
    feats = Inception("cuda" if torch.cuda.is_available() else "cpu").features(val_ab)
    np.save(cache, feats.astype(np.float16))
    return feats


def equivalence_bootstrap(eval_root, models, n_boot, ref_loader, missing):
    """Condition -> boot_best[n_boot, 3] (best lambda at w = 1, 2, 4 under the same resampled indices)."""
    out = {}
    for c in CONDITIONS:
        names = usable_models(eval_root, models.index[models.condition == c])
        if not names:
            missing["equivalence_skipped"].append(c)
            continue
        f_ref = ref_loader()
        out[c] = np.column_stack([boot_best_lambda(pooled_feats(eval_root, names, w), f_ref, n_boot, BOOT_SEED)
                                  for w in EQUIVALENCE_WS])
        print(f"{c}: bootstrap over {len(names)} models", flush=True)
    return out


# ---------------------------------------------------------------- practical comparisons


def practical_table(cells):
    """Per model and compared method, the test-noise differences from the baseline (method - baseline)."""
    tune = kid_by_lambda(cells, "tune").dropna()
    test = cells[cells.noise == "test"]
    rows = []
    for model, kids in tune.iterrows():
        mt = test[test.model == model]
        curve = lambda method: mt[mt.method == method].sort_values("w")
        baseline = "product" if kids[0.0] <= kids[1.0] else "joint"
        methods = {"theory_const": "theory_const", "theory_sched": "theory_sched", "tuned_constant": CANDIDATES[kids.idxmin()]}
        product = curve("product")
        targets = {}
        for w in (4, 8):
            at_w = product[product.w == w]
            targets[w] = float("nan")
            if not at_w.empty:
                on_branch = rising_branch(product.w.to_numpy(), product.kid.to_numpy())
                if on_branch[product.w.to_numpy() == w][0]:
                    targets[w] = at_w.kid.iloc[0]

        def metrics(method):
            c = curve(method)
            at_one = c[c.w == 1]
            values = {"kid_w1": at_one.kid.iloc[0] if len(at_one) else float("nan")}
            for w, target in targets.items():
                values[f"hit_at_product_kid_w{w}"] = (matched_hit(c.w.to_numpy(), c.kid.to_numpy(), c.hit.to_numpy(), target)
                                                      if len(c) >= 2 else float("nan"))
            return values

        base = metrics(baseline)
        for label, method in methods.items():
            for metric, value in metrics(method).items():
                rows.append({"model": model, "compared": label, "metric": metric, "method": method,
                             "baseline": baseline, "value": value, "baseline_value": base[metric]})
    return pd.DataFrame(rows, columns=["model", "compared", "metric", "method", "baseline", "value", "baseline_value"])


def practical_summary(table):
    out = {}
    for (compared, metric), r in table.groupby(["compared", "metric"]):
        a, b, n_dropped = drop_nan_pairs(r.value, r.baseline_value)
        mean, lo, hi = paired_boot_ci(a, b, seed=BOOT_SEED)
        out.setdefault(compared, {})[metric] = {"n": len(a), "n_excluded": n_dropped, "mean_diff": mean, "lo": lo, "hi": hi}
    return out


# ---------------------------------------------------------------- figures

plt.rcParams.update({"savefig.dpi": 200})


def save_with_caption(fig, caption, path):
    # ~13 characters of 8 pt text per inch; reserve one text line (~0.15 in) per wrapped line
    lines = textwrap.wrap(caption, int(13 * fig.get_figwidth()))
    fig.text(0.01, 0.01, "\n".join(lines), ha="left", va="bottom", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, (0.15 * len(lines) + 0.1) / fig.get_figheight(), 1, 1))
    fig.savefig(path)
    plt.close(fig)


def spread_labels(ys, gap):
    """{name: y} -> {name: label y}, moving labels up just enough that neighbours sit at least `gap` apart."""
    out, last = {}, -np.inf
    for name, y in sorted(ys.items(), key=lambda kv: kv[1]):
        last = max(y, last + gap)
        out[name] = last
    return out


def plot_best_vs_predicted(conds, models, tests, path):
    fig, ax = plt.subplots(figsize=(5.2, 5.4))
    ax.plot([0, LAMBDA_MAX], [0, LAMBDA_MAX], color=GRID, lw=1.5, zorder=0)
    # Predicted values cluster tightly, so labels go in a column to the right, pushed apart vertically
    labelled = conds.loc[list(CONDITIONS)].dropna(subset=["lam_star", "best_lambda"])
    label_y = spread_labels(labelled.best_lambda.to_dict(), gap=0.045)
    label_x = labelled.lam_star.max() + 0.08
    for c in CONDITIONS:
        row = conds.loc[c]
        mine = models[(models.condition == c)].best_lambda.dropna()
        ax.scatter(np.full(len(mine), row.lam_star), mine, s=10, color=MUTED, alpha=0.4, lw=0)
        if np.isfinite(row.lam_star) and np.isfinite(row.best_lambda):
            ax.errorbar(row.lam_star, row.best_lambda, xerr=1.96 * row.se_jack if np.isfinite(row.se_jack) else None,
                        fmt="o", color=BLUE, ms=6, capsize=3, lw=1.2, zorder=3)
            ax.annotate(c, (row.lam_star, row.best_lambda), xytext=(label_x, label_y[c]), fontsize=7, va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax.set_xlabel("predicted λ̂*  (bars: ±1.96 jackknife SE)")
    ax.set_ylabel("best λ from tuning-noise KID, w = 1")
    p = tests["primary"]
    caption = (f"Blue: condition-level best λ (mean KID over replicates). Grey: each model's own best λ. "
               f"Spearman ρ = {p['rho']:.2f}, one-sided exact p = {p['p']:.3f} over {p['n']} conditions; "
               f"mean(λ̂* − best λ) = {p['calibration']:+.2f}; {p['jackknife_share']:.0%} of models fall inside the jackknife interval.")
    save_with_caption(fig, caption, path)


def plot_lambda_star_t(conds, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ends = {c: conds.loc[c, "lam_star_t"][-1] for c in CONDITIONS if conds.loc[c, "lam_star_t"] is not None}
    label_y = spread_labels(ends, gap=0.022)
    for c in ends:
        profile = conds.loc[c, "lam_star_t"]
        is_center = c == "center"
        ax.plot(TS, profile, color=ORANGE if is_center else MUTED, lw=2.2 if is_center else 1, alpha=1 if is_center else 0.6)
        ax.annotate(c, (TS[-1], profile[-1]), xytext=(TS[-1] + 0.04, label_y[c]), fontsize=7, va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax.set_xlim(right=TS[-1] + 0.17)
    ax.set_ylim(min(0.75, min(np.min(conds.loc[c, "lam_star_t"]) for c in ends) - 0.03), max([1.02, *label_y.values()]) + 0.03)
    ax.axhspan(0, 1, color=GRID, alpha=0.35, lw=0)
    ax.set_xlabel("t")
    ax.set_ylabel("λ̂*(t)")
    center = conds.loc["center", "lam_star_t"]
    caption = ("Shaded band: λ between product (0) and joint (1). Orange: center. "
               + (f"Center's λ̂*(t) goes from {center[0]:.2f} at t = {TS[0]:.3f} to {center[-1]:.2f} at t = {TS[-1]:.3f}."
                  if center is not None else "Center moments are missing."))
    save_with_caption(fig, caption, path)


def plot_kid_vs_lambda(conds, models, path):
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.5), sharex=True)
    grid = np.linspace(0, LAMBDA_MAX, 100)
    near = 0
    for ax, c in zip(axes.flat, CONDITIONS):
        ax.set_title(c, fontsize=9)
        row = conds.loc[c]
        for _, r in models[models.condition == c].dropna(subset=list(LAMS)).iterrows():
            ax.plot(LAMS, r[LAMS].to_numpy(float), color=GRID, lw=0.8)
        if np.isfinite(row.best_lambda):
            kids = row[LAMS].to_numpy(float)
            ax.plot(LAMS, kids, "o", color=BLUE, ms=4)
            ax.plot(grid, np.polyval(np.polyfit(LAMS, kids, 2), grid), color=BLUE, lw=1.2)
            ax.axvline(row.best_lambda, color=BLUE, lw=1)
            if np.isfinite(row.lam_star):
                ax.axvline(row.lam_star, color=ORANGE, lw=1, ls="--")
                near += abs(row.lam_star - row.best_lambda) <= 0.25
    axes.flat[-1].axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("tune KID, w = 1")
    for ax in axes[-1]:
        ax.set_xlabel("λ")
    evaluated = int((np.isfinite(conds.best_lambda) & np.isfinite(conds.lam_star)).sum())
    caption = (f"Grey: single models; blue: replicate mean with its quadratic fit; solid line: best λ; "
               f"dashed orange: λ̂*. λ̂* lies within 0.25 of the best λ in {near} of {evaluated} conditions.")
    save_with_caption(fig, caption, path)


# ---------------------------------------------------------------- main results: KID / hit grids and sample grids

THEORY_METHODS = ["theory_const", "theory_sched"]
W_COLORS = {1: BLUE, 2: AQUA, 4: ORANGE, 8: "#7a4fb5"}
SAMPLE_GAP = 8  # white pixels between cells of the sample grid
TILE_ROWS, TILE_COLS, IMG = 2, 4, 64  # each cell shows the same 8 test starting points as a 2 x 4 tile


def kid_hit_grid(cells):
    """Test-noise KID and hit rate per condition x method x w: mean and replicate SD over the models of the
    condition, the mean bootstrap SE of KID, and the number of replicates."""
    test = cells[(cells.noise == "test") & cells.method.isin(list(CANDIDATES.values()) + THEORY_METHODS)]
    by = test.groupby(["condition", "method", "w"])
    out = by.agg(lam=("lam", "mean"), kid_mean=("kid", "mean"), kid_sd=("kid", "std"), kid_se_mean=("kid_se", "mean"),
                 hit_mean=("hit", "mean"), hit_sd=("hit", "std"), n_replicates=("model", "nunique")).reset_index()
    out["condition"] = pd.Categorical(out.condition, CONDITIONS, ordered=True)
    out["method"] = pd.Categorical(out.method, list(CANDIDATES.values()) + THEORY_METHODS, ordered=True)
    return out.sort_values(["condition", "w", "method"]).reset_index(drop=True)


def plot_metric_vs_lambda(grid, condition, metric, path):
    """metric is 'kid' or 'hit'. One line per w over the six candidate lambdas; bars are replicate SD."""
    rows = grid[(grid.condition == condition) & grid.method.isin(CANDIDATES.values())]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for w, r in rows.groupby("w"):
        r = r.sort_values("lam")
        ax.errorbar(r.lam, r[f"{metric}_mean"], yerr=r[f"{metric}_sd"].fillna(0), marker="o", ms=4, lw=1.4, capsize=2.5,
                    color=W_COLORS.get(int(w), MUTED), label=f"w = {w:g}")
    ax.set_xlabel("λ  (0 = product, 1 = joint)")
    ax.set_ylabel("test KID (lower is better)" if metric == "kid" else "hit rate (share judged Blond male)")
    if metric == "hit":
        ax.set_ylim(0, 1)
    ax.set_xticks(LAMS)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sample_mosaic(samples_dir, methods=tuple(CANDIDATES.values()), ws=tuple(WS_MAIN), gap=SAMPLE_GAP):
    """uint8 image: one row per method, one column per w, each cell the first 8 saved test samples as a 2 x 4
    tile, cells separated by white gaps. Raises if a cell's file is missing."""
    cell_h, cell_w = TILE_ROWS * IMG, TILE_COLS * IMG
    canvas = np.full((len(methods) * cell_h + (len(methods) - 1) * gap, len(ws) * cell_w + (len(ws) - 1) * gap, 3), 255, np.uint8)
    for i, method in enumerate(methods):
        for j, w in enumerate(ws):
            imgs = np.load(Path(samples_dir) / f"{method}_w{w:g}_test.npy")[:TILE_ROWS * TILE_COLS]
            if imgs.shape != (TILE_ROWS * TILE_COLS, IMG, IMG, 3):
                raise ValueError(f"{method} w={w:g}: expected 8 saved samples of 64x64x3, got {imgs.shape}")
            tile = imgs.reshape(TILE_ROWS, TILE_COLS, IMG, IMG, 3).transpose(0, 2, 1, 3, 4).reshape(cell_h, cell_w, 3)
            y, x = i * (cell_h + gap), j * (cell_w + gap)
            canvas[y:y + cell_h, x:x + cell_w] = tile
    return canvas


def plot_sample_grid(samples_dir, path, methods=tuple(CANDIDATES.values()), ws=tuple(WS_MAIN)):
    mosaic = sample_mosaic(samples_dir, methods, ws)
    cell_h, cell_w = TILE_ROWS * IMG, TILE_COLS * IMG
    fig, ax = plt.subplots(figsize=(mosaic.shape[1] / 150 + 0.8, mosaic.shape[0] / 150 + 0.5))
    ax.imshow(mosaic, interpolation="nearest")
    ax.set_xticks([j * (cell_w + SAMPLE_GAP) + cell_w / 2 for j in range(len(ws))], [f"w = {w:g}" for w in ws])
    ax.set_yticks([i * (cell_h + SAMPLE_GAP) + cell_h / 2 for i in range(len(methods))],
                  [f"λ = {lam:g}" for lam, m in CANDIDATES.items() if m in methods], rotation=90, va="center")
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- CLI


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_root", default="results/celeba/mix/eval")
    ap.add_argument("--moments", default="results/celeba/mix/moments")
    ap.add_argument("--fig_dir", default="figures/celeba/mix")
    ap.add_argument("--n_boot", type=int, default=200)
    ap.add_argument("--ref_feats", default="results/celeba/mix/ref_feats_tune.npy")
    ap.add_argument("--data", default="data/celeba/celeba64.npz")
    ap.add_argument("--sets_dir", default="results/celeba/mix/sets")
    args = ap.parse_args()
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cells = load_cells(args.eval_root)
    moments = load_moments(args.moments)
    models = model_table(cells)
    conds = condition_table(models, moments)
    missing = {
        "conditions_without_complete_models": [c for c in CONDITIONS if conds.loc[c, "n_models"] == 0],
        "conditions_without_moments": [c for c in CONDITIONS if c not in moments],
        "models_without_all_candidates": models.index[models.best_lambda.isna()].tolist(),
        "models_without_theory_cells": {
            m: sorted(set(["theory_const", "theory_sched"]) - set(cells[cells.model == m].method))
            for m in models.index if set(["theory_const", "theory_sched"]) - set(cells[cells.model == m].method)},
        "equivalence_skipped": [],
    }

    ref_loader = functools.cache(lambda: reference_features(args.ref_feats, args.data, args.sets_dir))
    boot = equivalence_bootstrap(args.eval_root, models, args.n_boot, ref_loader, missing)
    tests = run_tests(conds, models, boot)

    practical = practical_table(cells)
    tests["practical"] = practical_summary(practical)
    tests["missing"] = missing
    tests["environment"] = {"numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
                            "perm_seed": PERM_SEED, "n_perm_large": N_PERM, "boot_seed": BOOT_SEED, "n_boot": args.n_boot,
                            "practical_n_boot": 2000, "tune_noise_seed": 2, "test_noise_seed": 3,
                            "pandas": pd.__version__, "git_commit": git_commit()}
    json.dump(jsonable(tests), open(fig_dir / "tests.json", "w"), indent=1)

    models.to_csv(fig_dir / "best_lambda_by_model.csv")
    conds.drop(columns="lam_star_t").to_csv(fig_dir / "best_lambda_by_condition.csv")
    practical.to_csv(fig_dir / "practical_by_model.csv", index=False)
    pd.DataFrame({c: {"p": v["p"], "pass": v["pass"]} for c, v in tests["secondary"]["equivalence"]["per_condition"].items()}
                 ).T.to_csv(fig_dir / "equivalence_by_condition.csv")

    if np.isfinite(conds.best_lambda).any():
        plot_best_vs_predicted(conds, models, tests, fig_dir / "best_vs_predicted_lambda.png")
        plot_kid_vs_lambda(conds, models, fig_dir / "kid_vs_lambda_w1.png")
    if conds.lam_star_t.notna().any():
        plot_lambda_star_t(conds, fig_dir / "lambda_star_t_profiles.png")

    grid = kid_hit_grid(cells)
    grid.to_csv(fig_dir / "kid_hit_grid.csv", index=False)
    for c in grid.condition.dropna().unique():
        for metric in ["kid", "hit"]:
            plot_metric_vs_lambda(grid, c, metric, fig_dir / f"{metric}_vs_lambda_{c}.png")
    for model in models.index:
        samples_dir = Path(args.eval_root) / model / "samples"
        try:
            plot_sample_grid(samples_dir, fig_dir / f"samples_{model}.png")
        except FileNotFoundError:
            print(f"{model}: no complete sample set, skipping samples_{model}.png", flush=True)
    print(json.dumps(jsonable({k: tests[k] for k in ["primary", "primary_field", "n_excluded", "missing"]}), indent=1))


if __name__ == "__main__":
    main()
