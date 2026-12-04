"""Variance, covariance and bias of the J and P guidance fields across replicate training sets, and the
mixing weight lambda* that minimises the mix's error (spec section 6).

    python -m celebaflow.bias_variance --models_root results/celeba/mix/models --out results/celeba/mix/moments
"""
import argparse
import csv
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

from celebaflow.count_sets import CONDITIONS as POOLS, N_BLOND_MEN, SETS
from celebaflow.data import to_float
from celebaflow.guidance_mix import terms
from celebaflow.unet import load_ema

TS = 0.025 + 0.05 * np.arange(20)
NOISE_SEED = 4
BATCH = 32
REFS = ["ref_r1", "ref_r2"]
CONDITIONS = list(POOLS)
CKPT = "last.pt"
KEYS = ("var_J", "var_P", "cov", "b2", "var_D")
TERMS = ("var_J", "var_P", "cov", "b2")


def _sq(x):
    return float((x.double() ** 2).sum())


def estimates(J, P):
    """Spec section 6 raw estimators for J, P of shape [R, N, ...], each summed over the N points.

    var_D is sigma_D^2 of D = J - P, which the overlap correction of b2 needs."""
    R = J.shape[0]
    J, P = J.double(), P.double()
    dJ, dP = J - J.mean(0), P - P.mean(0)
    D = J - P
    # sum over r != s of <D_r, D_s> = |sum_r D_r|^2 - sum_r |D_r|^2
    cross = _sq(D.sum(0)) - _sq(D)
    return {
        "var_J": _sq(dJ) / (R - 1),
        "var_P": _sq(dP) / (R - 1),
        "cov": float((dJ * dP).sum()) / (R - 1),
        "b2": cross / (R * (R - 1)),
        "var_D": _sq(D - D.mean(0)) / (R - 1),
    }


def correct_overlap(raw, f):
    """Spec section 6 overlap correction of raw sums (scalars or per-t arrays); b2 is not clipped here."""
    s = 1 / (1 - f)
    return {"var_J": raw["var_J"] * s, "var_P": raw["var_P"] * s, "cov": raw["cov"] * s,
            "b2": raw["b2"] - f * raw["var_D"] * s}


def _lambda(vJ, vP, c, b2):
    """lambda* from sums, with b2 clipped at 0. NaN where the denominator is numerically zero."""
    vJ, vP, c, b2 = (np.asarray(a, dtype=float) for a in (vJ, vP, c, b2))
    b2 = np.maximum(b2, 0)
    den = vJ + vP + b2 - 2 * c
    ok = den > 1e-12 * (vJ + vP + 1e-30)
    return np.where(ok, (vP + b2 - c) / np.where(ok, den, 1), np.nan)


class MomentSums:
    """Per-t running sums of the raw estimators, for all replicates (subset -1) and for each leave-one-out subset.

    The raw estimators are primary: replicates are i.i.d. pool draws from this train set (spec section 6).
    `sens=True` gives the blond-man-f overlap correction, an approximate sensitivity version.
    Leave-one-out subsets keep R - 1 >= 2 replicates, so every estimator's R - 1 and R (R - 1) divisors are positive."""

    def __init__(self, R, n_t, f):
        if R < 3:
            raise ValueError(f"need R >= 3 replicates for leave-one-out moments, got {R}")
        if not 0 <= f < 1:
            raise ValueError(f"overlap fraction f must be in [0, 1), got {f}")
        self.R, self.f = R, f
        self.sums = {s: {k: np.zeros(n_t) for k in KEYS} for s in range(-1, R)}

    def add(self, J, P, t_index):
        for s, acc in self.sums.items():
            keep = [r for r in range(self.R) if r != s]
            for k, v in estimates(J[keep], P[keep]).items():
                acc[k][t_index] += v

    def terms(self, subset=-1, sens=False):
        """Per-t arrays of var_J, var_P, cov, b2 (raw unless sens)."""
        acc = self.sums[subset]
        return correct_overlap(acc, self.f) if sens else {k: acc[k] for k in TERMS}

    def lambda_star(self, subset=-1, per_t=False, sens=False):
        t = self.terms(subset, sens)
        if per_t:
            return _lambda(*(t[k] for k in TERMS))
        return float(_lambda(*(t[k].sum() for k in TERMS)))

    def flags(self):
        out = []
        if any(np.isnan(self.lambda_star(s)) for s in self.sums):
            out.append("zero_denominator")
        if self.terms()["b2"].sum() < 0:
            out.append("b2_clipped")
        if self.f > 0.5:
            out.append("high_overlap")
        return out

    def t_share(self):
        t = self.terms()
        den = t["var_J"] + t["var_P"] + t["b2"] - 2 * t["cov"]
        return den / den.sum()


def field_lambda(J, P, J_ref):
    """(num, den) with lambda_field = num / den, the minimiser of mean |lam J + (1 - lam) P - J_ref|^2.

    J, P are [R, N, ...]; J_ref is [N, ...] and broadcasts over replicates."""
    D = (J - P).double()
    num = -float((D * (P - J_ref).double()).sum())
    return num, _sq(D)


def jackknife_se(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    return float(np.sqrt((n - 1) / n * ((values - values.mean()) ** 2).sum()))


def jdiag(jbar_a, jbar_c, var_a, R_a, var_c, R_c):
    """|J_a - J_c|^2 summed over points, minus the variance of the two replicate means.

    jbar_* are replicate-mean fields [20, N, ...], var_* the raw var_J sums, which are unbiased for the
    finite-population target, so the statistic is near 0 when J's mean does not differ between the conditions
    (spec section 6)."""
    diff = sum(float(((jbar_a[ti].astype(np.float64) - jbar_c[ti]) ** 2).sum()) for ti in range(len(jbar_a)))
    return diff - (var_a / R_a + var_c / R_c)


def conditions_in(models_root):
    """{condition: [checkpoint paths in replicate order]}; the ref_* models are not conditions."""
    found = {}
    for path in glob.glob(os.path.join(models_root, "*_r*", CKPT)):
        m = re.fullmatch(r"(.+)_r(\d+)", os.path.basename(os.path.dirname(path)))
        if m and m.group(1) != "ref":
            found.setdefault(m.group(1), {})[int(m.group(2))] = path
    return {c: [reps[k] for k in sorted(reps)] for c, reps in found.items()}


def overlap_fraction(condition, sets_dir=SETS):
    """f = m / (AB total) with m read from the condition's pool file; the first study's pools have no total and use 1387."""
    pool = np.load(Path(sets_dir) / f"{condition}_r1.npz")
    total = int(pool["n_ab_total"]) if "n_ab_total" in pool.files else N_BLOND_MEN
    return int(pool["m"]) / total


def points(images, x0, ti):
    t = float(TS[ti])
    return (1 - t) * x0 + t * images


def batches(n):
    return [slice(i, min(i + BATCH, n)) for i in range(0, n, BATCH)]


def mean_j_ref(ref_paths, images, x0, dev):
    """J_ref at every (t, image), the mean over the reference models; [20, N, 3, 64, 64] on the CPU."""
    out = torch.zeros(len(TS), *images.shape)
    for path in ref_paths:
        model, _ = load_ema(path, dev)
        for ti in range(len(TS)):
            for sl in batches(len(images)):
                out[ti, sl] += terms(model, points(images[sl], x0[sl], ti), TS[ti])[1].cpu() / len(ref_paths)
        del model
        torch.cuda.empty_cache()
    return out


def run_condition(name, paths, f, images, x0, j_ref, dev, out_dir):
    R = len(paths)
    models = [load_ema(p, dev)[0] for p in paths]
    sums = MomentSums(R, len(TS), f)
    jbar = np.zeros((len(TS), *images.shape), dtype=np.float32)
    fl_num = fl_den = 0.0
    for ti in range(len(TS)):
        for sl in batches(len(images)):
            x = points(images[sl], x0[sl], ti)
            J, P = (torch.stack(v) for v in zip(*[terms(m, x, TS[ti])[1:] for m in models]))
            sums.add(J, P, ti)
            jbar[ti, sl] = J.mean(0).cpu().numpy()
            if j_ref is not None:
                num, den = field_lambda(J, P, j_ref[ti, sl].to(dev))
                fl_num += num
                fl_den += den
    del models
    torch.cuda.empty_cache()

    primary = sums.terms()
    sens = sums.terms(sens=True)
    loo = [sums.lambda_star(r) for r in range(R)]
    loo_sens = [sums.lambda_star(r, sens=True) for r in range(R)]
    b2, b2_sens = float(primary["b2"].sum()), float(sens["b2"].sum())
    result = {
        "condition": name, "R": R, "f": f,
        "reps": [int(os.path.basename(os.path.dirname(p)).rsplit("_r", 1)[1]) for p in paths],  # index of the per-replicate lists
        "lambda_star": sums.lambda_star(),
        "lambda_star_loo": loo,
        "lambda_star_t": sums.lambda_star(per_t=True).tolist(),
        "lambda_star_t_loo": [sums.lambda_star(r, per_t=True).tolist() for r in range(R)],
        "t_share": sums.t_share().tolist(),
        "se_jack": jackknife_se(loo),
        "var_J_sum": float(primary["var_J"].sum()), "var_P_sum": float(primary["var_P"].sum()),
        "cov_sum": float(primary["cov"].sum()), "b2_sum": b2, "b2_clipped": max(b2, 0.0),
        "var_D_sum": float(sums.sums[-1]["var_D"].sum()),
        "lambda_star_sens": sums.lambda_star(sens=True),
        "lambda_star_loo_sens": loo_sens,
        "lambda_star_t_sens": sums.lambda_star(per_t=True, sens=True).tolist(),
        "se_jack_sens": jackknife_se(loo_sens),
        "var_J_sens": float(sens["var_J"].sum()), "var_P_sens": float(sens["var_P"].sum()),
        "cov_sens": float(sens["cov"].sum()), "b2_sens": b2_sens, "b2_sens_clipped": max(b2_sens, 0.0),
        "lambda_field": fl_num / fl_den if j_ref is not None else None,
        "flags": sums.flags(),
        "noise_seed": NOISE_SEED, "torch": torch.__version__, "numpy": np.__version__,
    }
    with open(os.path.join(out_dir, f"{name}.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    np.save(os.path.join(out_dir, f"jbar_{name}.npy"), jbar)


def jdiag_vs_center(out_dir, results):
    """{condition: jdiag against center}, NaN where the center or the condition's jbar file is missing.

    The m conditions test whether J's mean moves with m; the n, A_scarce and B_scarce conditions all have
    m = 500, so their J mean is expected to equal center's, except that J = v(AB) - v(null) and the null
    composition changes with n, so a nonzero value there is not by itself evidence that J is biased."""
    def jbar(name):
        return np.load(os.path.join(out_dir, f"jbar_{name}.npy"), mmap_mode="r")

    out = {}
    for name, r in results.items():
        paths = [os.path.join(out_dir, f"jbar_{n}.npy") for n in (name, "center")]
        if name == "center" or "center" not in results or not all(os.path.exists(p) for p in paths):
            out[name] = 0.0 if name == "center" else float("nan")
            continue
        c = results["center"]
        out[name] = jdiag(jbar(name), jbar("center"), r["var_J_sum"], r["R"], c["var_J_sum"], c["R"])
    return out


def write_summary(out_dir):
    results = {}
    for path in glob.glob(os.path.join(out_dir, "*.json")):
        with open(path) as fh:
            r = json.load(fh)
        results[r["condition"]] = r
    for name, v in jdiag_vs_center(out_dir, results).items():
        results[name]["jdiag_vs_center"] = v
    cols = ["condition", "R", "f", "lambda_star", "se_jack", "lambda_field", "var_J_sum", "var_P_sum", "cov_sum",
            "b2_sum", "b2_clipped", "var_D_sum", "jdiag_vs_center",
            "lambda_star_sens", "se_jack_sens", "var_J_sens", "var_P_sens", "cov_sens", "b2_sens", "flags"]
    order = sorted(results, key=lambda n: CONDITIONS.index(n) if n in CONDITIONS else len(CONDITIONS))
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for n in order:
            r = results[n]
            w.writerow({**{k: r[k] for k in cols[:-1]}, "flags": ";".join(r["flags"])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_root", default="results/celeba/mix/models")
    ap.add_argument("--out", default="results/celeba/mix/moments")
    ap.add_argument("--only", help="comma-separated conditions")
    ap.add_argument("--data", default="data/celeba/celeba64.npz")
    ap.add_argument("--sets", default=SETS, help="directory with the pool files and val.npz")
    ap.add_argument("--val_key", default="joint", help="array in val.npz holding the moment-image indices")
    args = ap.parse_args()
    dev = "cuda"
    os.makedirs(args.out, exist_ok=True)

    conds = conditions_in(args.models_root)
    if args.only:
        conds = {c: conds[c] for c in args.only.split(",")}
    idx = np.load(Path(args.sets) / "val.npz")[args.val_key]
    images = to_float(torch.from_numpy(np.load(args.data)["images"][idx]).permute(0, 3, 1, 2)).to(dev)
    gen = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
    x0 = torch.randn(images.shape, generator=gen).to(dev)

    ref_paths = [os.path.join(args.models_root, r, CKPT) for r in REFS]
    j_ref = None
    if all(os.path.exists(p) for p in ref_paths):
        j_ref = mean_j_ref(ref_paths, images, x0, dev)
    else:
        print("reference models missing: lambda_field is null")

    for name, paths in conds.items():
        print(name, len(paths), "replicates", flush=True)
        run_condition(name, paths, overlap_fraction(name, args.sets), images, x0, j_ref, dev, args.out)
    write_summary(args.out)


if __name__ == "__main__":
    main()
