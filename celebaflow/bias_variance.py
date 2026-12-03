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

import numpy as np
import torch

from celebaflow.data import to_float
from celebaflow.guidance_mix import terms
from celebaflow.unet import load_ema

TS = 0.025 + 0.05 * np.arange(20)
NOISE_SEED = 4
BATCH = 32
REFS = ["ref_r1", "ref_r2"]
CONDITIONS = ["center", "m_low", "m_high", "n_low", "n_high", "A_scarce", "B_scarce", "q_zero", "q_high"]
KEYS = ("var_J", "var_P", "cov", "b2")


def _sq(x):
    return float((x.double() ** 2).sum())


def estimates(J, P):
    """Spec section 6 estimators for J, P of shape [R, N, ...], each summed over the N points."""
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
    }


def _lambda(vJ, vP, c, b2):
    """lambda* from sums, with b2 clipped at 0. NaN where the denominator is numerically zero."""
    vJ, vP, c, b2 = (np.asarray(a, dtype=float) for a in (vJ, vP, c, b2))
    b2 = np.maximum(b2, 0)
    den = vJ + vP + b2 - 2 * c
    ok = den > 1e-12 * (vJ + vP + 1e-30)
    return np.where(ok, (vP + b2 - c) / np.where(ok, den, 1), np.nan)


class MomentSums:
    """Per-t running sums of the estimators, for all replicates (subset -1) and for each leave-one-out subset."""

    def __init__(self, R, n_t):
        self.R = R
        self.sums = {s: {k: np.zeros(n_t) for k in KEYS} for s in range(-1, R)}

    def add(self, J, P, t_index):
        for s, acc in self.sums.items():
            keep = [r for r in range(self.R) if r != s]
            for k, v in estimates(J[keep], P[keep]).items():
                acc[k][t_index] += v

    def lambda_star(self, subset=-1, per_t=False):
        acc = self.sums[subset]
        if per_t:
            return _lambda(acc["var_J"], acc["var_P"], acc["cov"], acc["b2"])
        return float(_lambda(*(acc[k].sum() for k in ("var_J", "var_P", "cov", "b2"))))

    def flags(self):
        out = []
        if any(np.isnan(self.lambda_star(s)) for s in self.sums):
            out.append("zero_denominator")
        if self.sums[-1]["b2"].sum() < 0:
            out.append("b2_clipped")
        return out

    def t_share(self):
        a = self.sums[-1]
        den = a["var_J"] + a["var_P"] + a["b2"] - 2 * a["cov"]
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


def paired_jdiag(J_a, J_c):
    """Unbiased estimate of the sum over points of |E J_a - E J_c|^2, from J_a, J_c of shape [R, N, ...].

    Replicate r of a condition is paired with replicate r of center: conditions reuse the same
    single-label and unconditional draws for a replicate id, so J_a and J_c are correlated and an
    unpaired variance correction would over-subtract. With d_r = J_a,r - J_c,r iid over r, the estimate is
    (|sum_r d_r|^2 - sum_r |d_r|^2) / (R (R - 1)) = |mean d|^2 - sum_r |d_r - mean d|^2 / (R (R - 1))."""
    R = J_a.shape[0]
    d = J_a.double() - J_c.double()
    return (_sq(d.sum(0)) - _sq(d)) / (R * (R - 1))


def conditions_in(models_root):
    """{condition: [checkpoint paths in replicate order]}; the ref_* models are not conditions."""
    found = {}
    for path in glob.glob(os.path.join(models_root, "*_r*", "best.pt")):
        m = re.fullmatch(r"(.+)_r(\d+)", os.path.basename(os.path.dirname(path)))
        if m and m.group(1) != "ref":
            found.setdefault(m.group(1), {})[int(m.group(2))] = path
    return {c: [reps[k] for k in sorted(reps)] for c, reps in found.items()}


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


def run_condition(name, paths, center_paths, images, x0, j_ref, dev, out_dir):
    """`center_paths`: the center checkpoints of replicates 1..R paired with this condition's (None if unavailable)."""
    R = len(paths)
    models = [load_ema(p, dev)[0] for p in paths]
    pair = name != "center" and center_paths is not None and len(center_paths) >= R
    center_models = [load_ema(p, dev)[0] for p in center_paths[:R]] if pair else []
    jdiag = 0.0 if name == "center" else float("nan")
    sums = MomentSums(R, len(TS))
    jbar = np.zeros((len(TS), *images.shape), dtype=np.float32)
    fl_num = fl_den = 0.0
    for ti in range(len(TS)):
        for sl in batches(len(images)):
            x = points(images[sl], x0[sl], ti)
            J, P = (torch.stack(v) for v in zip(*[terms(m, x, TS[ti])[1:] for m in models]))
            sums.add(J, P, ti)
            if pair:
                J_c = torch.stack([terms(m, x, TS[ti])[1] for m in center_models])
                jdiag = (0.0 if np.isnan(jdiag) else jdiag) + paired_jdiag(J, J_c)
            jbar[ti, sl] = J.mean(0).cpu().numpy()
            if j_ref is not None:
                num, den = field_lambda(J, P, j_ref[ti, sl].to(dev))
                fl_num += num
                fl_den += den
    del models, center_models
    torch.cuda.empty_cache()

    a = sums.sums[-1]
    lam_loo = [sums.lambda_star(r) for r in range(R)]
    b2_raw = float(a["b2"].sum())
    result = {
        "condition": name, "R": R,
        "lambda_star": sums.lambda_star(),
        "lambda_star_loo": lam_loo,
        "lambda_star_t": sums.lambda_star(per_t=True).tolist(),
        "t_share": sums.t_share().tolist(),
        "se_jack": jackknife_se(lam_loo),
        "b2_raw": b2_raw, "b2_clipped": max(b2_raw, 0.0),
        "var_J_sum": float(a["var_J"].sum()), "var_P_sum": float(a["var_P"].sum()), "cov_sum": float(a["cov"].sum()),
        "lambda_field": fl_num / fl_den if j_ref is not None else None,
        "jdiag_vs_center": jdiag,
        "flags": sums.flags(),
        "noise_seed": NOISE_SEED, "torch": torch.__version__, "numpy": np.__version__,
    }
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(result, f, indent=1)
    np.save(os.path.join(out_dir, f"jbar_{name}.npy"), jbar.astype(np.float16))


def write_summary(out_dir):
    results = {}
    for path in glob.glob(os.path.join(out_dir, "*.json")):
        with open(path) as f:
            r = json.load(f)
        results[r["condition"]] = r
    cols = ["condition", "R", "lambda_star", "se_jack", "lambda_field", "b2_raw", "b2_clipped",
            "var_J_sum", "var_P_sum", "cov_sum", "jdiag_vs_center", "flags"]
    order = sorted(results, key=lambda n: CONDITIONS.index(n) if n in CONDITIONS else len(CONDITIONS))
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols)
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
    ap.add_argument("--val_sets", default="results/celeba/mix/sets/val.npz")
    args = ap.parse_args()
    dev = "cuda"
    os.makedirs(args.out, exist_ok=True)

    conds = conditions_in(args.models_root)
    center_paths = conds.get("center")
    if args.only:
        conds = {c: conds[c] for c in args.only.split(",")}
    idx = np.load(args.val_sets)["joint"]
    images = to_float(torch.from_numpy(np.load(args.data)["images"][idx]).permute(0, 3, 1, 2)).to(dev)
    gen = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
    x0 = torch.randn(images.shape, generator=gen).to(dev)

    ref_paths = [os.path.join(args.models_root, r, "best.pt") for r in REFS]
    j_ref = None
    if all(os.path.exists(p) for p in ref_paths):
        j_ref = mean_j_ref(ref_paths, images, x0, dev)
    else:
        print("reference models missing: lambda_field is null")

    for name, paths in conds.items():
        print(name, len(paths), "replicates", flush=True)
        run_condition(name, paths, center_paths, images, x0, j_ref, dev, args.out)
    write_summary(args.out)


if __name__ == "__main__":
    main()
