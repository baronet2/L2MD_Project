"""Sampling, guidance mixing and the studies built on them.

    python sample_flow.py eval --model black_smile_r1 --pair black_smile --ws 4
    python sample_flow.py moments --models_root work/results/celeba/mix/models --out work/results/celeba/mix/moments
    python sample_flow.py grid-samples --study blond_male|pairs [--conditions ...]

eval: every guidance method at every weight for one trained 4-state model (spec section 8). Each
(method, w, noise) cell is appended to <out>/cells.csv; cells already in the file are skipped, so a
preempted job can simply be resubmitted.
moments: variance, covariance and bias of the J and P guidance fields across replicate training sets, and
the mixing weight lambda* that minimises the mix's error (spec section 6).
grid-samples: 10 images per (method, w) for replicate 1 of each condition, for the by-w sample grids.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

from data import (BM_SETS, CONDITIONS as BM_CONDITIONS, M_VARIANTS, N_BLOND_MEN, PAIRS, PAIRS_ROOT, load_npz, load_split, packed_path,
                         open_xz, pair_cols, resolve, sets_dir, to_float, to_uint8)
from judge import load_judge
from metrics import AB, Inception, kid_bootstrap_se, kid_full, nn_ratio
from unet import load_ema

MIX = Path("work/results/celeba/mix")
WS = [1, 2, 4, 8]
COLUMNS = ["model", "condition", "rep", "method", "lam", "w", "noise", "n", "kid", "kid_se", "hit", "hit_real", "nn_ratio"]
LAMBDA_MAX = 1.5
PAIR_LAMBDA_MAX = 2.0


# ---- Euler sampler ----------------------------------------------------------------------------------------------

def euler(v, x0, n_steps=100):
    """Integrate dx/dt = v(x, t) from t = 0 to 1 in n_steps Euler steps."""
    x, dt = x0.clone(), 1.0 / n_steps
    with torch.no_grad():
        for i in range(n_steps):
            x = x + dt * v(x, i * dt)
    return x


def model_velocity(model):
    """Unconditional velocity field."""
    def v(x, t):
        tt = torch.full((x.shape[0],), float(t), device=x.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x, tt, None).float()
    return v


def generate(vfn, x0, n_steps=100, batch=500):
    """Euler-sample from noise x0 with velocity fn vfn, `batch` samples at a time."""
    return torch.cat([euler(vfn, x0[i:i + batch], n_steps) for i in range(0, len(x0), batch)])


# ---- guidance mixing --------------------------------------------------------------------------------------------

PAIR_LABELS = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]


def state_velocity(model, state):
    """v(x, t) with the model held in `state` (0 = neither, 1 = A, 2 = B, 3 = AB).

    Works for a 4-state model and for an old 2-label additive model. Same no_grad, bf16 autocast
    and float output as model_velocity, so velocities from either kind are comparable."""
    def v(x, t):
        n = x.shape[0]
        tt = torch.full((n,), float(t), device=x.device)
        if model.n_states:
            y = torch.full((n,), state, dtype=torch.long, device=x.device)
        else:
            y = torch.tensor(PAIR_LABELS[state], device=x.device).expand(n, -1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x, tt, y).float()
    return v


def terms(model, x, t):
    """Return (v0, J, P): the unguided velocity, joint guidance and product-of-marginals guidance.

    J = v(AB) - v(∅) and P = (v(A) - v(∅)) + (v(B) - v(∅)); each step costs four network passes."""
    v0 = state_velocity(model, 0)(x, t)
    v1 = state_velocity(model, 1)(x, t)
    v2 = state_velocity(model, 2)(x, t)
    v3 = state_velocity(model, 3)(x, t)
    return v0, v3 - v0, (v1 - v0) + (v2 - v0)


def mix_velocity(model, w, lam):
    """v(x, t) = v0 + w * (lam(t) * J + (1 - lam(t)) * P). `lam` is a float or a function of float t."""
    def v(x, t):
        # Fixed lam of exactly 0 or 1 needs fewer network passes than the general four.
        if not callable(lam) and lam == 0.0:
            v0 = state_velocity(model, 0)(x, t)
            P = (state_velocity(model, 1)(x, t) - v0) + (state_velocity(model, 2)(x, t) - v0)
            return v0 + w * P
        if not callable(lam) and lam == 1.0:
            v0 = state_velocity(model, 0)(x, t)
            return v0 + w * (state_velocity(model, 3)(x, t) - v0)
        v0, J, P = terms(model, x, t)
        l = lam(float(t)) if callable(lam) else lam
        return v0 + w * (l * J + (1 - l) * P)
    return v


def schedule_from_grid(ts, lams):
    """Piecewise-linear lam(t) through (ts, lams); held at the end values outside the grid."""
    def lam(t):
        return float(np.interp(t, ts, lams))
    return lam


# Guidance methods to compare. The float is the fixed lam; None marks a schedule defined elsewhere.
METHODS: dict[str, float | None] = {
    "product": 0.0,
    "joint": 1.0,
    "mix0.25": 0.25,
    "mix0.5": 0.5,
    "mix0.75": 0.75,
    "mix1.5": 1.5,
    "theory_const": None,
    "theory_sched": None,
}

# Constant lam on a fine grid, plus the two theory methods.
FINE_LAMS = [i / 8 for i in range(13)] + [1.75, 2.0]
FINE_METHODS: dict[str, float | None] = {f"lam{l:g}": l for l in FINE_LAMS} | {"theory_const": None, "theory_sched": None}


# ---- moments: variance, covariance and bias of J and P across replicates -------------------------------------

TS = 0.025 + 0.05 * np.arange(20)
NOISE_SEED = 4
MOMENT_BATCH = 32
MOMENT_REFS = ["ref_r1", "ref_r2"]
MOMENT_CONDITIONS = list(BM_CONDITIONS)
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
    """{condition: [checkpoint paths in replicate order]}; the ref_* models are not conditions.
    Checkpoints that exist only packed (checkpoints/...) are listed under their results/ path, which resolve() maps back."""
    models_root = Path(models_root)
    roots = [models_root]
    packed = packed_path(models_root / "x_r1" / CKPT)
    if packed is not None:
        roots.append(packed.parent.parent)
    found = {}
    for root in roots:
        for path in glob.glob(os.path.join(root, "*_r*", CKPT + "*")):
            if path.removesuffix(".xz").rpartition("/")[2] != CKPT:
                continue
            m = re.fullmatch(r"(.+)_r(\d+)", os.path.basename(os.path.dirname(path)))
            if m and m.group(1) != "ref":
                found.setdefault(m.group(1), {})[int(m.group(2))] = str(models_root / f"{m.group(0)}" / CKPT)
    return {c: [reps[k] for k in sorted(reps)] for c, reps in found.items()}


def overlap_fraction(condition, sets=BM_SETS):
    """f = m / (AB total) with m read from the condition's pool file; the first study's pools have no total and use 1387."""
    pool = load_npz(Path(sets) / f"{condition}_r1.npz")
    total = int(pool["n_ab_total"]) if "n_ab_total" in pool.files else N_BLOND_MEN
    return int(pool["m"]) / total


def points(images, x0, ti):
    t = float(TS[ti])
    return (1 - t) * x0 + t * images


def batches(n):
    return [slice(i, min(i + MOMENT_BATCH, n)) for i in range(0, n, MOMENT_BATCH)]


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
    order = sorted(results, key=lambda n: MOMENT_CONDITIONS.index(n) if n in MOMENT_CONDITIONS else len(MOMENT_CONDITIONS))
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for n in order:
            r = results[n]
            w.writerow({**{k: r[k] for k in cols[:-1]}, "flags": ";".join(r["flags"])})


# ---- eval ------------------------------------------------------------------------------------------------

def pair_paths(pair, model, w):
    """Every path a pair-mode run reads or writes. The output directory is per (model, w) so the four
    weights of one model can run at once without appending to the same cells.csv."""
    return {
        "ckpt": PAIRS_ROOT / "models" / model / "last.pt",
        "sets": sets_dir(pair),
        "val": sets_dir(pair) / "val.npz",
        "model_set": sets_dir(pair) / f"{model}.npz",
        "moments": PAIRS_ROOT / "moments",
        "judge": PAIRS_ROOT / "judges" / pair,
        "out": PAIRS_ROOT / "eval" / model / f"w{w:g}",
    }



def parse_model_name(name):
    condition, rep = name.rsplit("_r", 1)
    return condition, int(rep)


def theory_lambdas(condition, rep, moments_dir=MIX / "moments", lam_max=LAMBDA_MAX):
    """(lam for theory_const, lam(t) for theory_sched), from the raw leave-one-out moments; None where missing or NaN."""
    path = Path(moments_dir) / f"{condition}.json"
    if not resolve(path).exists():
        print(f"no moments file {path}: skipping theory methods", flush=True)
        return None, None
    with open_xz(resolve(path)) as f:
        m = json.load(f)
    # The per-replicate lists are indexed by position, so replicate ids must be exactly 1..R.
    if m.get("reps") != list(range(1, len(m["lambda_star_loo"]) + 1)) or rep not in m["reps"]:
        raise ValueError(f"{path}: replicates {m.get('reps')} are not 1..R (lists have "
                         f"{len(m['lambda_star_loo'])} entries); rerun the moments command with all replicates before sampling rep {rep}")
    const = None
    loo = m["lambda_star_loo"][rep - 1]
    if np.isfinite(loo):
        const = float(np.clip(loo, 0, lam_max))
    else:
        print(f"lambda_star_loo is NaN for {condition} rep {rep}: skipping theory_const", flush=True)
    # lambda*(t) from the other replicates, like theory_const.
    per_t = np.array(m["lambda_star_t_loo"][rep - 1])
    sched = None
    if np.isfinite(per_t).all():
        sched = schedule_from_grid(TS, np.clip(per_t, 0, lam_max))
    else:
        print(f"lambda_star_t_loo has NaN for {condition} rep {rep}: skipping theory_sched", flush=True)
    return const, sched


def moments_dir(args):
    if args.moments:
        return Path(args.moments)
    return pair_paths(args.pair, args.model, 0)["moments"] if args.pair else MIX / "moments"


def done_cells(csv_path, sizes):
    """(method, w, noise, n) of the rows already in csv_path. A row whose n differs from the requested
    size for its noise set means the file came from a different run, so stop rather than mix."""
    if not csv_path.exists():
        return set()
    done = set()
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if int(r["n"]) != sizes[r["noise"]]:
                raise ValueError(f"{csv_path}: {r['method']} w={r['w']} {r['noise']} has n={r['n']}, "
                                 f"this run uses n={sizes[r['noise']]}; use a different --out")
            done.add((r["method"], float(r["w"]), r["noise"], int(r["n"])))
    return done


def append_row(csv_path, row):
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def save_cell_samples(out, tag, noise, samples, k):
    """Write the first k samples (uint8, N x 3 x 64 x 64) as a (k, 64, 64, 3) array."""
    (out / "samples").mkdir(exist_ok=True)
    np.save(out / "samples" / f"{tag}_{noise}.npy", samples[:k].permute(0, 2, 3, 1).numpy())


def method_table(args):
    """Method name -> constant lam (None for the theory methods, whose lam comes from the moments)."""
    if args.lams:
        return {f"lam{l:g}": l for l in (float(x) for x in args.lams.split(","))}
    return FINE_METHODS if args.pair else METHODS


def parse_eval_args(argv=None):
    ap = argparse.ArgumentParser(prog="sample_flow eval")
    ap.add_argument("--pair", help="attribute pair name (PAIRS or SPARES in celeba.data); takes paths, judge, "
                    "references and methods from work/results/celeba/mix_pairs")
    ap.add_argument("--model", required=True, help="name such as center_r3 (condition center, rep 3)")
    ap.add_argument("--ckpt", help="checkpoint to use instead of the models directory")
    ap.add_argument("--condition")
    ap.add_argument("--rep", type=int)
    ap.add_argument("--methods", help="comma-separated subset of METHODS (FINE_METHODS with --pair)")
    ap.add_argument("--lams", help="comma-separated constant lambdas; replaces the method table with lam<l> methods "
                    "(no theory methods). Without --pair, --out is required so work/results/celeba/mix/eval is never appended to")
    ap.add_argument("--ws", help="comma-separated subset of the weights")
    ap.add_argument("--n_tune", type=int, default=500)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--n_steps", type=int, default=100, help="Euler steps per sample")
    ap.add_argument("--out", help="output directory; default work/results/celeba/mix/eval/<model>")
    ap.add_argument("--moments", help="directory with the moments' <condition>.json; default work/results/celeba/mix/moments, or work/results/celeba/mix_pairs/moments with --pair")
    ap.add_argument("--judge", help="judge name or folder; default: the pair's probe with --pair, else clip_probe")
    ap.add_argument("--data", default="work/data/celeba/celeba64.npz")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model before sampling")
    ap.add_argument("--save_samples", type=int, default=0,
                    help="save the first K images of every cell to <out>/samples/<method>_w<w>_<noise>.npy")
    args = ap.parse_args(argv)
    if args.pair and not args.out and (not args.ws or len(args.ws.split(",")) != 1):
        ap.error("--pair without --out needs exactly one --ws value")
    if args.lams and not args.pair and not args.out:
        ap.error("--lams without --pair needs --out (the default directory belongs to the first study)")
    return args



def eval_main(argv):
    args = parse_eval_args(argv)

    condition, rep = args.condition, args.rep
    if condition is None or rep is None:
        parsed_condition, parsed_rep = parse_model_name(args.model)
        condition, rep = condition or parsed_condition, rep or parsed_rep
    all_methods = method_table(args)
    methods = args.methods.split(",") if args.methods else list(all_methods)
    ws = [float(w) for w in args.ws.split(",")] if args.ws else WS
    if args.pair:
        paths = pair_paths(args.pair, args.model, ws[0])
        out = Path(args.out or paths["out"])
        lam_max = PAIR_LAMBDA_MAX
    else:
        out = Path(args.out or MIX / "eval" / args.model)
        lam_max = LAMBDA_MAX
    csv_path = out / "cells.csv"
    sizes = {"tune": args.n_tune, "test": args.n_test}
    done = done_cells(csv_path, sizes)  # fail before loading anything if the directory holds another run
    for sub in ["feats_tune", "probs_tune", "probs_test"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    dev = "cuda"
    model, _ = load_ema(args.ckpt or (paths["ckpt"] if args.pair else MIX / "models" / args.model / "last.pt"))
    if args.compile:
        model = torch.compile(model)
    if args.pair:
        judge = load_judge(args.judge or paths["judge"])
    else:
        judge = load_judge(args.judge or "clip_probe")
    inc = Inception(dev)
    if any(all_methods[m] is None for m in methods):
        theory_const, theory_sched = theory_lambdas(condition, rep, moments_dir(args), lam_max)
    else:
        theory_const = theory_sched = None

    data = load_npz(args.data)
    images = data["images"]  # (N, 64, 64, 3) uint8

    def take(idx):
        return torch.from_numpy(images[idx]).permute(0, 3, 1, 2).contiguous()

    if args.pair:
        val_ab = take(load_npz(paths["val"])["joint"])
        test_images, test_cells = load_split("test", args.data, pair_cols(data["attr_names"], args.pair))
        sets_path = paths["model_set"]
    else:
        val_ab = take(load_npz(MIX / "sets" / "val.npz")["joint"])
        test_images, test_cells = load_split("test")
        sets_path = MIX / "sets" / f"{args.model}.npz"
    refs = {"tune": val_ab, "test": test_images[test_cells == AB]}
    seeds = {"tune": 2, "test": 3}
    ref_feats = {k: inc.features(v) for k, v in refs.items()}
    hit_real = {k: float((judge(v).argmax(1) == AB).mean()) for k, v in refs.items()}

    f_train_joint = f_val_ab = None
    if resolve(sets_path).exists():
        f_train_joint = inc.features(take(load_npz(sets_path)["ab"]))
        f_val_ab = ref_feats["tune"]

    for noise in ["tune", "test"]:
        if sizes[noise] == 0:
            continue
        g = torch.Generator().manual_seed(seeds[noise])
        x0 = torch.randn(sizes[noise], 3, 64, 64, generator=g).to(dev)  # CPU draw: same x0 on every machine
        for method in methods:
            lam = all_methods[method]
            if method == "theory_const":
                lam = theory_const
                if lam is None:
                    continue
            if method == "theory_sched" and theory_sched is None:
                continue
            for w in ws:
                if (method, w, noise, sizes[noise]) in done:
                    continue
                lam_fn = theory_sched if method == "theory_sched" else lam
                samples = to_uint8(generate(mix_velocity(model, w, lam_fn), x0, n_steps=args.n_steps)).cpu()
                feats = inc.features(samples)
                probs = np.asarray(judge(samples))
                tag = f"{method}_w{w:g}"
                if args.save_samples:
                    save_cell_samples(out, tag, noise, samples, args.save_samples)
                np.save(out / f"probs_{noise}" / f"{tag}.npy", probs)
                if noise == "tune":
                    np.save(out / "feats_tune" / f"{tag}.npy", feats.astype(np.float16))
                row = dict(
                    model=args.model, condition=condition, rep=rep, method=method,
                    lam=float("nan") if method == "theory_sched" else lam, w=w, noise=noise, n=len(samples),
                    kid=kid_full(feats, ref_feats[noise]), kid_se=kid_bootstrap_se(feats, ref_feats[noise]),
                    hit=float((probs.argmax(1) == AB).mean()), hit_real=hit_real[noise],
                    nn_ratio=nn_ratio(feats, f_train_joint, f_val_ab)
                    if noise == "test" and f_train_joint is not None else float("nan"),
                )
                append_row(csv_path, row)
                print({k: row[k] for k in ["method", "w", "noise", "kid", "hit", "nn_ratio"]}, flush=True)


def moments_main(argv):
    ap = argparse.ArgumentParser(prog="sample_flow moments")
    ap.add_argument("--models_root", default="work/results/celeba/mix/models")
    ap.add_argument("--out", default="work/results/celeba/mix/moments")
    ap.add_argument("--only", help="comma-separated conditions")
    ap.add_argument("--data", default="work/data/celeba/celeba64.npz")
    ap.add_argument("--sets", default=BM_SETS, help="directory with the pool files and val.npz")
    ap.add_argument("--val_key", default="joint", help="array in val.npz holding the moment-image indices")
    args = ap.parse_args(argv)
    dev = "cuda"
    os.makedirs(args.out, exist_ok=True)

    conds = conditions_in(args.models_root)
    if args.only:
        missing = [c for c in args.only.split(",") if c not in conds]
        if missing:
            raise SystemExit(f"no checkpoints under {args.models_root} for: {missing}")
        conds = {c: conds[c] for c in args.only.split(",")}
    idx = load_npz(Path(args.sets) / "val.npz")[args.val_key]
    images = to_float(torch.from_numpy(load_npz(args.data)["images"][idx]).permute(0, 3, 1, 2)).to(dev)
    gen = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
    x0 = torch.randn(images.shape, generator=gen).to(dev)

    ref_paths = [os.path.join(args.models_root, r, CKPT) for r in MOMENT_REFS]
    j_ref = None
    if all(resolve(p).exists() for p in ref_paths):
        j_ref = mean_j_ref(ref_paths, images, x0, dev)
    else:
        print("reference models missing: lambda_field is null")

    for name, paths in conds.items():
        print(name, len(paths), "replicates", flush=True)
        run_condition(name, paths, overlap_fraction(name, args.sets), images, x0, j_ref, dev, args.out)
    write_summary(args.out)


# ---- 10-image grids per (method, w) for the by-w figures ----------------------------------------------------------

GRID_N_SAMPLES = 10
GRID_REP = 1  # sample grids show replicate 1 of each condition
GRID_SEED = 3  # eval's test-noise seed, so the first images match the saved test samples
GRID_WS = [1, 2, 4, 8]
BM_LAMBDAS = {"product": 0.0, "mix0.25": 0.25, "mix0.5": 0.5, "mix0.75": 0.75, "joint": 1.0, "mix1.5": 1.5}


@torch.no_grad()
def grid_samples_main(argv):
    ap = argparse.ArgumentParser(prog="sample_flow grid-samples")
    ap.add_argument("--study", required=True, choices=["blond_male", "pairs"])
    ap.add_argument("--conditions", default=None, help="comma-separated; default: the study's seven conditions or six pairs")
    ap.add_argument("--n_steps", type=int, default=100)
    args = ap.parse_args(argv)

    if args.study == "blond_male":
        out_dir, models, moments, lam_max = Path("work/results/celeba/mix_by_w"), MIX / "models", MIX / "moments", LAMBDA_MAX
        fixed = BM_LAMBDAS
        method_names = list(BM_LAMBDAS) + ["theory_sched"]
        default_conditions = list(BM_CONDITIONS)
    else:
        out_dir, models, moments, lam_max = PAIRS_ROOT / "by_w_samples", PAIRS_ROOT / "models", PAIRS_ROOT / "moments", PAIR_LAMBDA_MAX
        fixed = {f"lam{l:g}": l for l in FINE_LAMS}
        method_names = list(fixed) + ["theory_sched", "theory_const"]
        default_conditions = list(PAIRS) + [f"{p}_{v}" for v in M_VARIANTS for p in PAIRS]
    conditions = args.conditions.split(",") if args.conditions else default_conditions

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(GRID_SEED)
    x0 = torch.randn(1000, 3, 64, 64, generator=g)[:GRID_N_SAMPLES].to(dev)  # first 10 of the 1000 test draws
    for condition in conditions:
        path = out_dir / f"samples_{condition}.npz"
        if path.exists():
            print("exists:", path, flush=True)
            continue
        model, _ = load_ema(models / f"{condition}_r{GRID_REP}" / "last.pt", dev)
        const, sched = theory_lambdas(condition, GRID_REP, moments, lam_max)
        lams = fixed | {"theory_sched": sched, "theory_const": const}
        missing = [m for m in method_names if lams[m] is None]
        if missing:
            raise SystemExit(f"{condition}: no lambda for {missing}, so the grid would have empty rows")
        out = {}
        for method in method_names:
            for w in GRID_WS:
                imgs = to_uint8(generate(mix_velocity(model, w, lams[method]), x0, n_steps=args.n_steps)).cpu().numpy()
                out[f"{method}_w{w}"] = imgs  # (N, 3, 64, 64) uint8
                print(condition, method, w, flush=True)
        # Write then rename, so a concurrent reader never sees a half-written file.
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")  # unique per process: concurrent jobs share this directory
        np.savez(tmp, **out)
        tmp.rename(path)


COMMANDS = {"eval": eval_main, "moments": moments_main, "grid-samples": grid_samples_main}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        sys.exit(f"usage: python sample_flow.py {{{','.join(COMMANDS)}}} [options]")
    COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
