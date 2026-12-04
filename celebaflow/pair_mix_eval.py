"""Evaluate one trained 4-state model with every guidance method at every weight (spec section 8).

    python -m celebaflow.pair_mix_eval --model center_r3

Each (method, w, noise) cell is appended to results/celeba/mix/eval/<model>/cells.csv; cells already in
the file are skipped, so a preempted job can simply be resubmitted.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from celebaflow.bias_variance import TS
from celebaflow.data import to_uint8
from celebaflow.fid import Inception, kid_bootstrap_se, kid_full
from celebaflow.guidance_mix import FINE_METHODS, METHODS, mix_velocity, schedule_from_grid
from celebaflow.judge import load_judge, load_split
from celebaflow.pair_sets import ROOT, pair_cols, sets_dir
from celebaflow.sample import generate
from celebaflow.unet import load_ema

MIX = Path("results/celeba/mix")
WS = [1, 2, 4, 8]
COLUMNS = ["model", "condition", "rep", "method", "lam", "w", "noise", "n", "kid", "kid_se", "hit", "hit_real", "nn_ratio"]
AB = 3
LAMBDA_MAX = 1.5
PAIR_LAMBDA_MAX = 2.0


def pair_paths(pair, model, w):
    """Every path a pair-mode run reads or writes. The output directory is per (model, w) so the four
    weights of one model can run at once without appending to the same cells.csv."""
    return {
        "ckpt": ROOT / "models" / model / "last.pt",
        "sets": sets_dir(pair),
        "val": sets_dir(pair) / "val.npz",
        "model_set": sets_dir(pair) / f"{model}.npz",
        "moments": ROOT / "moments",
        "judge": ROOT / "judges" / pair,
        "out": ROOT / "eval" / model / f"w{w:g}",
    }


def nn_ratio(f_samples, f_train_joint, f_val_ab):
    """Median over samples of the distance to the nearest joint training image, divided by the same
    median for the val AB images. Near 0 means the samples copy training images."""
    def median_nn(f):
        d = torch.cdist(torch.as_tensor(f), torch.as_tensor(f_train_joint))
        return d.min(1).values.median().item()
    return median_nn(f_samples) / median_nn(f_val_ab)


def parse_model_name(name):
    condition, rep = name.rsplit("_r", 1)
    return condition, int(rep)


def theory_lambdas(condition, rep, moments_dir=MIX / "moments", lam_max=LAMBDA_MAX):
    """(lam for theory_const, lam(t) for theory_sched), from the raw leave-one-out moments; None where missing or NaN."""
    path = Path(moments_dir) / f"{condition}.json"
    if not path.exists():
        print(f"no moments file {path}: skipping theory methods", flush=True)
        return None, None
    m = json.load(open(path))
    # The per-replicate lists are indexed by position, so replicate ids must be exactly 1..R.
    if m.get("reps") != list(range(1, len(m["lambda_star_loo"]) + 1)) or rep not in m["reps"]:
        raise ValueError(f"{path}: replicates {m.get('reps')} are not 1..R (lists have "
                         f"{len(m['lambda_star_loo'])} entries); rerun bias_variance with all replicates before sampling rep {rep}")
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


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", help="attribute pair name (PAIRS or SPARES in celebaflow.pair_sets); takes paths, judge, "
                    "references and methods from results/celeba/mix_pairs")
    ap.add_argument("--model", required=True, help="name such as center_r3 (condition center, rep 3)")
    ap.add_argument("--ckpt", help="checkpoint to use instead of the models directory")
    ap.add_argument("--condition")
    ap.add_argument("--rep", type=int)
    ap.add_argument("--methods", help="comma-separated subset of METHODS (FINE_METHODS with --pair)")
    ap.add_argument("--lams", help="comma-separated constant lambdas; replaces the method table with lam<l> methods "
                    "(no theory methods). Without --pair, --out is required so results/celeba/mix/eval is never appended to")
    ap.add_argument("--ws", help="comma-separated subset of the weights")
    ap.add_argument("--n_tune", type=int, default=500)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--n_steps", type=int, default=100, help="Euler steps per sample")
    ap.add_argument("--out", help="output directory; default results/celeba/mix/eval/<model>")
    ap.add_argument("--moments", help="directory with the moments' <condition>.json; default results/celeba/mix/moments, or results/celeba/mix_pairs/moments with --pair")
    ap.add_argument("--judge", help="judge name; default is the one in results/celeba/judges/selected.txt")
    ap.add_argument("--data", default="data/celeba/celeba64.npz")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model before sampling")
    ap.add_argument("--save_samples", type=int, default=0,
                    help="save the first K images of every cell to <out>/samples/<method>_w<w>_<noise>.npy")
    args = ap.parse_args(argv)
    if args.pair and not args.out and (not args.ws or len(args.ws.split(",")) != 1):
        ap.error("--pair without --out needs exactly one --ws value")
    if args.lams and not args.pair and not args.out:
        ap.error("--lams without --pair needs --out (the default directory belongs to the first study)")
    return args


def main():
    args = parse_args()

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
        judge = load_judge(args.judge or Path("results/celeba/judges/selected.txt").read_text().strip())
    inc = Inception(dev)
    if any(all_methods[m] is None for m in methods):
        theory_const, theory_sched = theory_lambdas(condition, rep, moments_dir(args), lam_max)
    else:
        theory_const = theory_sched = None

    data = np.load(args.data)
    images = data["images"]  # (N, 64, 64, 3) uint8

    def take(idx):
        return torch.from_numpy(images[idx]).permute(0, 3, 1, 2).contiguous()

    if args.pair:
        val_ab = take(np.load(paths["val"])["joint"])
        test_images, test_cells = load_split("test", args.data, pair_cols(data["attr_names"], args.pair))
        sets_path = paths["model_set"]
    else:
        val_ab = take(np.load(MIX / "sets" / "val.npz")["joint"])
        test_images, test_cells = load_split("test")
        sets_path = MIX / "sets" / f"{args.model}.npz"
    refs = {"tune": val_ab, "test": test_images[test_cells == AB]}
    seeds = {"tune": 2, "test": 3}
    ref_feats = {k: inc.features(v) for k, v in refs.items()}
    hit_real = {k: float((judge(v).argmax(1) == AB).mean()) for k, v in refs.items()}

    f_train_joint = f_val_ab = None
    if sets_path.exists():
        f_train_joint = inc.features(take(np.load(sets_path)["ab"]))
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


if __name__ == "__main__":
    main()
