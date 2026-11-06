"""Is the joint label probability equal to the product of single-label probabilities?

A *group* is 2-4 literals on distinct attributes, e.g. {Male=1, Eyeglasses=1, Bald=0}. Its attribute
subset has 2^k *cells* (value patterns); cell c sets attribute subset[i] to bit i of c.

Step 1 (label table only):
    python -m celebaflow.independence labels --split train
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def cell_index(values):
    """(..., k) bool -> int64 cell number sum_i values[..., i] * 2**i. The only definition of cell order."""
    k = values.shape[-1]
    if isinstance(values, torch.Tensor):
        powers = 2 ** torch.arange(k, device=values.device)
        return (values.long() * powers).sum(-1)
    return (values.astype(np.int64) * 2 ** np.arange(k)).sum(-1)


def group_name(attr_names, subset, cell):
    return "|".join(f"{attr_names[a]}={(cell >> i) & 1}" for i, a in enumerate(subset))


def group_counts(attrs, k):
    """All k-attribute subsets (S, k) and the number of images in each of their 2^k cells (S, 2^k)."""
    subsets = np.array(list(itertools.combinations(range(attrs.shape[1]), k)))
    counts = np.stack([np.bincount(cell_index(attrs[:, s]), minlength=2 ** k) for s in subsets])
    return subsets, counts


def label_table(attrs, attr_names, max_k=4, min_count=100):
    """One row per group with at least `min_count` images: joint vs product of single-label frequencies.
    log_lift = log P(S) - sum_a log P(a); log_lift_se is the counting error of log P(S)."""
    n_img = len(attrs)
    p1 = attrs.mean(0)
    rows = []
    for k in range(2, max_k + 1):
        subsets, counts = group_counts(attrs, k)
        bits = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1).astype(bool)          # (2^k, k)
        p_sub = p1[subsets][:, None, :]                                                   # (S, 1, k)
        p_prod = np.where(bits[None], p_sub, 1 - p_sub).prod(-1)                          # (S, 2^k)
        s_idx, cells = np.nonzero(counts >= min_count)
        n = counts[s_idx, cells]
        p_joint = n / n_img
        rows.append(pd.DataFrame({
            "k": k,
            "subset": ["-".join(map(str, subsets[s])) for s in s_idx],
            "cell": cells,
            "name": [group_name(attr_names, subsets[s], c) for s, c in zip(s_idx, cells)],
            "n": n,
            "p_joint": p_joint,
            "p_prod": p_prod[s_idx, cells],
            "log_lift": np.log(p_joint) - np.log(p_prod[s_idx, cells]),
            "log_lift_se": np.sqrt((1 - p_joint) / n),
        }))
    return pd.concat(rows, ignore_index=True)


def summarize_labels(table, n_top=20):
    out = {}
    for k, t in table.groupby("k"):
        a = t.log_lift.abs()
        top = t.loc[a.sort_values(ascending=False).index[:n_top]]
        out[f"k{k}"] = {
            "n_groups": len(t),
            "abs_log_lift_q50_q90_q99": [round(float(q), 4) for q in a.quantile([0.5, 0.9, 0.99])],
            "frac_beyond_2se": round(float((a > 1.96 * t.log_lift_se).mean()), 4),
            "frac_beyond_log2": round(float((a > np.log(2)).mean()), 4),
            "top": [{"name": r.name, "n": int(r.n), "log_lift": round(float(r.log_lift), 3)} for r in top.itertuples()],
        }
    return out


def run_labels(args):
    d = np.load(args.data)
    split = {"train": 0, "val": 1, "test": 2}[args.split]
    attrs = d["attrs"][d["split"] == split]
    names = [str(n) for n in d["attr_names"]]
    table = label_table(attrs, names, args.max_k, args.min_count)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "label_table.csv.gz", index=False)
    summary = {"split": args.split, "n_images": int(len(attrs)), "min_count": args.min_count,
               "max_k": args.max_k, **summarize_labels(table)}
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(args.summary, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lab = sub.add_parser("labels", help="step 1: joint vs product in the label table")
    lab.add_argument("--data", default="data/celeba/celeba64.npz")
    lab.add_argument("--split", default="train")
    lab.add_argument("--max_k", type=int, default=4)
    lab.add_argument("--min_count", type=int, default=100)
    lab.add_argument("--out_dir", default="results/celeba/independence")
    lab.add_argument("--summary", default="figures/celeba/independence/step1_summary.json")
    args = ap.parse_args()
    if args.cmd == "labels":
        run_labels(args)


if __name__ == "__main__":
    main()
