"""Step 3, Task 2: pick the evaluated attribute groups by a fixed rule, before any generation.

Candidates have >= 1,000 training images, >= 300 val+test images (the KID reference set), and cover at most
25% of training images (a group most images already have leaves guidance little to do).
- dependent: |log lift| >= log 2 in the training labels (step 1), and the step-2 gap at t = 1 is more than
  twice the control's gap for the same group;
- independent: |log lift| < 0.1, and the step-2 gap at t = 1 is no larger than the control's.
Within each size k and kind, groups are drawn at random (fixed seed), at most one per attribute subset.

    python -m celebaflow.step3_groups        # writes figures/celeba/step3/groups.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from celebaflow.data import SPLITS
from celebaflow.independence import group_counts

MIN_TRAIN, MIN_VALTEST, MAX_FRACTION = 1000, 300, 0.25
DEPENDENT_LIFT, INDEPENDENT_LIFT = np.log(2), 0.1


def count_groups(attrs, table):
    """Number of rows of `attrs` that have each group of `table` (aligned with table rows)."""
    out = np.zeros(len(table), int)
    for k, g in table.groupby("k"):
        subsets, counts = group_counts(attrs, k)
        row = {"-".join(map(str, s)): i for i, s in enumerate(subsets)}
        out[(table.k == k).to_numpy()] = counts[[row[s] for s in g.subset], g.cell.to_numpy()]
    return out


def select_groups(table, real, control, n_per_k=4, seed=0, t=1.0):
    """table: step-1 label table plus an n_valtest column. real, control: step-2 by_group tables.
    Returns n_per_k groups per size k in {2, 3, 4}, half of each kind."""
    gap_real = real[real.t == t].set_index("name").mean_gap_pos.abs()
    gap_control = control[control.t == t].set_index("name").mean_gap_pos.abs()
    d = table.assign(gap_real=table.name.map(gap_real), gap_control=table.name.map(gap_control))
    d = d[(d.n >= MIN_TRAIN) & (d.n_valtest >= MIN_VALTEST) & (d.p_joint <= MAX_FRACTION)]
    d = d.dropna(subset=["gap_real", "gap_control"])
    lift = d.log_lift.abs()
    kinds = {"dependent": (lift >= DEPENDENT_LIFT) & (d.gap_real > 2 * d.gap_control),
             "independent": (lift < INDEPENDENT_LIFT) & (d.gap_real <= d.gap_control)}
    rng = np.random.default_rng(seed)
    picks = []
    for k in (2, 3, 4):
        for kind, mask in kinds.items():
            pool = d[mask & (d.k == k)]
            pool = pool.iloc[rng.permutation(len(pool))].drop_duplicates("subset")
            if len(pool) < n_per_k // 2:
                raise ValueError(f"only {len(pool)} {kind} groups of size {k} pass the rule")
            picks.append(pool.head(n_per_k // 2).assign(kind=kind))
    cols = ["name", "k", "subset", "cell", "kind", "n", "n_valtest", "log_lift", "gap_real", "gap_control"]
    return pd.concat(picks, ignore_index=True)[cols]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/celeba/celeba64.npz")
    p.add_argument("--table", default="results/celeba/independence/label_table.csv.gz")
    p.add_argument("--real", default="results/celeba/independence/celeba_aug/by_group.csv.gz")
    p.add_argument("--control", default="results/celeba/independence/ci_aug/by_group.csv.gz")
    p.add_argument("--n_per_k", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="figures/celeba/step3/groups.csv")
    args = p.parse_args()

    d = np.load(args.data)
    valtest = d["attrs"][np.isin(d["split"], [SPLITS["val"], SPLITS["test"]])]
    table = pd.read_csv(args.table)
    table = table[table.n >= MIN_TRAIN].reset_index(drop=True)
    table["n_valtest"] = count_groups(valtest, table)
    groups = select_groups(table, pd.read_csv(args.real), pd.read_csv(args.control), args.n_per_k, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    groups.to_csv(args.out, index=False)
    union = sorted({int(a) for s in groups.subset for a in s.split("-")})
    print(groups.to_string(index=False))
    print(f"{len(union)} attributes in the union: {union}")


if __name__ == "__main__":
    main()
