"""Training pools for the six-pair study: the first study's center condition on other attribute pairs.

Cell = 1*A + 2*B, as in count_sets. Pools go under results/celeba/mix_pairs, never under the first study's tree.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from celebaflow import count_sets
from celebaflow.judge import cells_of

ROOT = Path("results/celeba/mix_pairs")
DATA = Path("data/celeba/celeba64.npz")

PAIRS = {
    "black_smile": ("Black_Hair", "Smiling"),
    "bangs_smile": ("Bangs", "Smiling"),
    "bangs_blond": ("Bangs", "Blond_Hair"),
    "bangs_male": ("Bangs", "Male"),
    "male_wavy": ("Male", "Wavy_Hair"),
    "blond_male": ("Blond_Hair", "Male"),
}
SPARES = {
    "smile_straight": ("Smiling", "Straight_Hair"),
    "bangs_straight": ("Bangs", "Straight_Hair"),
    "blond_wavy": ("Blond_Hair", "Wavy_Hair"),
    "brown_male": ("Brown_Hair", "Male"),
}
SPARE_FOR = {"smile_straight": "black_smile", "bangs_straight": "bangs_smile",
             "blond_wavy": "bangs_blond", "brown_male": "bangs_male"}

# log(P(AB) / (P(A) P(B))) in the CelebA train labels
LOG_LIFT = {"black_smile": -0.001, "bangs_smile": 0.123, "bangs_blond": 0.435, "bangs_male": -0.581,
            "male_wavy": -0.803, "blond_male": -1.993,
            "smile_straight": 0.012, "bangs_straight": 0.110, "blond_wavy": 0.381, "brown_male": -0.293}

M, N_A, N_B, N_NEITHER, REPS = 500, 10000, 10000, 50000, 5
N_MOMENT_IMAGES = 1000


def pair_cols(attr_names, pair):
    a, b = (PAIRS | SPARES)[pair]
    names = [str(n) for n in attr_names]
    return names.index(a), names.index(b)


def sets_dir(pair):
    return ROOT / "sets" / pair


def pool_seed(pair, rep):
    if pair in PAIRS:
        return 1000 * (10 + list(PAIRS).index(pair)) + rep
    return 1000 * (20 + list(SPARES).index(pair)) + rep


def build_pair(pair, data, out_dir):
    """Write <pair>_r1..REPS.npz and val.npz to out_dir; returns the model names.
    All pools are drawn before anything is written, so an undersized cell leaves out_dir untouched."""
    out_dir = Path(out_dir)
    cells = cells_of(data["attrs"], pair_cols(data["attr_names"], pair))
    train_idx = np.where(data["split"] == 0)[0]
    val_idx = np.where(data["split"] == 1)[0]

    pools = {}
    for rep in range(1, REPS + 1):
        rng = np.random.default_rng(pool_seed(pair, rep))
        pools[rep] = count_sets.build_pool(cells, train_idx, M, N_A, N_B, rng, n_neither=N_NEITHER)

    val = count_sets.build_val(cells, val_idx, np.random.default_rng(0))
    joint = val["joint"]
    val["moments"] = np.random.default_rng(0).choice(joint, min(N_MOMENT_IMAGES, len(joint)), replace=False)

    n_ab_total = int((cells[train_idx] == 3).sum())
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for rep, pool in pools.items():
        name = f"{pair}_r{rep}"
        np.savez(out_dir / f"{name}.npz", **pool, condition=pair, rep=rep, m=M, n_A=N_A, n_B=N_B,
                 n_neither=N_NEITHER, n_ab_total=n_ab_total, pair=pair)
        names.append(name)
    np.savez(out_dir / "val.npz", **val)
    return names


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="comma-separated names from PAIRS or SPARES")
    pairs = ap.parse_args(argv).pairs.split(",")

    data = np.load(DATA)
    data = {k: data[k] for k in ("attrs", "attr_names", "split")}
    tasks_path = ROOT / "sets" / "tasks.txt"
    tasks_path.parent.mkdir(parents=True, exist_ok=True)
    listed = tasks_path.read_text().splitlines() if tasks_path.exists() else []
    rows = []
    for pair in pairs:
        names = build_pair(pair, data, sets_dir(pair))
        listed += [f"{pair} {n}" for n in names if f"{pair} {n}" not in listed]
        rows += [{"pair": pair, **count_sets.summary_row(n, np.load(sets_dir(pair) / f"{n}.npz"))} for n in names]
    tasks_path.write_text("\n".join(listed) + "\n")

    summary_path = ROOT / "sets" / "summary.csv"
    old = list(csv.DictReader(open(summary_path))) if summary_path.exists() else []
    rows = [r for r in old if r["pair"] not in pairs] + rows
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(summary_path.read_text())


if __name__ == "__main__":
    main()
