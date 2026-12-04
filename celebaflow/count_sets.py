"""Training pools for the guidance-mixing experiment (spec section 5, revision 10).

Cells: cell = 1*A + 2*B (0 neither, 1 A only, 2 B only, 3 AB). A pool holds image indices of the four cells;
labels are drawn per draw during training (train_flow.STATE_PROBS), not stored here.
"""
import csv
from pathlib import Path

import numpy as np

from celebaflow.judge import cells_of
from celebaflow.train_flow import CELL_WEIGHT, STATE_PROBS

SETS = Path("results/celeba/mix/sets")
DATA = Path("data/celeba/celeba64.npz")
N_NEITHER = 60000
STEPS, BATCH = 20000, 256  # for the views-per-image column
CELLS = ("ab", "a_only", "b_only", "neither")  # cell numbers 3, 1, 2, 0

CONDITIONS = {  # condition -> (m, n_A, n_B)
    "center": (500, 10000, 10000),
    "m_low": (250, 10000, 10000),
    "m_high": (1000, 10000, 10000),
    "n_low": (500, 5000, 5000),
    "n_high": (500, 20000, 20000),
    "A_scarce": (500, 5000, 20000),
    "B_scarce": (500, 20000, 5000),
}
REPS = 3
N_BLOND_MEN = 1387  # all of them, in the reference pools
REFS = {"ref_r1": 2001, "ref_r2": 2002}


def build_pool(cells, train_idx, m, n_A, n_B, rng, n_neither=N_NEITHER):
    """Each cell drawn without replacement from the train images of that cell."""
    pool = {}
    for name, cell, n in (("ab", 3, m), ("a_only", 1, n_A), ("b_only", 2, n_B), ("neither", 0, n_neither)):
        eligible = train_idx[cells[train_idx] == cell]
        if n > len(eligible):
            raise ValueError(f"{name}: need {n} images, only {len(eligible)} in the train split")
        pool[name] = rng.choice(eligible, n, replace=False)
    return pool


def build_val(cells, val_idx, rng):
    """Validation roles; images may repeat across roles. Blond = cells 1 and 3, male = cells 2 and 3."""
    blond = val_idx[(cells[val_idx] == 1) | (cells[val_idx] == 3)]
    male = val_idx[(cells[val_idx] == 2) | (cells[val_idx] == 3)]
    return {"joint": val_idx[cells[val_idx] == 3],
            "a_only": rng.choice(blond, 1000, replace=False),
            "b_only": rng.choice(male, 1000, replace=False),
            "uncond": rng.choice(val_idx, 2000, replace=False)}


def expected_exposure(m, n_A, n_B, n_neither):
    """Expected state shares per batch, AB draws per batch, and views per image over STEPS steps."""
    n = dict(zip(CELLS, (m, n_A, n_B, n_neither)))
    total = sum(CELL_WEIGHT[c] * n[c] for c in CELLS)
    share = {c: CELL_WEIGHT[c] * n[c] / total for c in CELLS}
    state = {s: sum(share[c] * STATE_PROBS[c][i] for c in CELLS) for i, s in enumerate(("null", "A", "B", "AB"))}
    views = STEPS * BATCH / total
    return {"share_null": state["null"], "share_A": state["A"], "share_B": state["B"],
            "ab_per_batch": BATCH * state["AB"],
            "views_ab": views * CELL_WEIGHT["ab"], "views_single": views * CELL_WEIGHT["a_only"],
            "views_neither": views * CELL_WEIGHT["neither"]}


def summary_row(name, pool):
    n = {c: len(pool[c]) for c in CELLS}
    return {"pool": name, **{f"n_{c}": n[c] for c in CELLS}, **expected_exposure(n["ab"], n["a_only"], n["b_only"], n["neither"])}


def save_pool(path, pool, condition, rep, m, n_A, n_B):
    np.savez(path, **pool, condition=condition, rep=rep, m=m, n_A=n_A, n_B=n_B, n_neither=N_NEITHER)


def main():
    data = np.load(DATA)
    cells = cells_of(data["attrs"])
    train_idx, val_idx = np.where(data["split"] == 0)[0], np.where(data["split"] == 1)[0]
    SETS.mkdir(parents=True, exist_ok=True)
    names, rows = [], []

    for position, (condition, (m, n_A, n_B)) in enumerate(CONDITIONS.items()):
        for rep in range(1, REPS + 1):
            pool = build_pool(cells, train_idx, m, n_A, n_B, np.random.default_rng(1000 * position + rep))
            name = f"{condition}_r{rep}"
            save_pool(SETS / f"{name}.npz", pool, condition, rep, m, n_A, n_B)
            names.append(name)
            rows.append(summary_row(name, pool))

    _, n_A, n_B = CONDITIONS["center"]
    for rep, (name, seed) in enumerate(REFS.items(), start=1):
        pool = build_pool(cells, train_idx, N_BLOND_MEN, n_A, n_B, np.random.default_rng(seed))
        save_pool(SETS / f"{name}.npz", pool, "ref", rep, N_BLOND_MEN, n_A, n_B)
        names.append(name)
        rows.append(summary_row(name, pool))

    np.savez(SETS / "val.npz", **build_val(cells, val_idx, np.random.default_rng(0)))
    (SETS / "tasks.txt").write_text("\n".join(names) + "\n")
    with open(SETS / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print((SETS / "summary.csv").read_text())


if __name__ == "__main__":
    main()
