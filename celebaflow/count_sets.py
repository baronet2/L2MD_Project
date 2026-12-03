"""Exact-count training sets for the guidance-mixing experiment (spec section 5).

Cells: cell = 1*A + 2*B (0 neither, 1 A only, 2 B only, 3 AB). Every image is in at most one role of a set.
"""
import csv
from pathlib import Path

import numpy as np

from celebaflow.judge import cells_of

SETS = Path("results/celeba/mix/sets")
DATA = Path("data/celeba/celeba64.npz")
Q_A, Q_B = 0.0572, 0.0203
N_UNCOND = 16000

_CENTER = {"m": 100, "n_A": 4000, "n_B": 4000, "kappa": 1}
CONDITIONS = {
    "center": dict(_CENTER),
    "m_low": {**_CENTER, "m": 25},
    "m_high": {**_CENTER, "m": 300},
    "n_low": {**_CENTER, "n_A": 1000, "n_B": 1000},
    "n_high": {**_CENTER, "n_A": 12000, "n_B": 12000},
    "A_scarce": {**_CENTER, "n_A": 1000, "n_B": 12000},
    "B_scarce": {**_CENTER, "n_A": 12000, "n_B": 1000},
    "q_zero": {**_CENTER, "kappa": 0},
    "q_high": {**_CENTER, "kappa": 2.5},
}
for _name, _cond in CONDITIONS.items():
    _cond["reps"] = 8 if _name == "center" else 4
REF = {"m": 900, "n_A": 4000, "n_B": 4000, "kappa": 1, "reps": 2}


def joint_sets(ab_idx, m, reps, seed):
    """Disjoint slices of one permutation of the AB images."""
    if m * reps > len(ab_idx):
        raise ValueError(f"need {m * reps} AB images for {reps} joint sets of {m}, only {len(ab_idx)} available")
    perm = np.random.default_rng(seed).permutation(ab_idx)
    return [perm[r * m:(r + 1) * m] for r in range(reps)]


def uncond_counts(cells, train_idx):
    """Per-cell sizes of the unconditional role: natural train shares of N_UNCOND, the rounding remainder going to the largest cell."""
    natural = np.bincount(cells[train_idx], minlength=4)
    counts = np.round(N_UNCOND * natural / natural.sum()).astype(int)
    counts[natural.argmax()] += N_UNCOND - counts.sum()
    return counts


def build_set(cells, train_idx, cond, joint, rng):
    """Draw the single-label and unconditional roles around a given joint set.

    The unconditional role is an exact stratified sample at natural train cell proportions, drawn from the
    images not already in this set's other roles.
    """
    eligible = {c: train_idx[cells[train_idx] == c] for c in range(4)}
    eligible[3] = np.setdiff1d(eligible[3], joint)

    def take(cell, n):
        if n > len(eligible[cell]):
            raise ValueError(f"cell {cell}: need {n} images, only {len(eligible[cell])} left")
        picked = rng.choice(eligible[cell], n, replace=False)
        eligible[cell] = np.setdiff1d(eligible[cell], picked)
        return picked

    ab_a = round(cond["kappa"] * Q_A * cond["n_A"])
    ab_b = round(cond["kappa"] * Q_B * cond["n_B"])
    a_only = np.concatenate([take(3, ab_a), take(1, cond["n_A"] - ab_a)])
    b_only = np.concatenate([take(3, ab_b), take(2, cond["n_B"] - ab_b)])
    uncond = np.concatenate([take(c, n) for c, n in enumerate(uncond_counts(cells, train_idx))])
    return {"joint": joint, "a_only": a_only, "b_only": b_only, "uncond": uncond}


def build_val(cells, val_idx, rng):
    """Validation roles; images may repeat across roles. Blond = cells 1 and 3, male = cells 2 and 3."""
    blond = val_idx[(cells[val_idx] == 1) | (cells[val_idx] == 3)]
    male = val_idx[(cells[val_idx] == 2) | (cells[val_idx] == 3)]
    return {"joint": val_idx[cells[val_idx] == 3],
            "a_only": rng.choice(blond, 1000, replace=False),
            "b_only": rng.choice(male, 1000, replace=False),
            "uncond": rng.choice(val_idx, 2000, replace=False)}


def task_names():
    names = [f"{name}_r{rep}" for name, cond in CONDITIONS.items() for rep in range(1, cond["reps"] + 1)]
    return names + [f"ref_r{rep}" for rep in range(1, REF["reps"] + 1)]


def summary_row(name, cells, roles):
    condition, _, rep = name.rpartition("_r") if name != "val" else ("val", "", "")
    row = {"condition": condition, "rep": rep}
    for role, idx in roles.items():
        row[f"n_{role}"] = len(idx)
        row[f"ab_{role}"] = int((cells[idx] == 3).sum())
    return row


def save_set(path, roles, cond_name, rep, cond):
    np.savez(path, **roles, condition=cond_name, rep=rep,
             m=cond["m"], n_A=cond["n_A"], n_B=cond["n_B"], kappa=cond["kappa"])


def main():
    attrs_split = np.load(DATA)
    cells = cells_of(attrs_split["attrs"])
    split = attrs_split["split"]
    train_idx, val_idx = np.where(split == 0)[0], np.where(split == 1)[0]
    ab_idx = train_idx[cells[train_idx] == 3]
    SETS.mkdir(parents=True, exist_ok=True)
    rows = []

    for position, (name, cond) in enumerate(CONDITIONS.items()):
        joints = joint_sets(ab_idx, cond["m"], cond["reps"], seed=1000 + position)
        for rep in range(1, cond["reps"] + 1):
            roles = build_set(cells, train_idx, cond, joints[rep - 1], np.random.default_rng(rep))
            save_set(SETS / f"{name}_r{rep}.npz", roles, name, rep, cond)
            rows.append(summary_row(f"{name}_r{rep}", cells, roles))

    for rep in range(1, REF["reps"] + 1):
        joint = joint_sets(ab_idx, REF["m"], 1, seed=2000 + rep)[0]
        roles = build_set(cells, train_idx, REF, joint, np.random.default_rng(100 + rep))
        save_set(SETS / f"ref_r{rep}.npz", roles, "ref", rep, REF)
        rows.append(summary_row(f"ref_r{rep}", cells, roles))

    val = build_val(cells, val_idx, np.random.default_rng(0))
    np.savez(SETS / "val.npz", **val)
    rows.append(summary_row("val", cells, val))

    (SETS / "tasks.txt").write_text("\n".join(task_names()) + "\n")
    with open(SETS / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print((SETS / "summary.csv").read_text())


if __name__ == "__main__":
    main()
