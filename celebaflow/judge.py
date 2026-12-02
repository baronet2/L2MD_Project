"""Judges for the Blond_Hair (A) x Male (B) cell: metrics, a prior-tuned product rule, and the selection rule.

cell = 1*A + 2*B (0 neither, 1 A only, 2 B only, 3 AB), the same order as data.cell_index.
"""
import itertools
from pathlib import Path

import numpy as np
import torch

from celebaflow.classifier import load_classifier, predict
from celebaflow.data import cell_index

JUDGES = Path("results/celeba/judges")
BLOND, MALE = 9, 20


def cells_of(attrs):
    return cell_index(attrs[:, [BLOND, MALE]])


def cell_metrics(pred_cell, true_cell):
    """Per-cell recall and precision (0 where a cell is never predicted), their mean recall as balanced_acc,
    and the AB cell's recall and precision on their own."""
    recall, precision = [], []
    for c in range(4):
        hit = ((pred_cell == c) & (true_cell == c)).sum()
        recall.append(float(hit / max((true_cell == c).sum(), 1)))
        precision.append(float(hit / max((pred_cell == c).sum(), 1)))
    return {"balanced_acc": float(np.mean(recall)), "recall": recall, "precision": precision,
            "ab_recall": recall[3], "ab_precision": precision[3]}


def cell_probs(p_blond, p_male):
    """(N, 4) cell probabilities from the two attribute probabilities, treated as independent."""
    return np.stack([(1 - p_blond) * (1 - p_male), p_blond * (1 - p_male),
                     (1 - p_blond) * p_male, p_blond * p_male], 1)


def product_rule(p_blond, p_male, prior):
    return (cell_probs(p_blond, p_male) * prior).argmax(1)


def fit_prior(p_blond, p_male, true_cell):
    """Grid search over log-priors of cells 1..3 (cell 0 fixed at 1) for the best balanced accuracy.
    Ties go to the first grid point found."""
    grid = np.arange(-4, 4.5, 0.5)
    best, best_prior = -1.0, None
    for logs in itertools.product(grid, repeat=3):
        prior = np.exp([0.0, *logs])
        acc = cell_metrics(product_rule(p_blond, p_male, prior), true_cell)["balanced_acc"]
        if acc > best:
            best, best_prior = acc, prior
    return best_prior


def select_judge(val_metrics):
    """Name with the best balanced_acc among those with AB recall and precision both >= 0.80, else None."""
    passing = {n: m for n, m in val_metrics.items() if m["ab_recall"] >= 0.80 and m["ab_precision"] >= 0.80}
    return max(passing, key=lambda n: passing[n]["balanced_acc"]) if passing else None


class Judge:
    """Callable: (N, 3, 64, 64) uint8 images -> (N, 4) cell probabilities."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, imgs_uint8):
        return self.fn(imgs_uint8)


def load_judge(name):
    folder = JUDGES / name
    kind = (folder / "kind.txt").read_text().strip()
    if kind == "prior_rule":
        return load_prior_rule(folder)
    raise NotImplementedError(f"judge kind {kind!r} is not implemented yet")


def load_prior_rule(folder):
    prior = np.load(folder / "prior.npy")
    net, layout, _ = load_classifier("celeba_aug", 1.0)

    def fn(imgs_uint8):
        p = predict(net, layout, torch.as_tensor(imgs_uint8)).cpu().numpy()
        probs = cell_probs(p[:, BLOND], p[:, MALE]) * prior
        return probs / probs.sum(1, keepdims=True)

    return Judge(fn)
