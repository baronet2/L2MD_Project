import numpy as np
import pandas as pd
import torch

from celebaflow.classifier import (HeadLayout, loss_fn, noisy, sample_ci_labels, select_subsets,
                                   train_indices)
from celebaflow.independence import label_table


def test_noisy_endpoints():
    x1, x0 = torch.rand(2, 3, 8, 8) * 2 - 1, torch.randn(2, 3, 8, 8)
    assert torch.equal(noisy(x1, 0.0, x0), x0)
    assert torch.equal(noisy(x1, 1.0, x0), x1)


def test_layout_split_and_json():
    lay = HeadLayout({2: np.array([[0, 1], [0, 2]]), 3: np.array([[0, 1, 2]])})
    s, j = lay.split(torch.zeros(5, lay.n_logits))
    assert lay.n_logits == 40 + 8 + 8
    assert s.shape == (5, 40) and j[2].shape == (5, 2, 4) and j[3].shape == (5, 1, 8)
    back = HeadLayout.from_json(lay.to_json())
    assert back.n_logits == lay.n_logits
    assert all((back.subsets[k] == lay.subsets[k]).all() for k in lay.subsets)


def test_loss_uses_cell_index():
    lay = HeadLayout({2: np.array([[0, 1]])})
    attrs = torch.zeros(1, 40, dtype=torch.bool)
    attrs[0, 0] = True  # cell 1
    logits = torch.full((1, lay.n_logits), -20.0)
    logits[0, :40] = torch.where(attrs[0], 20.0, -20.0)
    logits[0, 40 + 1] = 20.0
    assert loss_fn(logits, attrs, lay) < 1e-3


def test_train_indices_only_train_split():
    assert train_indices(np.array([0, 1, 2, 0, 2, 0], np.int8)).tolist() == [0, 3, 5]


def test_ci_labels_independent():
    y = sample_ci_labels(np.full((20000, 40), 0.3), seed=0)
    assert np.abs(y.mean(0) - 0.3).max() < 0.015
    t = label_table(y, [f"a{i}" for i in range(40)], max_k=2, min_count=100)
    assert t.log_lift.abs().max() < 0.15


def test_select_subsets_counts():
    table = pd.DataFrame({"k": [4, 4, 4], "subset": ["0-1-2-3", "0-1-2-4", "0-1-2-5"],
                          "log_lift": [0.1, -2.0, 0.5]})
    sel = select_subsets(table, n_attr=6, n_quad_top=1, n_quad_random=1, seed=0)
    assert len(sel[2]) == 15 and len(sel[3]) == 20          # all pairs and triples of 6 attributes
    assert sel[4][0].tolist() == [0, 1, 2, 4]               # largest |log_lift| first
    assert len(sel[4]) == 2 and len({tuple(r) for r in sel[4]}) == 2
