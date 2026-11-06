import numpy as np

from celebaflow.independence import cell_index, group_counts, group_name, label_table

ATTRS = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 0, 1]], bool)


def test_cell_index_bit_order():
    assert cell_index(np.array([[1, 0], [0, 1], [1, 1]], bool)).tolist() == [1, 2, 3]


def test_group_counts_pairs():
    subsets, counts = group_counts(ATTRS, 2)
    assert subsets.tolist() == [[0, 1], [0, 2], [1, 2]]
    assert counts[0].tolist() == [1, 1, 1, 1]


def test_label_table_lift_exact():
    t = label_table(ATTRS, ["A", "B", "C"], max_k=2, min_count=1)
    assert t[t.name == "A=1|C=1"].empty  # never co-occur
    row = t[t.name == "A=0|C=1"].iloc[0]
    assert row.n == 2 and np.isclose(row.log_lift, np.log(2))


def test_min_count_boundary_kept():
    attrs = np.zeros((200, 2), bool)
    attrs[:100] = True
    assert set(label_table(attrs, ["A", "B"], max_k=2, min_count=100).name) == {"A=1|B=1", "A=0|B=0"}


def test_group_name():
    assert group_name(["A", "B", "C"], (0, 2), 2) == "A=0|C=1"


def test_triples_counted():
    t = label_table(ATTRS, ["A", "B", "C"], max_k=3, min_count=1)
    row = t[t.name == "A=1|B=1|C=0"].iloc[0]
    assert row.k == 3 and row.n == 1
    assert np.isclose(row.p_prod, 0.5 * 0.5 * 0.5)


def test_gap_zero_when_joint_equals_product():
    import torch
    import torch.nn.functional as F
    from celebaflow.classifier import HeadLayout, log_probs, product_cell_log_probs
    from celebaflow.independence import cell_gaps

    lay = HeadLayout({2: np.array([[0, 1], [3, 5]]), 3: np.array([[0, 1, 2]])})
    single = torch.randn(6, 40)
    single_lp = torch.stack([F.logsigmoid(-single), F.logsigmoid(single)], -1)
    joint = [product_cell_log_probs(single_lp, lay.subsets[k]).reshape(6, -1) for k in (2, 3)]
    s_lp, j_lp = log_probs(torch.cat([single] + joint, 1), lay)
    gaps = cell_gaps(s_lp, j_lp, lay)
    assert all(g.abs().max() < 1e-5 for g in gaps.values())
    assert gaps[3].shape == (6, 1, 8)


def test_bootstrap_ci_constant_and_spread():
    import torch
    from celebaflow.independence import bootstrap_mean_ci

    lo, hi = bootstrap_mean_ci(torch.full((50, 2), 0.3))
    assert np.allclose(lo, 0.3) and np.allclose(hi, 0.3)
    lo, hi = bootstrap_mean_ci(torch.randn(2000, 1))
    assert lo[0] < 0 < hi[0] and hi[0] - lo[0] < 0.2


def test_summary_min_test_count():
    import pandas as pd
    from celebaflow.independence import summarize

    by_group = pd.DataFrame({"name": ["a", "b"], "k": [2, 2], "t": [1.0, 1.0], "n_test": [29, 30],
                             "mean_gap_pos": [5.0, 0.1], "mean_gap_all": [0.0, 0.0], "abs_gap_pos": [5.0, 0.1]})
    by_subset = pd.DataFrame({"k": [2], "subset": ["0-1"], "t": [1.0], "nll_joint": [0.0], "nll_prod": [0.0],
                              "nll_diff": [0.0], "nll_diff_lo": [0.0], "nll_diff_hi": [0.0]})
    s = summarize(by_group, by_subset, min_n_test=30)
    assert s["k2"]["t1.0"]["n_groups"] == 1 and s["k2"]["t1.0"]["abs_gap_median"] == 0.1
