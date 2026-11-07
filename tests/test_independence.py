import numpy as np

from celebaflow.data import cell_index
from celebaflow.independence import group_counts, group_name, label_table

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


def test_evaluate_t_sums_match_direct_computation():
    import torch
    import torch.nn as nn
    from celebaflow.classifier import HeadLayout, log_probs, product_cell_log_probs
    from celebaflow.independence import evaluate_t

    lay = HeadLayout({2: np.array([[0, 1], [2, 3]]), 3: np.array([[0, 1, 2]])})
    fixed = torch.randn(lay.n_logits, generator=torch.Generator().manual_seed(0))

    class Stub(nn.Module):  # same logits for every image
        def forward(self, x):
            return fixed.expand(len(x), -1)

    attrs = torch.zeros(5, 40, dtype=torch.bool)
    attrs[[0, 1, 2], 0] = True
    attrs[[1, 3], 1] = True
    attrs[[0, 4], 3] = True
    x1 = torch.zeros(5, 3, 64, 64, dtype=torch.uint8)
    acc = evaluate_t(Stub(), lay, x1, attrs, torch.zeros(5, 3, 64, 64), 1.0, batch=2, dev="cpu")

    s_lp, j_lp = log_probs(fixed[None], lay)
    for k, subs in lay.subsets.items():
        gap = (j_lp[k] - product_cell_log_probs(s_lp, subs))[0]                  # (S, 2^k)
        a = acc[k]
        cells = cell_index(attrs[:, torch.as_tensor(subs)])                         # (5, S)
        assert torch.allclose(torch.cat(a["g_true"]), gap.gather(1, cells.T).T, atol=1e-5)
        assert torch.allclose(a["all_sum"].reshape(len(subs), -1) / 5, gap, atol=1e-5)
        n = a["pos_n"].reshape(len(subs), -1)
        for s in range(len(subs)):
            for c in range(2 ** k):
                assert n[s, c] == (cells[:, s] == c).sum()
                if n[s, c] > 0:
                    assert torch.isclose(a["pos_sum"].reshape(len(subs), -1)[s, c] / n[s, c], gap[s, c], atol=1e-5)


def test_subset_log_probs_match_direct_computation():
    import torch
    import torch.nn as nn
    from celebaflow.classifier import HeadLayout, log_probs, product_cell_log_probs
    from celebaflow.independence import subset_log_probs

    lay = HeadLayout({2: np.array([[0, 1], [2, 3]]), 3: np.array([[1, 4, 5]])})
    fixed = torch.randn(lay.n_logits, generator=torch.Generator().manual_seed(0))

    class Stub(nn.Module):
        def forward(self, x):
            return fixed.expand(len(x), -1)

    x1 = torch.zeros(3, 3, 64, 64, dtype=torch.uint8)
    joint, prod, single = subset_log_probs(Stub(), lay, x1, torch.zeros(3, 3, 64, 64), 0.5, (2, 3), batch=2, dev="cpu")
    s_lp, j_lp = log_probs(fixed[None], lay)
    assert joint.shape == prod.shape == (3, 4)
    assert torch.allclose(joint[0], j_lp[2][0, 1], atol=1e-5)
    assert torch.allclose(prod[0], product_cell_log_probs(s_lp, np.array([[2, 3]]))[0, 0], atol=1e-5)
    assert torch.allclose(joint.exp().sum(1), torch.ones(3), atol=1e-5)
    joint3, prod3, single3 = subset_log_probs(Stub(), lay, x1, torch.zeros(3, 3, 64, 64), 0.5, (1, 4, 5), dev="cpu")
    assert joint3.shape == (3, 8) and torch.allclose(joint3[0], j_lp[3][0, 0], atol=1e-5)
    assert torch.allclose(prod3[0], product_cell_log_probs(s_lp, np.array([[1, 4, 5]]))[0, 0], atol=1e-5)
    assert single3.shape == (3, 3, 2) and torch.allclose(single3[0], s_lp[0, [1, 4, 5]], atol=1e-5)
    # the product of a cell is the sum of the matching single log-probs (bit i = value of attribute i)
    assert torch.allclose(prod3[:, 5], single3[:, 0, 1] + single3[:, 1, 0] + single3[:, 2, 1], atol=1e-5)


def test_pick_subsets_rule_distinct_attributes():
    import pandas as pd
    from celebaflow.independence import pick_subsets
    rows = [(2, "0-1", -2.0), (2, "0-1", 0.1), (2, "0-6", 1.5), (2, "4-5", 1.0), (2, "2-3", 0.01), (2, "7-8", 0.02),
            (3, "0-1-2", 1.5), (3, "9-10-11", 1.2), (3, "12-13-14", 0.03), (3, "15-16-17", 0.5)]
    table = pd.DataFrame(rows, columns=["k", "subset", "log_lift"]).assign(n=5000)
    heads = {2: np.array([[0, 1], [0, 6], [4, 5], [2, 3], [7, 8]]),
             3: np.array([[0, 1, 2], [9, 10, 11], [12, 13, 14]])}         # 15-16-17 has no joint output
    picked = pick_subsets(table, heads, {2: (2, 1), 3: (1, 1)})
    assert picked == [((0, 1), "dependent"), ((4, 5), "dependent"), ((2, 3), "independent"),
                      ((9, 10, 11), "dependent"), ((12, 13, 14), "independent")]
    used = [a for s, _ in picked for a in s]
    assert len(used) == len(set(used))


def test_pick_by_gain_distinct_attributes():
    from celebaflow.independence import pick_by_gain
    gains = {2: (np.array([[0, 1], [2, 3], [0, 4], [5, 6]]), np.array([0.5, 0.1, 0.9, 0.3])),
             3: (np.array([[0, 7, 8], [9, 10, 11]]), np.array([0.8, 0.2]))}
    picked = pick_by_gain(gains, {2: 2, 3: 1})
    assert picked == [((0, 4), "top gain"), ((5, 6), "top gain"), ((9, 10, 11), "top gain")]


def test_pick_by_gain_skips_redundant_attributes():
    from celebaflow.independence import pick_by_gain
    gains = {2: (np.array([[0, 1], [2, 3], [4, 5]]), np.array([0.9, 0.5, 0.1]))}
    picked = pick_by_gain(gains, {2: 2}, exclusive=[{0, 1, 7}])     # 0 and 1 are redundant labels
    assert picked == [((2, 3), "top gain"), ((4, 5), "top gain")]


def test_gradient_parts_match_per_image_autograd():
    import torch
    import torch.nn as nn
    from celebaflow.classifier import HeadLayout, log_probs
    from celebaflow.independence import gradient_parts

    lay = HeadLayout({2: np.array([[0, 1], [2, 3]])})
    net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, lay.n_logits))
    torch.manual_seed(0)
    x1 = torch.randint(0, 255, (5, 3, 8, 8), dtype=torch.uint8)
    x0 = torch.randn(5, 3, 8, 8)
    cells = np.array([0, 1, 2, 3, 1])
    out = gradient_parts(net, lay, x1, x0, 0.5, (2, 3), cells, batch=2, dev="cpu")
    from celebaflow.classifier import noisy
    from celebaflow.data import to_float
    for i in range(5):
        xt = noisy(to_float(x1[i:i + 1]), 0.5, x0[i:i + 1]).requires_grad_()
        s_lp, j_lp = log_probs(net(xt), lay)
        bits = [(cells[i] >> a) & 1 for a in range(2)]
        g_single = [torch.autograd.grad(s_lp[0, a, b], xt, retain_graph=True)[0] for a, b in zip((2, 3), bits)]
        g_joint = torch.autograd.grad(j_lp[2][0, 1, cells[i]], xt)[0]
        g_prod = g_single[0] + g_single[1]
        assert np.isclose(out["norm_joint"][i], g_joint.norm().item(), rtol=1e-4)
        assert np.isclose(out["norm_prod"][i], g_prod.norm().item(), rtol=1e-4)
        assert np.isclose(out["norm_diff"][i], (g_joint - g_prod).norm().item(), rtol=1e-4)
        assert np.allclose(out["norm_single"][i], [g.norm().item() for g in g_single], rtol=1e-4)
        cos = (g_joint * g_prod).sum() / (g_joint.norm() * g_prod.norm())
        assert np.isclose(out["cos"][i], cos.item(), atol=1e-5)


def test_pick_by_lift_random_and_rule_based():
    import pandas as pd
    from celebaflow.independence import pick_by_lift
    rows = [(2, "0-1", 3, 2.0), (2, "2-3", 0, 1.0), (2, "4-5", 1, -1.5), (2, "6-7", 2, 0.01), (2, "8-9", 0, 0.3),
            (2, "10-11", 3, -0.01), (2, "12-13", 1, 0.8)]
    table = pd.DataFrame(rows, columns=["k", "subset", "cell", "log_lift"]).assign(n=5000)
    heads = {2: np.array([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11], [12, 13]])}
    picked = pick_by_lift(table, heads, sizes=(2,), seed=0)
    kinds = {kind: (s, c) for s, c, kind, _ in picked}
    assert kinds["co-occur more than chance"][0] in [(0, 1), (2, 3), (12, 13)]
    assert kinds["co-occur less than chance"] == ((4, 5), 1)
    assert kinds["independent"][0] in [(6, 7), (10, 11)]
    assert picked == pick_by_lift(table, heads, sizes=(2,), seed=0)
