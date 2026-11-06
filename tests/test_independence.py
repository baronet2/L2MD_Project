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
