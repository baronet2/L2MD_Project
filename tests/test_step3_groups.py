import numpy as np
import pandas as pd
import pytest

from celebaflow.independence import label_table
from celebaflow.step3_groups import count_groups, select_groups

ATTRS = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 0, 1]], bool)


def test_count_groups_matches_label_table():
    table = label_table(ATTRS, ["A", "B", "C"], max_k=3, min_count=1)
    assert (count_groups(ATTRS, table) == table.n.to_numpy()).all()
    other = ATTRS[[0, 0, 3]]
    counts = dict(zip(table.name, count_groups(other, table)))
    assert counts["A=1|B=1"] == 2 and counts["A=0|C=1"] == 1 and counts["A=1|B=0"] == 0


def synthetic(n_each=6):
    """For each k, n_each dependent-looking, n_each independent-looking and n_each failing groups."""
    rows, real, control = [], [], []
    for k in (2, 3, 4):
        for i in range(3 * n_each):
            kind = ("dep", "ind", "bad")[i // n_each]
            name = f"k{k}_{kind}{i}"
            lift = {"dep": 1.0, "ind": 0.05, "bad": 0.3}[kind]
            rows.append({"name": name, "k": k, "subset": f"{k}-{i}", "cell": 0, "n": 5000, "p_joint": 0.1, "n_valtest": 800,
                         "log_lift": lift if i % 2 else -lift})
            gap_r, gap_c = {"dep": (0.5, 0.1), "ind": (0.05, 0.1), "bad": (0.1, 0.1)}[kind]
            real += [{"name": name, "t": 1.0, "mean_gap_pos": -gap_r}, {"name": name, "t": 0.2, "mean_gap_pos": 9.0}]
            control.append({"name": name, "t": 1.0, "mean_gap_pos": gap_c})
    return pd.DataFrame(rows), pd.DataFrame(real), pd.DataFrame(control)


def test_select_groups_rule():
    table, real, control = synthetic()
    g = select_groups(table, real, control, n_per_k=4, seed=0)
    assert len(g) == 12 and g.subset.is_unique
    for k in (2, 3, 4):
        assert (g[g.k == k].kind.value_counts() == 2).all()
    dep, ind = g[g.kind == "dependent"], g[g.kind == "independent"]
    assert (dep.log_lift.abs() >= np.log(2)).all() and (dep.gap_real > 2 * dep.gap_control).all()
    assert (ind.log_lift.abs() < 0.1).all() and (ind.gap_real <= ind.gap_control).all()


def test_select_groups_count_thresholds_and_seed():
    table, real, control = synthetic()
    table.loc[table.name == "k2_dep1", "n"] = 999
    table.loc[table.name == "k2_dep3", "n_valtest"] = 299
    a = select_groups(table, real, control, seed=1)
    assert not a.name.isin(["k2_dep1", "k2_dep3"]).any()
    assert a.name.tolist() == select_groups(table, real, control, seed=1).name.tolist()


def test_select_groups_too_few_raises():
    table, real, control = synthetic(n_each=1)
    with pytest.raises(ValueError):
        select_groups(table, real, control, n_per_k=4)


@pytest.mark.parametrize("kept", [(6, 7), (8, 11), (10, 11)])
def test_select_groups_skips_common_groups(kept):
    table, real, control = synthetic()
    common = table.name.isin([f"k3_ind{i}" for i in range(6, 12) if i not in kept])
    table.loc[common, "p_joint"] = 0.26
    g = select_groups(table, real, control, seed=0)
    assert set(g[(g.k == 3) & (g.kind == "independent")].name) == {f"k3_ind{i}" for i in kept}
