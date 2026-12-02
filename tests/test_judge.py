import numpy as np

from celebaflow.judge import cell_metrics, cells_of, product_rule, select_judge


def test_cells_of_uses_blond_and_male_columns():
    a = np.zeros((4, 40), bool); a[1, 9] = a[2, 20] = True; a[3, [9, 20]] = True
    assert cells_of(a).tolist() == [0, 1, 2, 3]


def test_cell_metrics_perfect_and_ab_miss():
    t = np.array([0, 1, 2, 3, 3])
    assert cell_metrics(t, t)["balanced_acc"] == 1.0
    m = cell_metrics(np.array([0, 1, 2, 3, 2]), t)
    assert m["ab_recall"] == 0.5 and m["ab_precision"] == 1.0


def test_product_rule_prior_recovers_rare_cell():
    # p_blond 0.3 on a man: the flat prior says "male only", an AB prior of e^2 says AB
    pb, pm = np.array([0.3]), np.array([0.95])
    assert product_rule(pb, pm, np.ones(4))[0] == 2
    assert product_rule(pb, pm, np.array([1, 1, 1, np.e ** 2]))[0] == 3


def test_select_judge_requires_both_thresholds():
    ok = {"balanced_acc": 0.80, "ab_recall": 0.85, "ab_precision": 0.82}
    better_but_fails = {"balanced_acc": 0.95, "ab_recall": 0.79, "ab_precision": 0.99}
    assert select_judge({"a": ok, "b": better_but_fails}) == "a"
    assert select_judge({"b": better_but_fails}) is None


def test_fit_prior_boosts_rare_cell():
    from celebaflow.judge import fit_prior
    rng = np.random.default_rng(0)
    pm = np.full(200, 0.95)
    true = np.where(np.arange(200) < 20, 3, 2)
    pb = np.where(true == 3, 0.3, 0.02) + rng.uniform(0, 0.01, 200)
    prior = fit_prior(pb, pm, true)
    assert prior[0] == 1 and prior[3] > prior[2]
    assert (product_rule(pb, pm, prior) == 3).sum() > 0
