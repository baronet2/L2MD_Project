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


def test_train_fourway_learns_separable_toy(tmp_path, monkeypatch):
    import torch
    import torch.nn as nn

    from celebaflow import judge

    monkeypatch.setattr(judge, "make_classifier", lambda n: nn.Sequential(
        nn.Conv2d(3, 8, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, n)))
    colours = torch.tensor([[200, 20, 20], [20, 200, 20], [20, 20, 200], [200, 200, 20]], dtype=torch.uint8)

    def make(n_per_cell):
        cells = np.repeat(np.arange(4), n_per_cell)
        return colours[torch.as_tensor(cells)][:, :, None, None].expand(-1, -1, 64, 64).contiguous(), cells

    x_tr, c_tr = make(40)
    x_va, c_va = make(10)
    best = judge.train_fourway(x_tr, c_tr, x_va, c_va, tmp_path, steps=200, batch=32, lr=1e-2, val_every=50)
    assert best["balanced_acc"] > 0.9
    assert (tmp_path / "net.pt").exists() and (tmp_path / "val_metrics.json").exists()
    assert (tmp_path / "kind.txt").read_text().strip() == "fourway"
    monkeypatch.setattr(judge, "JUDGES", tmp_path.parent)
    probs = judge.load_judge(tmp_path.name)(x_va)
    assert probs.shape == (40, 4) and np.allclose(probs.sum(1), 1, atol=1e-4)
    assert (probs.argmax(1) == c_va).mean() > 0.9


def _clusters(seed, n_per=100, d=16):
    rng = np.random.default_rng(seed)
    means = 3 * np.eye(d)[:4]
    cells = np.repeat(np.arange(4), n_per)
    return means[cells] + rng.normal(0, 0.5, (4 * n_per, d)), cells, means


def test_fit_probe_separable():
    from celebaflow.judge import fit_probe, probe_probs
    f_tr, c_tr, _ = _clusters(seed=0)
    f_va, c_va, _ = _clusters(seed=1)
    W, b, C = fit_probe(f_tr, c_tr, f_va, c_va)
    assert cell_metrics(probe_probs(f_va, W, b).argmax(1), c_va)["balanced_acc"] > 0.95


def test_zero_shot_argmax():
    from celebaflow.judge import zero_shot
    f, cells, means = _clusters(seed=0)
    probs = zero_shot(f, means / np.linalg.norm(means, axis=1, keepdims=True))
    assert (probs.argmax(1) == cells).all() and np.allclose(probs.sum(1), 1, atol=1e-5)
