import numpy as np
import torch

from celebaflow import judge
from celebaflow.judge import cell_metrics, cells_of, load_judge, passes_gate, product_rule, select_judge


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


def test_cell_metrics_false_ab_rate_and_confusion():
    true = np.array([0, 0, 0, 0, 1, 1, 2, 3])
    pred = np.array([0, 0, 3, 0, 3, 1, 2, 3])
    m = cell_metrics(pred, true)
    assert m["false_ab_rate"] == [0.25, 0.5, 0.0]
    assert m["confusion"] == [[3, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]]


def _m(balanced_acc, ab_recall, false_ab_rate, ab_precision=0.05):
    return {"balanced_acc": balanced_acc, "ab_recall": ab_recall, "ab_precision": ab_precision,
            "false_ab_rate": false_ab_rate}


def test_select_judge_rejects_high_false_ab_rate_despite_precision():
    precise_but_leaky = _m(0.95, 0.90, [0.0, 0.15, 0.0], ab_precision=0.99)
    assert select_judge({"b": precise_but_leaky}) is None


def test_select_judge_accepts_low_precision_when_rates_ok():
    ok = _m(0.80, 0.85, [0.10, 0.05, 0.0], ab_precision=0.04)
    low_recall = _m(0.95, 0.79, [0.0, 0.0, 0.0])
    assert select_judge({"a": ok, "b": low_recall}) == "a"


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


def test_label_noise_grid_writes_png(tmp_path):
    from celebaflow.judge import label_noise_grid
    imgs = np.random.default_rng(0).integers(0, 255, (100, 3, 64, 64), dtype=np.uint8)
    label_noise_grid(imgs, tmp_path / "g.png", "x ({shown} shown / {total} total)")
    assert (tmp_path / "g.png").stat().st_size > 0


def _fake_world(monkeypatch, tmp_path, good_ab_recall):
    """40 images, cell = id % 4. Stub judges 'good' (misses some AB) and 'bad' (always cell 0); others are missing."""
    from celebaflow import judge as J
    monkeypatch.setattr(J, "JUDGES", tmp_path / "judges")
    (tmp_path / "judges").mkdir()
    cells = np.arange(40) % 4
    imgs = np.zeros((40, 3, 64, 64), np.uint8)
    imgs[:, 0, 0, 0] = np.arange(40)
    monkeypatch.setattr(J, "load_split", lambda split: (imgs, cells))
    monkeypatch.setattr(J, "celeba_aug_attr_probs",
                        lambda x: (np.isin(cells, [1, 3]) * 0.8 + 0.1, np.isin(cells, [2, 3]) * 0.8 + 0.1))

    n_ab_missed = round(10 * (1 - good_ab_recall))

    def good(x):
        ids = np.asarray(x)[:, 0, 0, 0]
        pred = ids % 4
        pred[(pred == 3) & (ids // 4 < n_ab_missed)] = 0
        return np.eye(4)[pred]

    judges = {"good": J.Judge(good), "bad": J.Judge(lambda x: np.eye(4)[np.zeros(len(x), int)])}
    for name in judges:
        (tmp_path / "judges" / name).mkdir()
        (tmp_path / "judges" / name / "kind.txt").write_text("stub")
    monkeypatch.setattr(J, "load_judge", lambda name: judges[name])
    return J


def test_run_select_writes_files_and_skips_missing(monkeypatch, tmp_path, capsys):
    import json
    J = _fake_world(monkeypatch, tmp_path, good_ab_recall=0.9)
    # prior_rule is fitted by run_select; stub its loader result as a perfect judge
    judges_loaded = J.load_judge
    perfect = J.Judge(lambda x: np.eye(4)[np.asarray(x)[:, 0, 0, 0] % 4])
    monkeypatch.setattr(J, "load_judge", lambda name: perfect if name == "prior_rule" else judges_loaded(name))
    J.run_select(candidates=("prior_rule", "good", "bad", "fourway"), fig_dir=tmp_path / "figs")
    out = capsys.readouterr().out
    sel = json.loads((tmp_path / "judges" / "selection.json").read_text())
    assert sel["selected"] == "prior_rule"
    assert set(sel["val"]) == set(sel["test"]) == {"prior_rule", "good", "bad"}
    assert (tmp_path / "judges" / "selected.txt").read_text().strip() == "prior_rule"
    assert (tmp_path / "judges" / "prior_rule" / "prior.npy").exists()
    assert "skipping fourway" in out
    assert "train 1.000" in out


def test_run_select_none_when_no_candidate_passes(monkeypatch, tmp_path):
    import json
    J = _fake_world(monkeypatch, tmp_path, good_ab_recall=0.5)
    J.run_select(candidates=("good", "bad"), fig_dir=tmp_path / "figs")
    assert json.loads((tmp_path / "judges" / "selection.json").read_text())["selected"] is None
    assert not (tmp_path / "judges" / "selected.txt").exists()
    assert not (tmp_path / "figs").exists()


def test_run_select_draws_both_grids(monkeypatch, tmp_path):
    J = _fake_world(monkeypatch, tmp_path, good_ab_recall=0.9)
    J.run_select(candidates=("good",), fig_dir=tmp_path / "figs")
    assert (tmp_path / "judges" / "selected.txt").read_text().strip() == "good"
    assert (tmp_path / "figs" / "judge_rejected_val_ab.png").exists()
    assert (tmp_path / "figs" / "judge_false_ab_val.png").exists()


def test_select_judge_limits_are_inclusive():
    assert select_judge({"a": _m(0.7, 0.80, [0.10, 0.10, 0.10])}) == "a"


def test_select_judge_checks_every_non_ab_cell():
    assert select_judge({"a": _m(0.9, 0.9, [0.11, 0.0, 0.0])}) is None
    assert select_judge({"a": _m(0.9, 0.9, [0.0, 0.11, 0.0])}) is None
    assert select_judge({"a": _m(0.9, 0.9, [0.0, 0.0, 0.11])}) is None


def test_passes_gate():
    assert passes_gate({"ab_recall": 0.85, "balanced_acc": 0.85})
    assert not passes_gate({"ab_recall": 0.849, "balanced_acc": 0.95})
    assert not passes_gate({"ab_recall": 0.95, "balanced_acc": 0.849})


def test_load_judge_accepts_folder(tmp_path, monkeypatch):
    W, b = np.zeros((3, 4), np.float32), np.zeros(4, np.float32)
    torch.save({"W": W, "b": b}, tmp_path / "probe.pt")
    (tmp_path / "kind.txt").write_text("clip_probe\n")
    monkeypatch.setattr(judge, "load_clip_judge", lambda fn: fn)
    probs = load_judge(str(tmp_path))(np.ones((2, 3), np.float32))
    assert probs.shape == (2, 4) and np.allclose(probs, 0.25)
