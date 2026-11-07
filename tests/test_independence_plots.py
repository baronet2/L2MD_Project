import numpy as np
import pandas as pd
import torch

from celebaflow import independence_plots as P

TS = [0.2, 0.6, 1.0]


def by_group(seed):
    rng = np.random.default_rng(seed)
    rows = [{"name": f"g{k}{i}", "k": k, "t": t, "n_test": 50, "mean_gap_pos": rng.normal(),
             "abs_gap_pos": abs(rng.normal()), "mean_gap_all": 0.0} for k in (2, 3, 4) for i in range(5) for t in TS]
    return pd.DataFrame(rows)


def by_subset(seed):
    rng = np.random.default_rng(seed)
    rows = [{"k": k, "subset": f"{i}-{i + 1}", "t": t, "nll_diff": rng.normal(), "nll_diff_lo": rng.normal() - 1,
             "nll_diff_hi": rng.normal() + 1} for k in (2, 3, 4) for i in range(5) for t in TS]
    return pd.DataFrame(rows)


LABELS = pd.DataFrame({"name": [f"g{k}{i}" for k in (2, 3, 4) for i in range(5)], "k": np.repeat([2, 3, 4], 5),
                       "log_lift": np.linspace(-2, 2, 15), "log_lift_se": 0.1})


def written(path):
    return path.exists() and path.stat().st_size > 1000


def test_gaussian_variance(tmp_path):
    P.plot_gaussian_variance(pd.DataFrame({"w": [1, 2], "simulated": [0.25, 0.0624]}), 1.0, tmp_path / "f.png")
    assert written(tmp_path / "f.png")


def test_label_lift(tmp_path):
    P.plot_label_lift(LABELS, tmp_path / "f.png")
    assert written(tmp_path / "f.png")


def test_gap_vs_t_with_and_without_control(tmp_path):
    P.plot_gap_vs_t(by_group(0), by_group(1), tmp_path / "a.png")
    P.plot_gap_vs_t(by_group(0), None, tmp_path / "b.png")
    assert written(tmp_path / "a.png") and written(tmp_path / "b.png")


def test_joint_wins_vs_t(tmp_path):
    P.plot_joint_wins_vs_t(by_subset(0), by_subset(1), tmp_path / "f.png")
    assert written(tmp_path / "f.png")


def test_lift_vs_gap(tmp_path):
    P.plot_lift_vs_gap(LABELS, by_group(0), tmp_path / "f.png")
    assert written(tmp_path / "f.png")


def test_score_error_vs_t(tmp_path):
    err = pd.DataFrame({"name": ["a", "a", "a", "b", "b", "b"], "k": 2, "t": TS * 2,
                        "relative_error": [0.9, 0.5, 0.2, 0.8, 0.4, 0.1]})
    P.plot_score_error_vs_t(err, tmp_path / "f.png")
    assert written(tmp_path / "f.png")


def test_noise_levels(tmp_path):
    imgs = torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8)
    P.plot_noise_levels(imgs, TS, torch.randn(4, 3, 64, 64), tmp_path / "f.png")
    assert written(tmp_path / "f.png")


def test_classifier_performance(tmp_path):
    k = {"joint_acc": 0.7, "product_acc": 0.69, "majority_acc": 0.5}
    acc = {f"t{t:.1f}_sample1000": {"step": 100, "single_acc": 0.8 + 0.1 * t, "single_balanced_acc": 0.6 + 0.2 * t,
                                    "single_majority_acc": 0.8, "k2": k, "k3": k, "k4": k} for t in TS}
    P.plot_classifier_performance(acc, tmp_path / "f.png")
    assert written(tmp_path / "f.png")


def pair_probs(seed, n=50):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(len(TS), 2, n, 4))
    lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    return {"joint": lp, "prod": lp + rng.normal(0, 0.1, lp.shape), "ts": np.array(TS), "pairs": np.array([[0, 1], [2, 3]])}


def test_pair_figures(tmp_path):
    names = [f"attr{i}" for i in range(40)]
    x1 = torch.randint(0, 255, (50, 3, 64, 64), dtype=torch.uint8)
    attrs = torch.zeros(50, 40, dtype=torch.bool)
    attrs[:10, :4] = True
    P.plot_pair_examples(pair_probs(0), x1, attrs, torch.randn(50, 3, 64, 64), names, tmp_path / "ex.png")
    P.plot_pair_scatter(pair_probs(0), pair_probs(1), names, 1, tmp_path / "sc.png")
    assert written(tmp_path / "ex.png") and written(tmp_path / "sc.png")
