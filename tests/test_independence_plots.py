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


def subset_probs(n=40):
    rng = np.random.default_rng(0)
    d = {"ts": np.array(TS), "subsets": np.array([f"{i}-{i + 1}" for i in range(9)] + ["1-2-3-4"]),
         "kinds": np.array(["dependent"] * 6 + ["independent"] * 4)}
    for j, s in enumerate(d["subsets"]):
        k = len(s.split("-"))
        logits = rng.normal(size=(len(TS), n, 2 ** k))
        lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        d[f"joint_{j}"], d[f"prod_{j}"] = lp, lp + rng.normal(0, 0.2, lp.shape)
        d[f"cell_{j}"] = rng.integers(0, 2 ** k, n)
    return d


def test_subset_figures(tmp_path):
    names = [f"attr{i}" for i in range(40)]
    d = subset_probs()
    P.plot_subset_accuracy(d, names, tmp_path / "acc.png")
    P.plot_subset_curves(d, torch.randint(0, 255, (40, 3, 64, 64), dtype=torch.uint8), torch.randn(40, 3, 64, 64),
                         names, tmp_path / "curves.png")
    P.plot_subset_examples(d, torch.randint(0, 255, (40, 3, 64, 64), dtype=torch.uint8), torch.randn(40, 3, 64, 64),
                           names, tmp_path / "strong.png", strongest=True)
    P.plot_subset_examples(d, torch.randint(0, 255, (40, 3, 64, 64), dtype=torch.uint8), torch.randn(40, 3, 64, 64),
                           names, tmp_path / "ex.png")
    acc = {f"t{t:.1f}_sample1000": {f"k{k}": {"joint_acc": 0.7, "product_acc": 0.69} for k in (2, 3, 4)} for t in TS}
    P.plot_joint_vs_product_aggregate(acc, by_subset(0).assign(nll_joint=1.0, nll_prod=1.1), tmp_path / "agg.png")
    assert all(written(tmp_path / f) for f in ("acc.png", "ex.png", "agg.png", "strong.png", "curves.png"))


def example_data(n=30):
    rng = np.random.default_rng(0)
    d = {"runs": np.array(["real", "control"]), "ts": np.array([0.2, 1.0]), "subsets": np.array(["0-1", "2-3-4"])}
    for j, s in enumerate(d["subsets"]):
        k = len(s.split("-"))
        lj = rng.normal(size=(2, 2, n, 2 ** k))
        d[f"joint_{j}"] = lj - np.log(np.exp(lj).sum(-1, keepdims=True))
        ls = rng.normal(size=(2, 2, n, k, 2))
        d[f"single_{j}"] = ls - np.log(np.exp(ls).sum(-1, keepdims=True))
        d[f"prod_{j}"] = np.zeros((2, 2, n, 2 ** k))
        d[f"cell_{j}"] = rng.integers(0, 2 ** k, n)
    return d


def test_example_log_prob_figures(tmp_path):
    names = [f"attr{i}" for i in range(40)]
    x1, x0 = torch.randint(0, 255, (30, 3, 64, 64), dtype=torch.uint8), torch.randn(30, 3, 64, 64)
    P.plot_clean_dependence(example_data(), x1, names, tmp_path / "a.png")
    d = example_data()
    d["kinds"], d["lifts"] = np.array(["co-occur more than chance", "independent"]), np.array([1.0, 0.0])
    d["group_cells"] = np.array([d["cell_0"][0], d["cell_1"][0]])
    for j in (0, 1):
        idx = np.nonzero(d[f"cell_{j}"] == d["group_cells"][j])[0]
        k = d[f"single_{j}"].shape[-2]
        d[f"grad_index_{j}"] = idx
        d[f"grad_norm_single_{j}"] = np.random.rand(2, len(idx), k)
        for key in ("prod", "joint", "diff"):
            d[f"grad_norm_{key}_{j}"] = np.random.rand(2, len(idx))
        d[f"grad_cos_{j}"] = np.random.rand(2, len(idx))
    P.plot_example_rows(d, x1, x0, names, tmp_path / "b.png", mode="logp")
    P.plot_example_rows(d, x1, x0, names, tmp_path / "c.png", mode="grad")
    g = pd.DataFrame([{"run": r, "t": t, "kind": kd, "rel_error_median": np.random.rand(), "cos_mean": np.random.rand()}
                      for r in ("real", "ci") for t in (0.2, 1.0) for kd in ("independent", "co-occur more than chance")
                      for _ in range(3)])
    P.plot_gradient_groups(g, tmp_path / "g.png")
    assert written(tmp_path / "c.png") and written(tmp_path / "g.png")
    assert written(tmp_path / "a.png") and written(tmp_path / "b.png")


def test_true_log_probs_sum():
    from celebaflow.independence_plots import true_log_probs
    d = example_data()
    singles, prod, joint = true_log_probs(d, 1, 0, 1, 5)
    cell = d["cell_1"][5]
    expect = [d["single_1"][0, 1, 5, a, (cell >> a) & 1] for a in range(3)]
    assert np.allclose(singles, expect) and np.isclose(prod, sum(expect))
    assert np.isclose(joint, d["joint_1"][0, 1, 5, cell])


def test_lift_vs_gap_by_t(tmp_path):
    P.plot_lift_vs_gap_by_t(LABELS, by_group(0), by_group(1), tmp_path / "l.png")
    assert written(tmp_path / "l.png")
