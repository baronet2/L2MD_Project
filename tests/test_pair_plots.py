import json

import numpy as np
import pandas as pd

from celebaflow import pair_plots
from celebaflow.pair_sets import base_pair
from celebaflow.guidance_mix import FINE_LAMS

LAMS = np.array(FINE_LAMS)


def cells_row(model, pair, w, method, lam, noise, kid):
    return {"model": model, "condition": pair, "rep": 0, "method": method, "lam": lam, "w": w, "noise": noise, "n": 10,
            "kid": kid, "kid_se": 0.001, "hit": 0.5, "hit_real": 0.5, "nn_ratio": 1.0}


def build_tree(root, pairs, ws):
    for pair in pairs:
        (root / "moments").mkdir(parents=True, exist_ok=True)
        json.dump({"lambda_star": 0.6 + 0.1 * pairs.index(pair), "se_jack": 0.05, "lambda_star_sens": 0.7,
                   "var_J_sum": 3.0, "var_P_sum": 2.0, "cov_sum": 1.0, "b2_sum": -0.5 if "m100" in pair else 0.5,
                   "b2_clipped": 0.0 if "m100" in pair else 0.5,
                   "lambda_star_t": [0.8] * 20}, open(root / "moments" / f"{pair}.json", "w"))
        if not (root / "judges" / base_pair(pair)).exists():
            (root / "judges" / base_pair(pair)).mkdir(parents=True)
            json.dump({"ab_recall": 0.9, "balanced_acc": 0.9, "train_ab_rate": 0.1, "passes_gate": True},
                      open(root / "judges" / base_pair(pair) / "val_metrics.json", "w"))
        for r in range(3):
            model = f"{pair}_r{r}"
            for w in ws:
                out = root / "eval" / model / f"w{w}"
                (out / "samples").mkdir(parents=True)
                rows = [cells_row(model, pair, w, f"lam{lam:g}", lam, "test", (lam - 0.8) ** 2 + 0.01 * r) for lam in LAMS]
                rows += [cells_row(model, pair, w, m, 0.7, "test", 0.1) for m in ("theory_const", "theory_sched")]
                pd.DataFrame(rows).to_csv(out / "cells.csv", index=False)
                for method in pair_plots.SAMPLE_METHODS:
                    np.save(out / "samples" / f"{method}_w{w}_test.npy", np.zeros((8, 64, 64, 3), np.uint8))


def test_outputs_written(tmp_path, monkeypatch):
    monkeypatch.setattr(pair_plots, "WS", [1, 2])
    root, fig = tmp_path / "root", tmp_path / "fig"
    build_tree(root, ["black_smile", "bangs_smile"], [1, 2])
    pair_plots.main(["--eval_root", str(root / "eval"), "--moments", str(root / "moments"),
                     "--judges", str(root / "judges"), "--fig_dir", str(fig), "--samples_dir", str(fig / "samples")])
    names = {p.name for p in fig.iterdir()}
    expected = {"kid_hit_grid.csv", "moments.csv", "summary.json", "lambda_star_t.png",
                "kid_vs_lambda_black_smile.png", "hit_vs_lambda_bangs_smile.png"}
    assert expected <= names and not any(n.startswith("samples_") for n in names)
    assert {"samples_black_smile_r0.png", "samples_bangs_smile_r2.png"} <= {p.name for p in (fig / "samples").iterdir()}
    assert not {"best_lambda.csv", "within_model.csv", "tests.json", "best_vs_predicted.png"} & names
    summary = json.load(open(fig / "summary.json"))
    assert "bangs_blond" in summary["exclusions"]["no_cells"]
    assert summary["n_models_per_pair"] == {"bangs_smile": 3, "black_smile": 3}
    grid = pd.read_csv(fig / "kid_hit_grid.csv")
    assert set(grid.method) == set(pair_plots.SAMPLE_METHODS) and (grid.n_replicates == 3).all()
    moments = pd.read_csv(fig / "moments.csv")
    assert list(moments.columns) == ["pair", "condition", "m", "log_lift", "lambda_star", "se_jack", "lambda_star_sens",
                                     "b2_sum", "b2_clipped", "var_J_minus_cov", "var_P_minus_cov", "ab_recall", "balanced_acc",
                                     "train_ab_rate", "passes_gate"]
    assert moments.passes_gate.all() and len(moments) == 2


def test_default_paths():
    args = pair_plots.parse_args([])
    assert all("mix_pairs" in str(p) for p in (args.eval_root, args.moments, args.judges, args.fig_dir))


def run_main(tmp_path, monkeypatch, pairs):
    monkeypatch.setattr(pair_plots, "WS", [1, 2])
    root, fig = tmp_path / "root", tmp_path / "fig"
    build_tree(root, pairs, [1, 2])
    pair_plots.main(["--eval_root", str(root / "eval"), "--moments", str(root / "moments"),
                     "--judges", str(root / "judges"), "--fig_dir", str(fig), "--samples_dir", str(fig / "samples")])
    return root, fig, json.load(open(fig / "summary.json"))


def test_spare_replaces_missing_main_pair(tmp_path, monkeypatch):
    _, fig, tests = run_main(tmp_path, monkeypatch, ["bangs_smile", "smile_straight"])
    assert tests["spares_used"] == ["smile_straight"]
    assert "black_smile" in tests["exclusions"]["no_cells"]
    assert set(pd.read_csv(fig / "kid_hit_grid.csv").pair) == {"bangs_smile", "smile_straight"}


def test_spare_ignored_when_main_judge_passed(tmp_path, monkeypatch):
    _, fig, tests = run_main(tmp_path, monkeypatch, ["black_smile", "smile_straight"])
    assert tests["spares_used"] == [] and tests["exclusions"]["spare_unused"] == ["smile_straight"]
    assert set(pd.read_csv(fig / "kid_hit_grid.csv").pair) == {"black_smile"}


def test_spare_used_when_main_judge_failed(tmp_path, monkeypatch):
    root = tmp_path / "root"
    build_tree(root, ["black_smile", "smile_straight"], [1, 2])
    json.dump({"passes_gate": False}, open(root / "judges" / "black_smile" / "val_metrics.json", "w"))
    pairs, used, excl = pair_plots.choose_pairs({"black_smile", "smile_straight"}, pair_plots.judge_results(root / "judges"))
    assert (pairs, used, excl["judge_failed"]) == (["smile_straight"], ["smile_straight"], ["black_smile"])


def test_failed_main_judge_without_spare_cells_is_excluded(tmp_path, monkeypatch):
    root, fig = tmp_path / "root", tmp_path / "fig"
    build_tree(root, ["black_smile", "bangs_smile"], [1, 2])
    json.dump({"passes_gate": False}, open(root / "judges" / "black_smile" / "val_metrics.json", "w"))
    monkeypatch.setattr(pair_plots, "WS", [1, 2])
    pair_plots.main(["--eval_root", str(root / "eval"), "--moments", str(root / "moments"),
                     "--judges", str(root / "judges"), "--fig_dir", str(fig), "--samples_dir", str(fig / "samples")])
    tests = json.load(open(fig / "summary.json"))
    assert tests["exclusions"]["judge_failed"] == ["black_smile"]
    assert set(pd.read_csv(fig / "kid_hit_grid.csv").pair) == {"bangs_smile"}


def test_failed_spare_judge_and_missing_judge_and_no_cells_after_replacement():
    judges = {"black_smile": {"passes_gate": False}, "smile_straight": {"passes_gate": False}}
    have = {"black_smile", "smile_straight", "bangs_smile"}
    pairs, used, excl = pair_plots.choose_pairs(have, judges)
    assert pairs == [] and used == []
    assert excl["judge_failed"] == ["black_smile", "smile_straight"] and excl["judge_missing"] == ["bangs_smile"]


def test_replaced_main_pair_not_in_no_cells(tmp_path, monkeypatch):
    root, fig = tmp_path / "root", tmp_path / "fig"
    build_tree(root, ["black_smile", "smile_straight"], [1, 2])
    json.dump({"passes_gate": False}, open(root / "judges" / "black_smile" / "val_metrics.json", "w"))
    monkeypatch.setattr(pair_plots, "WS", [1, 2])
    pair_plots.main(["--eval_root", str(root / "eval"), "--moments", str(root / "moments"),
                     "--judges", str(root / "judges"), "--fig_dir", str(fig), "--samples_dir", str(fig / "samples")])
    assert "black_smile" not in json.load(open(fig / "summary.json"))["exclusions"]["no_cells"]


def test_variant_condition_analysed_with_base_judge(tmp_path, monkeypatch):
    _, fig, summary = run_main(tmp_path, monkeypatch, ["black_smile", "black_smile_m100"])
    names = {p.name for p in fig.iterdir()}
    assert {"kid_vs_lambda_black_smile_m100.png", "hit_vs_lambda_black_smile.png",
            "lambda_star_by_m.png"} <= names
    grid = pd.read_csv(fig / "kid_hit_grid.csv")
    assert set(grid.condition) == {"black_smile", "black_smile_m100"} and set(grid.pair) == {"black_smile"}
    assert set(grid.groupby("condition").m.first()) == {500, 100}
    moments = pd.read_csv(fig / "moments.csv").set_index("condition")
    assert moments.loc["black_smile_m100", "var_J_minus_cov"] == 2.0 and moments.loc["black_smile_m100", "var_P_minus_cov"] == 1.0
    assert moments.loc["black_smile_m100", "passes_gate"] and moments.loc["black_smile_m100", "m"] == 100
    assert summary["n_models_per_pair"] == {"black_smile": 3, "black_smile_m100": 3}


def test_variant_dropped_when_base_judge_failed(tmp_path, monkeypatch):
    root, fig = tmp_path / "root", tmp_path / "fig"
    build_tree(root, ["black_smile", "bangs_smile", "bangs_smile_m100"], [1, 2])
    json.dump({"passes_gate": False}, open(root / "judges" / "bangs_smile" / "val_metrics.json", "w"))
    monkeypatch.setattr(pair_plots, "WS", [1, 2])
    pair_plots.main(["--eval_root", str(root / "eval"), "--moments", str(root / "moments"),
                     "--judges", str(root / "judges"), "--fig_dir", str(fig), "--samples_dir", str(fig / "samples")])
    assert set(pd.read_csv(fig / "kid_hit_grid.csv").condition) == {"black_smile"}


def test_negative_b2_reported_unclipped_and_clipped(tmp_path, monkeypatch):
    _, fig, _ = run_main(tmp_path, monkeypatch, ["black_smile", "black_smile_m100"])
    moments = pd.read_csv(fig / "moments.csv").set_index("condition")
    assert (moments.loc["black_smile_m100", "b2_sum"], moments.loc["black_smile_m100", "b2_clipped"]) == (-0.5, 0.0)
    assert (moments.loc["black_smile", "b2_sum"], moments.loc["black_smile", "b2_clipped"]) == (0.5, 0.5)
