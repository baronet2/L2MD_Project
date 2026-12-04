import json

import numpy as np
import pandas as pd
import pytest

from celebaflow import pair_plots
from celebaflow.guidance_mix import FINE_LAMS
from celebaflow.pair_plots import best_lambda_fine, primary_and_secondary, within_model

LAMS = np.array(FINE_LAMS)


def test_best_lambda_fine_interior():
    best, censored = best_lambda_fine(LAMS, (LAMS - 0.8) ** 2 + 0.01)
    assert best == pytest.approx(0.8, abs=1e-6)
    assert not censored


def test_best_lambda_fine_edge():
    assert best_lambda_fine(LAMS, (LAMS - 3.0) ** 2) == (2.0, True)
    assert best_lambda_fine(LAMS, LAMS + 1) == (0.0, True)


def test_primary_ties_at_edge():
    pairs = list("abcdef")
    best = pd.DataFrame({"pair": pairs, "w": 1, "best_lambda": [0.5, 0.8, 1.2, 1.5, 2.0, 2.0]})
    moments = {p: {"lambda_star": v, "lambda_star_sens": v} for p, v in zip(pairs, [0.6, 0.7, 0.9, 1.0, 1.1, 1.2])}
    out = primary_and_secondary(best, moments)["primary"]
    assert np.isfinite(out["rho"]) and out["n"] == 6
    # 6 pairs: the exact p is a multiple of 1/720 (a tie only enlarges the set of orderings that match)
    assert out["p"] * 720 == pytest.approx(round(out["p"] * 720))
    assert 0 < out["p"] < 0.05


def cells_row(model, pair, w, method, lam, noise, kid):
    return {"model": model, "condition": pair, "rep": 0, "method": method, "lam": lam, "w": w, "noise": noise, "n": 10,
            "kid": kid, "kid_se": 0.001, "hit": 0.5, "hit_real": 0.5, "nn_ratio": 1.0}


def test_within_model_counts():
    rows = []
    for r in range(5):
        for lam in LAMS:
            rows.append(cells_row(f"p_r{r}", "p", 1, f"lam{lam:g}", lam, "tune", (lam - 0.75) ** 2))
            test_best = 1.0 if r == 0 else 0.75
            rows.append(cells_row(f"p_r{r}", "p", 1, f"lam{lam:g}", lam, "test", (lam - test_best) ** 2))
    out = within_model(pd.DataFrame(rows)).iloc[0]
    assert (out.n_models, out.beats_joint, out.beats_product) == (5, 4, 5)


def build_tree(root, pairs, ws):
    for pair in pairs:
        (root / "moments").mkdir(parents=True, exist_ok=True)
        json.dump({"lambda_star": 0.6 + 0.1 * pairs.index(pair), "se_jack": 0.05, "lambda_star_sens": 0.7,
                   "lambda_star_t": [0.8] * 20}, open(root / "moments" / f"{pair}.json", "w"))
        (root / "judges" / pair).mkdir(parents=True)
        json.dump({"ab_recall": 0.9, "balanced_acc": 0.9, "train_ab_rate": 0.1, "passes_gate": True},
                  open(root / "judges" / pair / "val_metrics.json", "w"))
        for r in range(3):
            model = f"{pair}_r{r}"
            for w in ws:
                out = root / "eval" / model / f"w{w}"
                (out / "samples").mkdir(parents=True)
                rows = [cells_row(model, pair, w, f"lam{lam:g}", lam, noise, (lam - 0.8) ** 2 + 0.01 * r)
                        for lam in LAMS for noise in ("tune", "test")]
                rows += [cells_row(model, pair, w, "theory_const", 0.7, noise, 0.1) for noise in ("tune", "test")]
                pd.DataFrame(rows).to_csv(out / "cells.csv", index=False)
                for lam in pair_plots.SAMPLE_LAMS:
                    np.save(out / "samples" / f"lam{lam:g}_w{w}_test.npy", np.zeros((8, 64, 64, 3), np.uint8))


def test_outputs_written(tmp_path, monkeypatch):
    monkeypatch.setattr(pair_plots, "WS", [1, 2])
    root, fig = tmp_path / "root", tmp_path / "fig"
    build_tree(root, ["black_smile", "bangs_smile"], [1, 2])
    pair_plots.main(["--eval_root", str(root / "eval"), "--moments", str(root / "moments"),
                     "--judges", str(root / "judges"), "--fig_dir", str(fig)])
    names = {p.name for p in fig.iterdir()}
    expected = {"kid_hit_grid.csv", "best_lambda.csv", "within_model.csv", "tests.json", "best_vs_predicted.png",
                "lambda_star_t.png", "kid_vs_lambda_black_smile.png", "hit_vs_lambda_bangs_smile.png",
                "samples_black_smile_r0.png", "samples_bangs_smile_r2.png"}
    assert expected <= names
    tests = json.load(open(fig / "tests.json"))
    assert "bangs_blond" in tests["exclusions"]["no_cells"]
    assert tests["judges"]["black_smile"]["passes_gate"] is True
    best = pd.read_csv(fig / "best_lambda.csv")
    assert best.best_lambda.between(0.7, 0.9).all() and not best.censored.any()


def test_default_paths():
    args = pair_plots.parse_args([])
    assert all("mix_pairs" in str(p) for p in (args.eval_root, args.moments, args.judges, args.fig_dir))


def run_main(tmp_path, monkeypatch, pairs):
    monkeypatch.setattr(pair_plots, "WS", [1, 2])
    root, fig = tmp_path / "root", tmp_path / "fig"
    build_tree(root, pairs, [1, 2])
    pair_plots.main(["--eval_root", str(root / "eval"), "--moments", str(root / "moments"),
                     "--judges", str(root / "judges"), "--fig_dir", str(fig)])
    return root, fig, json.load(open(fig / "tests.json"))


def test_spare_replaces_missing_main_pair(tmp_path, monkeypatch):
    _, fig, tests = run_main(tmp_path, monkeypatch, ["bangs_smile", "smile_straight"])
    assert tests["spares_used"] == ["smile_straight"]
    assert "black_smile" in tests["exclusions"]["no_cells"]
    assert set(pd.read_csv(fig / "best_lambda.csv").pair) == {"bangs_smile", "smile_straight"}


def test_spare_ignored_when_main_judge_passed(tmp_path, monkeypatch):
    _, fig, tests = run_main(tmp_path, monkeypatch, ["black_smile", "smile_straight"])
    assert tests["spares_used"] == [] and tests["exclusions"]["spare_unused"] == ["smile_straight"]
    assert set(pd.read_csv(fig / "best_lambda.csv").pair) == {"black_smile"}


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
                     "--judges", str(root / "judges"), "--fig_dir", str(fig)])
    tests = json.load(open(fig / "tests.json"))
    assert tests["exclusions"]["judge_failed"] == ["black_smile"]
    assert set(pd.read_csv(fig / "best_lambda.csv").pair) == {"bangs_smile"}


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
                     "--judges", str(root / "judges"), "--fig_dir", str(fig)])
    assert "black_smile" not in json.load(open(fig / "tests.json"))["exclusions"]["no_cells"]
