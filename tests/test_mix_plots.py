import json

import numpy as np
import pandas as pd
import pytest

from celebaflow.fid import kid_full
from celebaflow.mix_plots import (CONDITIONS, LAMS, best_lambda_kid, boot_best_lambda, equivalence_spread, holm,
                                  matched_hit, paired_boot_ci, rising_branch, run_tests, spearman_perm)


def test_best_lambda_quadratic():
    assert best_lambda_kid(LAMS, (LAMS - 0.6) ** 2 + 0.01) == pytest.approx(0.6, abs=1e-6)
    concave = -(LAMS - 0.6) ** 2
    assert best_lambda_kid(LAMS, concave) == LAMS[np.argmin(concave)]
    assert best_lambda_kid(LAMS, (LAMS - 2.0) ** 2) == 1.5


def test_rising_branch_u_shape():
    ws, kids, hits = np.array([1, 2, 3, 4.0]), np.array([5, 3, 4, 8.0]), np.array([0.1, 0.2, 0.4, 0.9])
    assert rising_branch(ws, kids).tolist() == [False, True, True, True]
    expected = 0.2 + 0.2 * (np.log(3.5) - np.log(3)) / (np.log(4) - np.log(3))
    assert matched_hit(ws, kids, hits, 3.5) == pytest.approx(expected)
    assert np.isnan(matched_hit(ws, kids, hits, 2.0))


def test_spearman_exact_small_n():
    rho, p = spearman_perm(np.arange(5), np.arange(5), alternative="greater")
    assert rho == pytest.approx(1.0)
    assert p == pytest.approx(1 / 120)


def test_spearman_drops_nan_pairs():
    rho, p = spearman_perm([1, 2, 3, 4, np.nan], [1, 2, 3, 4, 5], alternative="greater")
    assert rho == pytest.approx(1.0)
    assert p == pytest.approx(1 / 24)


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_nan_units_counted():
    best = np.linspace(0.1, 1.3, 9)
    lam_star = best + 0.05
    lam_star[3] = np.nan
    conds = pd.DataFrame({"best_lambda": best, "lam_star": lam_star, "se_jack": 0.1, "lambda_field": np.nan},
                         index=CONDITIONS)
    models = pd.DataFrame({"condition": CONDITIONS * 2, "best_lambda": np.tile(best, 2)})
    tests = run_tests(conds, models, {})
    assert tests["primary"]["n"] == 8
    assert tests["n_excluded"]["primary"] == 1


def test_equivalence_spread():
    flat = np.tile([[0.5, 0.6, 0.55]], (200, 1))
    assert equivalence_spread(flat)
    wide = np.tile([[0.2, 0.9, 0.5]], (200, 1))
    assert not equivalence_spread(wide)


def test_paired_boot_ci_known_shift():
    rng = np.random.default_rng(0)
    b = rng.normal(size=40)
    mean, lo, hi = paired_boot_ci(b + 0.5, b)
    assert (mean, lo, hi) == pytest.approx((0.5, 0.5, 0.5))
    mean, lo, hi = paired_boot_ci(b + 0.5 + rng.normal(0, 0.1, 40), b)
    assert lo < 0.5 < hi and lo > 0


def test_boot_best_lambda_matches_kid_full_on_resampled_rows():
    rng = np.random.default_rng(1)
    feats = {lam: rng.normal(lam, 1, size=(30, 6)) for lam in LAMS}
    ref = rng.normal(0.8, 1, size=(20, 6))
    got = boot_best_lambda(feats, ref, n_boot=3, seed=5)
    draw = np.random.default_rng(5)
    for b in range(3):
        gi, ri = draw.integers(0, 30, 30), draw.integers(0, 20, 20)
        kids = np.array([kid_full(feats[lam][gi], ref[ri]) for lam in LAMS])
        assert got[b] == pytest.approx(best_lambda_kid(LAMS, kids))


def test_cli_runs_with_missing_conditions(tmp_path, monkeypatch):
    from celebaflow import mix_plots
    from celebaflow.pair_mix_eval import COLUMNS, WS

    rng = np.random.default_rng(0)
    eval_root, fig_dir = tmp_path / "eval", tmp_path / "figs"
    methods = {**{v: k for k, v in mix_plots.CANDIDATES.items()}, "theory_const": 0.6}
    for model in ["center_r1", "center_r2", "m_low_r1"]:
        condition, rep = model.rsplit("_r", 1)
        rows = [dict(model=model, condition=condition, rep=int(rep), method=method, lam=lam, w=w, noise=noise,
                     n=10, kid=(lam - 0.5) ** 2 + 0.01 * w + 0.001 * (w - 3) ** 2, kid_se=0.001,
                     hit=min(1.0, 0.1 * w), hit_real=0.5, nn_ratio=np.nan)
                for method, lam in methods.items() for w in WS for noise in ["tune", "test"]]
        (eval_root / model).mkdir(parents=True)
        pd.DataFrame(rows, columns=COLUMNS).to_csv(eval_root / model / "cells.csv", index=False)
    for model in ["center_r1", "center_r2"]:
        (eval_root / model / "feats_tune").mkdir()
        for method, lam in methods.items():
            for w in [1, 2, 4]:
                np.save(eval_root / model / "feats_tune" / f"{method}_w{w}.npy", rng.normal(lam, 1, (12, 5)).astype(np.float16))
    np.save(tmp_path / "ref.npy", rng.normal(0.5, 1, (8, 5)).astype(np.float16))
    moments = tmp_path / "moments"
    moments.mkdir()
    json.dump({"lambda_star": 0.6, "se_jack": 0.1, "lambda_field": None, "lambda_star_t": [0.5] * 20},
              open(moments / "center.json", "w"))

    monkeypatch.setattr("sys.argv", ["mix_plots", "--eval_root", str(eval_root), "--moments", str(moments),
                                     "--fig_dir", str(fig_dir), "--n_boot", "5", "--ref_feats", str(tmp_path / "ref.npy")])
    mix_plots.main()

    tests = json.load(open(fig_dir / "tests.json"))
    assert tests["secondary"]["equivalence"]["n_evaluated"] == 1
    assert "center" not in tests["missing"]["equivalence_skipped"] and "m_low" in tests["missing"]["equivalence_skipped"]
    assert tests["practical"]["theory_const"]["kid_w1"]["n"] == 3
    assert (fig_dir / "kid_vs_lambda_w1.png").exists()


def boots_with_p(p_by_condition, n_boot=100):
    """boot_best arrays whose share of spreads above the margin is p_c for each condition."""
    out = {}
    for c, p in zip(CONDITIONS, p_by_condition):
        boot = np.zeros((n_boot, 3))
        boot[: round(p * n_boot), 0] = 1.0
        out[c] = boot
    return out


def test_equivalence_p_is_bonferroni_over_three_failures():
    from celebaflow.mix_plots import equivalence_summary
    s = equivalence_summary(boots_with_p([0] * 6 + [0.02, 0.5, 0.6]))
    assert s["p"] == pytest.approx(0.06)
    assert s["n_pass"] == 7 and s["pass_count_rule"]
    assert "3" in s["p_definition"] and "Bonferroni" in s["p_definition"]


def write_cells(path, kid):
    path.mkdir(parents=True)
    pd.DataFrame([dict(model="center_r1", method="product", w=1.0, noise="tune", n=10, kid=kid)]).to_csv(
        path / "cells.csv", index=False)


def test_load_cells_conflicting_duplicates_raise(tmp_path):
    from celebaflow.mix_plots import load_cells
    write_cells(tmp_path / "dir_a", 0.1)
    write_cells(tmp_path / "dir_b", 0.2)
    with pytest.raises(ValueError, match="dir_a.*dir_b|dir_b.*dir_a"):
        load_cells(tmp_path)


def test_load_cells_exact_duplicates_dropped(tmp_path):
    from celebaflow.mix_plots import load_cells
    write_cells(tmp_path / "dir_a", 0.1)
    write_cells(tmp_path / "dir_b", 0.1)
    assert len(load_cells(tmp_path)) == 1


def test_matched_hit_is_nan_when_kid_minimum_is_the_last_w():
    # dry-run mix1.5 on dryA_r1: KID falls over the whole grid, so the rising branch is the last point alone
    ws, kids, hits = np.array([1, 2, 4.0]), np.array([0.01653, 0.01128, 0.00996]), np.array([0.765, 0.93, 0.975])
    assert rising_branch(ws, kids).tolist() == [False, False, True]
    assert np.isnan(matched_hit(ws, kids, hits, 0.0073))
