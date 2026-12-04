import json

import numpy as np
import pandas as pd
import pytest

from celebaflow.fid import kid_full, poly_kernel, weighted_mmd2
from celebaflow.mix_plots import (CANDIDATES, CONDITIONS, LAMS, best_lambda_kid, boot_best_lambda, equivalence_spread, holm,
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
    best = np.linspace(0.1, 1.3, len(CONDITIONS))
    lam_star = best + 0.05
    lam_star[3] = np.nan
    conds = pd.DataFrame({"best_lambda": best, "lam_star": lam_star, "se_jack": 0.1, "lambda_field": np.nan},
                         index=CONDITIONS)
    models = pd.DataFrame({"condition": CONDITIONS * 2, "best_lambda": np.tile(best, 2)})
    tests = run_tests(conds, models, {})
    assert tests["primary"]["n"] == len(CONDITIONS) - 1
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


def duplicate_aware_mmd2(x, y, gi, ri, kernel):
    """Reference implementation: loop over resampled index pairs, skipping pairs of copies of the same row."""
    def within(rows, idx):
        pairs = [kernel(rows[i], rows[j]) for i in idx for j in idx if i != j]
        return np.mean(pairs)
    cross = np.mean([kernel(x[i], y[j]) for i in gi for j in ri])
    return within(x, gi) + within(y, ri) - 2 * cross


def test_boot_best_lambda_matches_duplicate_aware_kid_on_resampled_rows():
    rng = np.random.default_rng(1)
    feats = {lam: rng.normal(lam, 1, size=(12, 6)) for lam in LAMS}
    ref = rng.normal(0.8, 1, size=(8, 6))
    got = boot_best_lambda(feats, ref, n_boot=3, seed=5)
    kernel = lambda a, b: (a @ b / 6 + 1) ** 3
    draw = np.random.default_rng(5)
    for b in range(3):
        gi, ri = draw.integers(0, 12, 12), draw.integers(0, 8, 8)
        kids = np.array([duplicate_aware_mmd2(feats[lam], ref, gi, ri, kernel) for lam in LAMS])
        assert got[b] == pytest.approx(best_lambda_kid(LAMS, kids))


def test_bootstrap_kid_has_no_duplicate_bias():
    # the bootstrap mean of the unbiased MMD^2 must stay near the estimate on the original rows
    # (counting duplicated rows as distinct pairs adds about 2 * mean(k(x, x)) / n, roughly 0.08 here)
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(200, 8)), rng.normal(size=(200, 8))
    kxx, kyy, kxy = poly_kernel(x, x), poly_kernel(y, y), poly_kernel(x, y)
    draw = np.random.default_rng(4)
    vals = [weighted_mmd2(kxx, kyy, kxy, np.bincount(draw.integers(0, 200, 200), minlength=200),
                          np.bincount(draw.integers(0, 200, 200), minlength=200)) for _ in range(300)]
    assert abs(np.mean(vals) - kid_full(x, y)) < 0.01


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
    assert (fig_dir / "kid_hit_grid.csv").exists() and (fig_dir / "hit_vs_lambda_m_low.png").exists()


def boots_with_p(p_by_condition, n_boot=100):
    """boot_best arrays whose share of spreads above the margin is p_c for each condition."""
    out = {}
    for c, p in zip(CONDITIONS, p_by_condition):
        boot = np.zeros((n_boot, 3))
        boot[: round(p * n_boot), 0] = 1.0
        out[c] = boot
    return out


def test_equivalence_p_is_bonferroni_over_one_failure_of_seven():
    from celebaflow.mix_plots import equivalence_summary
    assert len(CONDITIONS) == 7
    s = equivalence_summary(boots_with_p([0] * 5 + [0.02, 0.5]))
    assert s["n_needed"] == 6 and s["n_pass"] == 6 and s["pass_count_rule"]
    assert s["p"] == pytest.approx(0.04)  # 2 * p_(6)
    assert "Bonferroni" in s["p_definition"]
    failing = equivalence_summary(boots_with_p([0] * 4 + [0.5, 0.6, 0.7]))
    assert failing["n_pass"] == 4 and not failing["pass_count_rule"]
    assert failing["p"] == pytest.approx(1.0)  # 2 * 0.6, capped at 1


def test_equivalence_needed_scales_with_conditions_that_have_data():
    from celebaflow.mix_plots import equivalence_needed, equivalence_summary
    assert [equivalence_needed(n) for n in (1, 3, 7, 9)] == [1, 3, 6, 7]
    s = equivalence_summary({c: b for c, b in boots_with_p([0.01] * 7).items() if c in CONDITIONS[:3]})
    assert (s["n_evaluated"], s["n_needed"]) == (3, 3) and s["p"] == pytest.approx(0.01)


def test_knobs_have_no_kappa_axis():
    from celebaflow.mix_plots import KNOBS
    assert list(KNOBS) == ["m", "n"]
    assert all(c in CONDITIONS for values, _ in KNOBS.values() for c in values)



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


def synthetic_cells(reps=(1, 2, 3)):
    rows = []
    for condition in ["center", "m_low"]:
        for rep in reps:
            for method, lam in {**{v: k for k, v in CANDIDATES.items()}, "theory_const": 0.6}.items():
                for w in [1, 2, 4, 8]:
                    for noise in ["tune", "test"]:
                        rows.append(dict(model=f"{condition}_r{rep}", condition=condition, rep=rep, method=method, lam=lam,
                                         w=w, noise=noise, n=10, kid=lam + w + rep / 10, kid_se=0.01 * rep,
                                         hit=0.1 * rep, hit_real=0.5, nn_ratio=np.nan))
    return pd.DataFrame(rows)


def test_kid_hit_grid_aggregates_over_replicates():
    from celebaflow.mix_plots import kid_hit_grid
    grid = kid_hit_grid(synthetic_cells())
    assert len(grid) == 2 * 4 * 7  # condition x w x (six lambdas + theory_const)
    r = grid[(grid.condition == "center") & (grid.method == "mix0.5") & (grid.w == 4)].iloc[0]
    assert r.kid_mean == pytest.approx(0.5 + 4 + 0.2)  # rep offsets 0.1, 0.2, 0.3
    assert r.kid_sd == pytest.approx(0.1)  # sample SD of the three replicates
    assert r.kid_se_mean == pytest.approx(0.02)
    assert r.hit_mean == pytest.approx(0.2) and r.hit_sd == pytest.approx(0.1)
    assert r.n_replicates == 3 and r.lam == 0.5


def test_kid_hit_grid_uses_test_noise_only():
    from celebaflow.mix_plots import kid_hit_grid
    cells = synthetic_cells()
    cells.loc[cells.noise == "tune", "kid"] = 1e6
    assert kid_hit_grid(cells).kid_mean.max() < 100


def test_metric_figures_are_written(tmp_path):
    from celebaflow.mix_plots import kid_hit_grid, plot_metric_vs_lambda
    grid = kid_hit_grid(synthetic_cells())
    for metric in ["kid", "hit"]:
        plot_metric_vs_lambda(grid, "center", metric, tmp_path / f"{metric}.png")
        assert (tmp_path / f"{metric}.png").stat().st_size > 0


def fake_samples(directory, fill):
    directory.mkdir(parents=True)
    for method in CANDIDATES.values():
        for w in [1, 2, 4, 8]:
            np.save(directory / f"{method}_w{w}_test.npy", np.stack([fill(method, w, k) for k in range(8)]))


def test_sample_mosaic_layout(tmp_path):
    from celebaflow.mix_plots import SAMPLE_GAP, sample_mosaic
    value = lambda method, w, k: np.full((64, 64, 3), 10 * list(CANDIDATES.values()).index(method) + [1, 2, 4, 8].index(w) + 1 + 100 * (k == 5), np.uint8)
    fake_samples(tmp_path / "s", value)
    m = sample_mosaic(tmp_path / "s")
    assert m.shape == (6 * 128 + 5 * SAMPLE_GAP, 4 * 256 + 3 * SAMPLE_GAP, 3)
    assert (m[128:128 + SAMPLE_GAP] == 255).all() and (m[:, 256:256 + SAMPLE_GAP] == 255).all()  # gaps
    # row 2 (mix0.5), column 3 (w = 4): its sample 0 is the tile's top-left, sample 5 is row 1, column 1
    y, x = 2 * (128 + SAMPLE_GAP), 2 * (256 + SAMPLE_GAP)
    assert (m[y:y + 64, x:x + 64] == 23).all()
    assert (m[y + 64:y + 128, x + 64:x + 128] == 123).all()


def test_sample_mosaic_rejects_wrong_sample_count(tmp_path):
    from celebaflow.mix_plots import sample_mosaic
    fake_samples(tmp_path / "s", lambda method, w, k: np.zeros((64, 64, 3), np.uint8))
    np.save(tmp_path / "s" / "joint_w4_test.npy", np.zeros((3, 64, 64, 3), np.uint8))
    with pytest.raises(ValueError, match="joint"):
        sample_mosaic(tmp_path / "s")


def test_sample_grid_figure_is_written(tmp_path):
    from celebaflow.mix_plots import plot_sample_grid
    fake_samples(tmp_path / "s", lambda method, w, k: np.full((64, 64, 3), 7 * k, np.uint8))
    plot_sample_grid(tmp_path / "s", tmp_path / "grid.png")
    assert (tmp_path / "grid.png").stat().st_size > 0
