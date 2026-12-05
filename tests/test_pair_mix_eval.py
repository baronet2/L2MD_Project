import json

import numpy as np
import pytest
import torch

from celebaflow.fid import kid, kid_bootstrap_se, kid_full
from celebaflow.guidance_mix import FINE_METHODS, METHODS, mix_velocity, terms
from celebaflow.pair_mix_eval import MIX, ROOT, done_cells, method_table, moments_dir, nn_ratio, pair_paths, parse_args, save_cell_samples, theory_lambdas
from tests.test_guidance_mix import stub_model


def test_kid_full_matches_subset_kid_when_equal_size():
    rng = np.random.default_rng(0)
    f1, f2 = rng.normal(size=(300, 16)), rng.normal(0.3, 1, size=(300, 16))
    assert np.isclose(kid_full(f1, f2), kid(f1, f2, n_sub=1, sub=300))


def test_kid_full_zero_for_same_distribution():
    rng = np.random.default_rng(1)
    f1, f2 = rng.normal(size=(2000, 8)), rng.normal(size=(2000, 8))
    assert abs(kid_full(f1, f2)) < 3 * kid_bootstrap_se(f1, f2)


def test_nn_ratio_memorized():
    rng = np.random.default_rng(2)
    train, val = rng.normal(size=(100, 8)), rng.normal(size=(50, 8))
    assert nn_ratio(train[:40], train, val) < 1e-6


def test_fast_paths_equal_general_formula():
    m = stub_model()
    x = torch.randn(2, 3, 4, 4)
    v0, J, P = terms(m, x, 0.3)
    for lam in (0.0, 1.0):
        want = v0 + 2.0 * (lam * J + (1 - lam) * P)
        assert torch.allclose(mix_velocity(m, 2.0, lam)(x, 0.3), want)


def test_kid_full_unequal_sizes_matches_double_loop():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(40, 7)), rng.normal(0.5, 1, size=(9, 7))
    n, m, d = len(x), len(y), x.shape[1]

    def k(a, b):
        return (a @ b / d + 1) ** 3

    xx = sum(k(x[i], x[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    yy = sum(k(y[i], y[j]) for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
    xy = sum(k(x[i], y[j]) for i in range(n) for j in range(m)) / (n * m)
    assert np.isclose(kid_full(x, y), xx + yy - 2 * xy)


def test_theory_lambdas_reads_the_given_moments_dir(tmp_path):
    moments = {"reps": [1, 2], "lambda_star_loo": [0.3, 2.0], "lambda_star_t": [0.9] * 20,
               "lambda_star_t_loo": [[0.4] * 20, [0.5] * 20]}
    (tmp_path / "center.json").write_text(json.dumps(moments))
    const, sched = theory_lambdas("center", 2, tmp_path)
    assert const == 1.5  # clipped to LAMBDA_MAX
    assert sched(0.5) == 0.5  # the schedule of model 2 leaves model 2 out
    assert theory_lambdas("m_low", 1, tmp_path) == (None, None)


def test_done_cells_rejects_different_n(tmp_path):
    path = tmp_path / "cells.csv"
    path.write_text("method,w,noise,n\nproduct,1.0,tune,50\n")
    assert done_cells(path, {"tune": 50, "test": 100}) == {("product", 1.0, "tune", 50)}
    with pytest.raises(ValueError, match="product"):
        done_cells(path, {"tune": 500, "test": 1000})


def test_compile_flag_is_off_by_default_and_steps_default_to_100():
    assert not parse_args(["--model", "center_r1"]).compile
    assert parse_args(["--model", "center_r1", "--compile"]).compile
    assert parse_args(["--model", "center_r1"]).n_steps == 100


def test_save_cell_samples_shape_and_dtype(tmp_path):
    samples = torch.randint(0, 256, (10, 3, 64, 64), dtype=torch.uint8)
    save_cell_samples(tmp_path, "joint_w4", "tune", samples, 4)
    saved = np.load(tmp_path / "samples" / "joint_w4_tune.npy")
    assert saved.shape == (4, 64, 64, 3) and saved.dtype == np.uint8
    assert (saved[2] == samples[2].permute(1, 2, 0).numpy()).all()


def test_save_samples_is_off_by_default():
    assert parse_args(["--model", "center_r1"]).save_samples == 0
    assert parse_args(["--model", "center_r1", "--save_samples", "16"]).save_samples == 16


def test_theory_lambdas_fails_when_replicates_are_not_1_to_R(tmp_path):
    moments = {"reps": [1, 3], "lambda_star_loo": [0.3, 0.4], "lambda_star_t": [0.9] * 20,
               "lambda_star_t_loo": [[0.4] * 20, [0.5] * 20]}
    (tmp_path / "center.json").write_text(json.dumps(moments))
    with pytest.raises(ValueError, match="not 1..R"):
        theory_lambdas("center", 3, tmp_path)
    (tmp_path / "center.json").write_text(json.dumps({k: v for k, v in moments.items() if k != "reps"}))
    with pytest.raises(ValueError, match="not 1..R"):  # moments written before reps were recorded
        theory_lambdas("center", 1, tmp_path)


def test_pair_eval_paths_per_w():
    out4 = pair_paths("bangs_male", "bangs_male_r2", 4.0)["out"]
    assert out4 == ROOT / "eval" / "bangs_male_r2" / "w4"
    assert out4 != pair_paths("bangs_male", "bangs_male_r2", 1.0)["out"]


def test_pair_paths_contain_mix_pairs():
    for v in pair_paths("bangs_male", "bangs_male_r2", 4.0).values():
        assert "mix_pairs" in str(v)


def test_pair_mode_needs_one_w_without_out():
    base = ["--model", "bangs_male_r1"]
    with pytest.raises(SystemExit):
        parse_args(["--pair", "bangs_male", *base])
    with pytest.raises(SystemExit):
        parse_args(["--pair", "bangs_male", *base, "--ws", "1,2"])
    parse_args(["--pair", "bangs_male", *base, "--ws", "2"])
    parse_args(["--pair", "bangs_male", *base, "--ws", "1,2", "--out", "x"])
    parse_args(base)


def test_theory_clip_two(tmp_path):
    moments = {"reps": [1], "lambda_star_loo": [1.8], "lambda_star_t": [0.9] * 20, "lambda_star_t_loo": [[1.8] * 20]}
    (tmp_path / "bangs_male.json").write_text(json.dumps(moments))
    assert theory_lambdas("bangs_male", 1, tmp_path, lam_max=2.0)[0] == pytest.approx(1.8)
    assert theory_lambdas("bangs_male", 1, tmp_path)[0] == 1.5


def test_moments_dir_by_mode():
    assert moments_dir(parse_args(["--model", "center_r1"])) == MIX / "moments"
    pair = parse_args(["--pair", "bangs_male", "--model", "bangs_male_r1", "--ws", "1"])
    assert moments_dir(pair) == ROOT / "moments"
    explicit = parse_args(["--pair", "bangs_male", "--model", "bangs_male_r1", "--ws", "1", "--moments", "m"])
    assert str(moments_dir(explicit)) == "m"


def test_method_table_by_mode():
    assert method_table(parse_args(["--model", "center_r1"])) == METHODS
    pair = parse_args(["--pair", "bangs_male", "--model", "bangs_male_r1", "--ws", "1"])
    table = method_table(pair)
    assert table == FINE_METHODS
    assert all(table[m] is None or isinstance(table[m], float) for m in table)  # every lookup main does succeeds


def test_lams_table_and_methods_filter():
    args = parse_args(["--model", "center_r1", "--lams", "1.25,4", "--out", "x"])
    assert method_table(args) == {"lam1.25": 1.25, "lam4": 4.0}
    pair = parse_args(["--pair", "bangs_male", "--model", "bangs_male_r1", "--ws", "1", "--lams", "2,3"])
    assert method_table(pair) == {"lam2": 2.0, "lam3": 3.0}


def test_lams_without_out_or_pair_exits():
    with pytest.raises(SystemExit):
        parse_args(["--model", "center_r1", "--lams", "1.25,4"])


def test_variant_condition_paths_and_name():
    from celebaflow.pair_mix_eval import parse_model_name
    from celebaflow.pair_sets import sets_dir
    paths = pair_paths("black_smile", "black_smile_m100_r2", 4)
    assert paths["model_set"] == sets_dir("black_smile") / "black_smile_m100_r2.npz"
    assert paths["val"] == sets_dir("black_smile") / "val.npz"
    assert parse_model_name("black_smile_m100_r2") == ("black_smile_m100", 2)
