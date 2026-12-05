import numpy as np
import pytest

from celebaflow import count_sets, pair_sets
from celebaflow.judge import cells_of
from celebaflow.pair_sets import PAIRS, ROOT, SPARES, pair_cols, sets_dir

NAMES = ["Black_Hair", "Smiling", "Bangs", "Blond_Hair", "Male", "Wavy_Hair", "Straight_Hair", "Brown_Hair"]
ATTR_NAMES = np.array(NAMES + [f"X{i}" for i in range(32)])


def make_data(n=12000, seed=0, p=0.5):
    rng = np.random.default_rng(seed)
    return {"attrs": (rng.random((n, 40)) < p).astype(np.int8), "attr_names": ATTR_NAMES,
            "split": rng.choice([0, 1, 2], n, p=[0.6, 0.2, 0.2])}


def shrink(monkeypatch):
    monkeypatch.setattr(pair_sets, "M", 20)
    monkeypatch.setattr(pair_sets, "N_A", 100)
    monkeypatch.setattr(pair_sets, "N_B", 100)
    monkeypatch.setattr(pair_sets, "N_NEITHER", 150)
    monkeypatch.setattr(pair_sets, "REPS", 2)


def test_cells_follow_pair_order():
    cols = pair_cols(ATTR_NAMES, "bangs_male")
    attrs = np.zeros((1, 40), dtype=np.int8)
    attrs[0, NAMES.index("Bangs")] = 1
    assert cells_of(attrs, cols)[0] == 1
    attrs[:] = 0
    attrs[0, NAMES.index("Male")] = 1
    assert cells_of(attrs, cols)[0] == 2


def test_pool_sizes_and_disjoint_cells(monkeypatch, tmp_path):
    shrink(monkeypatch)
    data = make_data()
    names = pair_sets.build_pair("bangs_male", data, tmp_path)
    assert names == ["bangs_male_r1", "bangs_male_r2"]
    cells = cells_of(data["attrs"], pair_cols(ATTR_NAMES, "bangs_male"))
    n_ab_total = int(((data["split"] == 0) & (cells == 3)).sum())
    number = {"ab": 3, "a_only": 1, "b_only": 2, "neither": 0}
    size = {"ab": 20, "a_only": 100, "b_only": 100, "neither": 150}
    for name in names:
        pool = np.load(tmp_path / f"{name}.npz")
        assert str(pool["condition"]) == "bangs_male" and str(pool["pair"]) == "bangs_male"
        assert int(pool["n_ab_total"]) == n_ab_total and int(pool["n_neither"]) == 150
        everything = np.concatenate([pool[c] for c in number])
        assert len(np.unique(everything)) == len(everything)
        for c in number:
            assert len(pool[c]) == size[c]
            assert (cells[pool[c]] == number[c]).all()
            assert (data["split"][pool[c]] == 0).all()
    val = np.load(tmp_path / "val.npz")
    assert len(val["moments"]) == min(1000, len(val["joint"]))
    assert set(val["moments"]) <= set(val["joint"])


def test_infeasible_pair_writes_nothing(monkeypatch, tmp_path):
    shrink(monkeypatch)
    data = make_data()
    data["attrs"][:, NAMES.index("Bangs")] = 1  # every image is A, so the neither cell is empty
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        pair_sets.build_pair("bangs_male", data, out)
    assert not out.exists() or not list(out.iterdir())


def test_pair_paths_contain_mix_pairs():
    assert "mix_pairs" in str(sets_dir("black_smile"))
    assert "mix_pairs" in str(ROOT)


def test_default_paths_unchanged():
    assert str(count_sets.SETS) == "results/celeba/mix/sets"
    assert count_sets.N_NEITHER == 60000


def test_seeds_distinct():
    seeds = [pair_sets.pool_seed(p, r) for p in list(PAIRS) + list(SPARES) for r in range(1, pair_sets.REPS + 1)]
    assert len(seeds) == len(set(seeds)) == 50


def test_condition_name_round_trip():
    for pair in PAIRS:
        assert pair_sets.condition_name(pair) == pair
        assert pair_sets.condition_name(pair, "m100") == f"{pair}_m100"
        assert pair_sets.base_pair(pair) == pair
        assert pair_sets.base_pair(pair_sets.condition_name(pair, "m100")) == pair
    assert pair_sets.m_of("black_smile") == 500 and pair_sets.m_of("black_smile_m100") == 100


def test_variant_pools(monkeypatch, tmp_path):
    shrink(monkeypatch)
    data = make_data()
    names = pair_sets.build_pair("bangs_male", data, tmp_path, variant="m100")
    assert names == ["bangs_male_m100_r1", "bangs_male_m100_r2"]
    assert not (tmp_path / "val.npz").exists()
    cells = cells_of(data["attrs"], pair_cols(ATTR_NAMES, "bangs_male"))
    for name in names:
        pool = np.load(tmp_path / f"{name}.npz")
        assert str(pool["condition"]) == "bangs_male_m100" and str(pool["pair"]) == "bangs_male"
        assert int(pool["m"]) == 100 and len(pool["ab"]) == 100 and len(pool["a_only"]) == 100
        assert int(pool["n_ab_total"]) == int(((data["split"] == 0) & (cells == 3)).sum())
        assert (cells[pool["ab"]] == 3).all() and (data["split"][pool["ab"]] == 0).all()


def test_variant_seeds_distinct_from_main():
    main = {pair_sets.pool_seed(p, r) for p in list(PAIRS) + list(SPARES) for r in range(1, 6)}
    variant = [pair_sets.pool_seed(p, r, "m100") for p in PAIRS for r in range(1, 6)]
    assert len(set(variant)) == 30 and not main & set(variant)
    assert pair_sets.pool_seed("black_smile", 2, "m100") == 30002


def test_variant_cli_appends_without_touching_existing(monkeypatch, tmp_path):
    shrink(monkeypatch)
    root = tmp_path / "mix_pairs"
    monkeypatch.setattr(pair_sets, "ROOT", root)
    np.savez(tmp_path / "data.npz", **make_data())
    monkeypatch.setattr(pair_sets, "DATA", tmp_path / "data.npz")
    pair_sets.main(["--pairs", "bangs_male,black_smile"])
    tasks = (root / "sets" / "tasks.txt").read_bytes()
    val = (root / "sets" / "bangs_male" / "val.npz").read_bytes()
    main_pool = (root / "sets" / "bangs_male" / "bangs_male_r1.npz").read_bytes()
    pair_sets.main(["--pairs", "bangs_male,black_smile", "--variant", "m100"])
    new_tasks = (root / "sets" / "tasks.txt").read_bytes()
    assert new_tasks.startswith(tasks)
    assert new_tasks.decode().splitlines()[len(tasks.decode().splitlines())] == "bangs_male bangs_male_m100_r1"
    assert (root / "sets" / "bangs_male" / "val.npz").read_bytes() == val
    assert (root / "sets" / "bangs_male" / "bangs_male_r1.npz").read_bytes() == main_pool
    import csv
    pools = [r["pool"] for r in csv.DictReader(open(root / "sets" / "summary.csv"))]
    assert len(pools) == len(set(pools)) == 8 and "black_smile_m100_r2" in pools
