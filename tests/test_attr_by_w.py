import numpy as np
import pandas as pd

from celebaflow import attr_by_w, pair_by_w

WS = [1, 2, 4, 8]
OLD = {"product": 0.0, "mix0.25": 0.25, "mix0.5": 0.5, "mix0.75": 0.75, "joint": 1.0, "mix1.5": 1.5}
EXTRA = {f"lam{lam:g}": lam for lam in (1.25, 1.75, 2, 3, 4)}


def write_eval(cells_dir, probs_dir, model, condition, methods, w, rng):
    """methods maps a method name to its lambda; probs are random, and hit is derived from them."""
    probs_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, lam in methods.items():
        probs = rng.dirichlet(np.ones(4), size=50)
        np.save(probs_dir / f"{method}_w{w}.npy", probs)
        rows.append({"model": model, "condition": condition, "method": method, "lam": lam, "w": float(w),
                     "noise": "test", "kid": 0.002 + 0.001 * rng.random(), "hit": float((probs.argmax(1) == 3).mean())})
        rows.append({**rows[-1], "noise": "tune", "hit": 0.0})
    pd.DataFrame(rows).to_csv(cells_dir / "cells.csv", index=False)


def pair_tree(root, conditions):
    rng = np.random.default_rng(0)
    methods = {m: float(m[3:]) if m.startswith("lam") else 0.0 for m in pair_by_w.METHODS}
    for condition in conditions:
        for rep in (1, 2):
            model = f"{condition}_r{rep}"
            for w in WS:
                d = root / "eval" / model / f"w{w}"
                d.mkdir(parents=True)
                write_eval(d, d / "probs_test", model, condition, methods, w, rng)


def test_pair_metrics_match_hit_and_four_figures_per_condition(tmp_path):
    root = tmp_path / "pairs"
    pair_tree(root, ["black_smile", "bangs_male_m100"])
    d = attr_by_w.collect_pairs(root)
    probs = np.load(root / "eval/black_smile_r1/w2/probs_test/lam0.5_w2.npy")
    row = d[(d.model == "black_smile_r1") & (d.method == "lam0.5") & (d.w == 2)].iloc[0]
    cell = probs.argmax(1)
    assert row.pA == np.isin(cell, (1, 3)).mean()
    assert row.pB == np.isin(cell, (2, 3)).mean()
    assert row.pAB == (cell == 3).mean()

    out = tmp_path / "figs"
    done = attr_by_w.run_pairs(d, out)
    assert done == ["bangs_male_m100", "black_smile"]
    for condition in done:
        for suffix in ("kid", "pA", "pB", "pAB"):
            assert (out / f"{condition}_{suffix}.png").stat().st_size > 0


def test_incomplete_condition_is_skipped(tmp_path):
    root = tmp_path / "pairs"
    pair_tree(root, ["black_smile", "bangs_smile"])
    (root / "eval/bangs_smile_r2/w4/probs_test/lam0.5_w4.npy").unlink()
    cells = root / "eval/bangs_smile_r2/w4/cells.csv"
    c = pd.read_csv(cells)
    c[c.method != "lam0.5"].to_csv(cells, index=False)
    done = attr_by_w.run_pairs(attr_by_w.collect_pairs(root), tmp_path / "figs")
    assert done == ["black_smile"]


def test_blond_male_combines_mix_and_extra(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    mix, extra = tmp_path / "mix", tmp_path / "extra"
    monkeypatch.setattr(attr_by_w.mix_by_w, "CONDITIONS", ["center"])
    for rep in (1, 2):
        model = f"center_r{rep}"
        for root, methods in ((mix, OLD | {"theory_sched": 0.0, "theory_const": 0.0}), (extra, EXTRA)):
            d = root / "eval" / model
            d.mkdir(parents=True)
            rows = []
            for w in WS:
                write_eval(d, d / "probs_test", model, "center", methods, w, rng)
                rows.append(pd.read_csv(d / "cells.csv"))
            pd.concat(rows).to_csv(d / "cells.csv", index=False)
    d = attr_by_w.collect_blond_male(mix, extra)
    assert set(d.method) == set(attr_by_w.BM_METHODS)
    assert len(d) == 2 * len(attr_by_w.BM_METHODS) * len(WS)
    done = attr_by_w.run_blond_male(d, tmp_path / "figs")
    assert done == ["center"]
    assert len(list((tmp_path / "figs").glob("center_*.png"))) == 4


def test_low_probability_axis_extends_below_half():
    d = pd.DataFrame({"condition": "c", "method": "m", "w": [1, 1], "pA": [0.62, 0.64]})
    assert attr_by_w.prob_ymin(d, "c", "pA") == 0.5
    d["pA"] = [0.41, 0.43]
    assert attr_by_w.prob_ymin(d, "c", "pA") == 0.4
