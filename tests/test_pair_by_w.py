import json

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

from celebaflow import pair_by_w
from celebaflow.bias_variance import TS

CONDITIONS = ["black_smile", "bangs_male_m100"]
WS = [1, 2, 4, 8]


def build_tree(root):
    rng = np.random.default_rng(0)
    for condition in CONDITIONS:
        json.dump({"reps": [1, 2], "lambda_star": 0.7, "lambda_star_t": [0.8] * len(TS),
                   "lambda_star_t_loo": [[0.7] * len(TS), [0.9] * len(TS)]},
                  open(_mkdir(root / "moments") / f"{condition}.json", "w"))
        for rep in (1, 2):
            model = f"{condition}_r{rep}"
            for w in WS:
                rows = [{"model": model, "condition": condition, "method": m, "w": float(w), "noise": noise,
                         "kid": 0.002 + 0.001 * rng.random(), "hit": 0.6 + 0.2 * rng.random()}
                        for m in pair_by_w.METHODS for noise in ("test", "tune")]
                pd.DataFrame(rows).to_csv(_mkdir(root / "eval" / model / f"w{w}") / "cells.csv", index=False)
    out = _mkdir(root / "by_w_samples")
    np.savez(out / "samples_black_smile.npz", **{f"{m}_w{w}": rng.integers(0, 255, (10, 3, 64, 64), dtype=np.uint8)
                                                 for m in pair_by_w.METHODS for w in WS})


def _mkdir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_figures_written_per_condition(tmp_path, monkeypatch):
    root = tmp_path / "pairs"
    build_tree(root)
    monkeypatch.setattr(pair_by_w, "ROOT", root)
    cells = pair_by_w.load_test_cells()
    assert set(cells.noise) == {"test"}
    figs, sample_figs = tmp_path / "figs", tmp_path / "sample_figs"
    pair_by_w.run_plots(None, figs, sample_figs, root, root / "by_w_samples", cells)
    assert {p.name for p in figs.iterdir()} == {f"{kind}_{c}.png" for c in CONDITIONS
                                                for kind in ("kid_vs_w", "hit_vs_w", "lambda_star_t")}
    assert [p.name for p in sample_figs.iterdir()] == ["samples_black_smile.png"]


def test_ramp_is_fifteen_distinct_light_to_dark_colors():
    assert len(pair_by_w.RAMP) == 15 == len(set(pair_by_w.RAMP))
    brightness = [sum(to_rgb(c)) for c in pair_by_w.RAMP]
    assert brightness == sorted(brightness, reverse=True)
    assert pair_by_w.RAMP[0] == "#a9d1fb" and pair_by_w.RAMP[-1] == "#041a3d"
    assert {pair_by_w.style(m)["color"] for m in pair_by_w.CONST_METHODS} == set(pair_by_w.RAMP)
