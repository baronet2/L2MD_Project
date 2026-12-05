import json

import numpy as np
import pandas as pd

from celebaflow import mix_by_w
from celebaflow.bias_variance import TS


def test_first_study_figures_still_written(tmp_path, monkeypatch):
    mix, out, figs = tmp_path / "mix", tmp_path / "out", tmp_path / "figs"
    (mix / "moments").mkdir(parents=True)
    out.mkdir()
    json.dump({"reps": [1, 2], "lambda_star": 0.7, "lambda_star_t": [0.8] * len(TS),
               "lambda_star_t_loo": [[0.7] * len(TS), [0.9] * len(TS)]}, open(mix / "moments" / "center.json", "w"))
    (mix / "eval" / "center_r1").mkdir(parents=True)
    rows = [{"model": "center_r1", "condition": "center", "method": m, "w": float(w), "noise": "test",
             "kid": 0.003, "hit": 0.7} for m in mix_by_w.METHODS for w in mix_by_w.WS]
    pd.DataFrame(rows).to_csv(mix / "eval" / "center_r1" / "cells.csv", index=False)
    rng = np.random.default_rng(0)
    np.savez(out / "samples_center.npz", **{f"{m}_w{w}": rng.integers(0, 255, (10, 3, 64, 64), dtype=np.uint8)
                                            for m in mix_by_w.METHODS for w in mix_by_w.WS})
    for name, value in (("MIX", mix), ("OUT", out), ("FIGS", figs)):
        monkeypatch.setattr(mix_by_w, name, value)
    mix_by_w.run_plots(["center"])
    assert {p.name for p in figs.iterdir()} == {"kid_vs_w_center.png", "hit_vs_w_center.png",
                                                "lambda_star_t_center.png", "samples_center.png"}
