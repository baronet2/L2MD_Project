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


def _kid_cells():
    rows = [{"condition": "center", "method": "product", "w": w, "kid": 0.004 + 0.001 * r, "hit": 0.5}
            for w in mix_by_w.WS for r in range(2)]
    return pd.DataFrame(rows)


def _dashed_grey_lines(monkeypatch, tmp_path, baseline):
    """Plot the KID panel with the cached baseline (None: no file) and return the dashed grey lines and the y-limits."""
    import json
    from celebaflow import kid_baseline
    monkeypatch.setattr(kid_baseline, "DIR", tmp_path / "kid_baseline")
    if baseline is not None:
        (tmp_path / "kid_baseline").mkdir()
        json.dump({"kid": baseline}, open(tmp_path / "kid_baseline" / "blond_male.json", "w"))
    seen = {}
    monkeypatch.setattr(mix_by_w.plt, "close", lambda fig: seen.update(ax=fig.axes[0]))
    mix_by_w.plot_metric(_kid_cells(), "center", "kid", tmp_path / "kid.png", methods=["product"],
                         baseline=kid_baseline.load("blond_male"))
    ax = seen["ax"]
    return [ln for ln in ax.lines if ln.get_linestyle() == "--" and ln.get_color() == "#888888"], ax.get_ylim()


def test_baseline_line_drawn_and_axis_reaches_it(tmp_path, monkeypatch):
    lines, (lo, hi) = _dashed_grey_lines(monkeypatch, tmp_path, baseline=0.0005)
    assert len(lines) == 1 and lines[0].get_ydata()[0] == 0.5
    assert lo <= 0.5 <= hi
    assert lines[0].get_label() == "real training images (baseline)"


def test_no_baseline_file_draws_no_line(tmp_path, monkeypatch):
    lines, _ = _dashed_grey_lines(monkeypatch, tmp_path, baseline=None)
    assert lines == []
