import json

import numpy as np
import pandas as pd

from celebaflow import step3_full_plots as F
from test_step3_plots import GROUPS, cells, written


def test_hit_gap_and_figures(tmp_path):
    c = cells().assign(n_samples=1000)
    gaps = F.hit_gap(c)
    assert len(gaps) == len(c) // 2
    row = gaps.iloc[0]
    pick = c[(c.design == row.design) & (c.group == row.group) & (c.w == row.w)].set_index("method").hit_rate
    assert np.isclose(row.hit_diff, pick["joint"] - pick["product"])
    F.plot_hit_vs_kid_wrapped(c, "balanced", tmp_path / "a.png", ncols=1)
    F.plot_gap_by_group(gaps, GROUPS.assign(log_lift=[1.5, 0.05]), tmp_path / "b.png", w=4.0)
    assert written(tmp_path / "a.png") and written(tmp_path / "b.png")


def test_velocity(tmp_path):
    ts = np.linspace(0, 0.99, 10)
    rows = [{"design": d, "group": g.name, "kind": g.kind, "k": 2, "t": t, "method": m, "w": w,
             "relative": t, "cos": 1 - t, "single_cos": 0.1}
            for d in ("natural", "balanced") for g in GROUPS.itertuples() for m in ("product", "joint")
            for w in (1.0, 8.0) for t in ts]
    table = pd.DataFrame(rows)
    F.plot_velocity_terms(table, tmp_path / "v.png")
    assert written(tmp_path / "v.png")
    s = F.velocity_summary(table)
    assert np.isclose(s[("relative", "t<0.5")].iloc[0], ts[ts < 0.5].mean())


def test_repro_seeds(tmp_path):
    for name, scale in (("pair_bal_pj0.1", 1.0), ("pair_bal_pj0.1_s1", 1.1), ("pair_bal_pj0.1_s2", 0.9)):
        res = {"results": {f"{m} (w={w})": {"kid_vs_real_AB": 0.01 * w * scale, "categories": {"A & B": h * w}}
                           for m, h in (("naive A+B", 0.1), ("direct y={A,B}", 0.2)) for w in (1, 2, 4)}}
        (tmp_path / name).mkdir()
        json.dump(res, open(tmp_path / name / "results.json", "w"))
    table = F.repro_table(tmp_path)
    assert set(table.seed) == {0, 1, 2} and set(table.run) == {"pair_bal_pj0.1"}
    paired = F.repro_paired(table)
    assert np.isclose(paired.loc[("pair_bal_pj0.1", 2.0), "hit_diff_mean"], 0.2)
    F.plot_repro_seeds(table, tmp_path / "s.png")
    assert written(tmp_path / "s.png")
