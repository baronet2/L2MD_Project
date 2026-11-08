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


def test_matched_kid_gap():
    # joint lies 0.1 above product at every KID on the w >= 2 branch; the w = 1 point is ignored
    rows = [{"design": "balanced", "group": "g", "kind": "dependent", "k": 2, "method": m, "w": w,
             "kid": kid, "hit_rate": kid * 10 + (0.1 if m == "joint" else 0.0) + (0.5 if w == 1 else 0.0)}
            for m in ("product", "joint") for w, kid in ((1.0, 0.03), (2.0, 0.01), (4.0, 0.02), (8.0, 0.04))]
    s = F.matched_kid_gap(pd.DataFrame(rows))
    assert np.isclose(s.matched_gap.iloc[0], 0.1)


def test_kind_contrast_exact_permutation():
    s = pd.DataFrame({"design": "b", "group": list("abcdef"), "matched_gap": [3, 2, 1, 0, 0, 0],
                      "kind": ["dependent"] * 3 + ["independent"] * 3})
    r = F.kind_contrast(s).iloc[0]
    assert np.isclose(r.contrast, 2.0)
    assert np.isclose(r.p_permutation, 2 / 20)      # only this split and its mirror reach |2|


def test_equal_w_gap():
    gaps = pd.DataFrame({"design": "b", "group": "g", "kind": "dependent", "k": 2,
                         "w": [1.0, 2.0, 4.0, 8.0, 12.0, 20.0], "hit_diff": [9, 0.1, 0.2, -0.1, 0.2, 9],
                         "kid_diff": [9, 0.0, 0.01, 0.0, 0.03, 9]})
    r = F.equal_w_gap(gaps, pd.DataFrame({"name": ["g"], "log_lift": [1.5]})).iloc[0]
    assert np.isclose(r.mean_gap, 0.1) and np.isclose(r.mean_kid_diff, 0.01)   # w = 1 and 20 left out
    assert (r.n_joint_ahead, r.n_w, r.log_lift) == (3, 4, 1.5)
