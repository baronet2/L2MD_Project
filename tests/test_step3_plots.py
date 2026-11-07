import numpy as np
import pandas as pd
import torch

from celebaflow import step3_plots as P

GROUPS = pd.DataFrame({"name": ["A=1|B=0", "C=1|D=1"], "subset": ["3-7", "1-2"], "cell": [1, 3],
                       "kind": ["dependent", "independent"], "k": [2, 2]})


def cells():
    rng = np.random.default_rng(0)
    rows = [{"design": d, "group": g.name, "kind": g.kind, "k": 2, "method": m, "w": w,
             "hit_rate": rng.uniform(), "kid": rng.uniform(0, 0.02)}
            for d in ("natural", "balanced") for g in GROUPS.itertuples() for m in ("product", "joint")
            for w in (1.0, 4.0, 20.0)]
    return pd.DataFrame(rows)


def written(path):
    return path.exists() and path.stat().st_size > 1000


def test_attr_names_follow_subset_order():
    assert P.attr_names(GROUPS) == {3: "A", 7: "B", 1: "C", 2: "D"}
    assert P.group_label("A=1|B=0") == "A, not B"
    assert P.group_label("A=1|B=0|C=1") == "A, not B,\nC"


def test_cell_figures(tmp_path):
    c = cells()
    P.plot_hit_vs_kid(c, tmp_path / "1.png")
    P.plot_w_vs(c, "kid", "KID", tmp_path / "2.png")
    P.plot_design_summary(c, tmp_path / "6.png")
    assert all(written(tmp_path / f"{i}.png") for i in (1, 2, 6))


def test_trajectory_figures(tmp_path):
    ts = np.linspace(0, 1, 5)
    for d in ("balanced", "separate"):
        (tmp_path / d).mkdir()
        pd.DataFrame({"t": np.tile(ts, 2), "gap": 1.0, "guidance": 2.0, "relative": 0.5,
                      "group": np.repeat(GROUPS.name, 5)}).to_csv(tmp_path / d / "velocity_gap.csv", index=False)
    pd.DataFrame({"t": np.tile(ts, 3), "model": np.repeat(["P3", "P7", "J3-7"], 5), "mismatch": 1.0,
                  "guidance": 0.2, "group": "A=1|B=0", "method": "product"}).to_csv(
        tmp_path / "separate" / "uncond_mismatch.csv", index=False)
    P.plot_velocity_gap(tmp_path, tmp_path / "5.png")
    P.plot_uncond_mismatch(tmp_path / "separate" / "uncond_mismatch.csv", P.attr_names(GROUPS), tmp_path / "7.png")
    assert written(tmp_path / "5.png") and written(tmp_path / "7.png")


def test_grid(tmp_path):
    img = lambda: torch.randint(0, 256, (16, 3, 64, 64), dtype=torch.uint8)
    grids = {"real": img()}
    for w in ("1", "4"):
        grids.update({f"product_w{w}": img(), f"joint_w{w}": img(), f"single3_w{w}": img(), f"single7_w{w}": img()})
    P.plot_grid(grids, "A=1|B=0", P.attr_names(GROUPS), tmp_path / "g.png")
    assert written(tmp_path / "g.png")


def test_switch(tmp_path):
    rows = [{"group": g, "w": 8.0, "schedule": s, "tau": tau, "hit_rate": 0.5 + 0.1 * tau}
            for g in ("A=1|B=0", "C=1|D=1") for s, taus in (("joint_early", (0.0, 0.5, 1.0)), ("joint_late", (0.5,)))
            for tau in taus]
    P.plot_switch(pd.DataFrame(rows), tmp_path / "s.png")
    assert written(tmp_path / "s.png")


def test_repro(tmp_path):
    res = {"results": {f"{m} (w={w})": {"kid_vs_real_AB": 0.01 * w, "categories": {"A & B": 0.2 * w}}
                       for m in ("naive A+B", "direct y={A,B}") for w in (1, 2, 4)} | {"uncond": {}}}
    assert P.repro_curves(res)["joint"] == [(0.01, 0.2, 1.0), (0.02, 0.4, 2.0), (0.04, 0.8, 4.0)]
    P.plot_repro([("a", res, res), ("b", res, res)], tmp_path / "r.png")
    assert written(tmp_path / "r.png")
