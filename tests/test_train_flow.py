import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from celebaflow import train_flow


@pytest.fixture
def fake_data(tmp_path):
    rng = np.random.default_rng(0)
    n = 12
    np.savez(tmp_path / "fake.npz", images=rng.integers(0, 255, (n, 64, 64, 3), dtype=np.uint8),
             attrs=rng.random((n, 40)) < 0.3, split=np.zeros(n, int),
             attr_names=np.array([f"a{i}" for i in range(40)]), files=np.array([f"{i}.jpg" for i in range(n)]))
    pd.DataFrame({"subset": ["1-2", "3-4-5"], "cell": [3, 2]}).to_csv(tmp_path / "groups.csv", index=False)
    return tmp_path


def run(monkeypatch, *argv):
    small = ["--device", "cpu", "--steps", "2", "--batch", "4", "--ch", "32", "--warmup", "1", "--sample_every", "0",
             "--log_every", "1"]
    monkeypatch.setattr(sys, "argv", ["train_flow", *small, *argv])
    train_flow.main()


@pytest.mark.parametrize("design,extra", [("natural", []), ("balanced", []), ("separate", ["--attrs", "3,5"])])
def test_design_runs_from_stage1(fake_data, monkeypatch, design, extra):
    d = fake_data
    run(monkeypatch, "--data", str(d / "fake.npz"), "--out", str(d / "uncond"))
    out = d / design
    run(monkeypatch, "--data", str(d / "fake.npz"), "--out", str(out), "--design", design,
        "--groups", str(d / "groups.csv"), "--init", str(d / "uncond" / "ckpt.pt"), *extra)
    ck = torch.load(out / "ckpt.pt", map_location="cpu")
    assert ck["args"]["design"] == design and ck["step"] == 2
    assert ck["ema"]["yemb.weight"].shape[1] == 80
    summary = json.load(open(out / "labels_summary.json"))
    assert summary["design"] == design and abs(summary["frac_unconditional"] - 0.1) < 0.02
    from celebaflow.unet import load_ema
    model, _ = load_ema(out / "ckpt.pt", dev="cpu")
    assert model.n_labels == 80


def test_pool_training_writes_last(fake_data, monkeypatch):
    d = fake_data
    run(monkeypatch, "--data", str(d / "fake.npz"), "--out", str(d / "uncond"))
    np.savez(d / "pool.npz", ab=np.arange(0, 2), a_only=np.arange(2, 5), b_only=np.arange(5, 8), neither=np.arange(8, 12))
    np.savez(d / "val.npz", **{r: np.arange(3 * i, 3 * i + 2) for i, r in enumerate(["joint", "a_only", "b_only", "uncond"])})
    run(monkeypatch, "--data", str(d / "fake.npz"), "--out", str(d / "mix"), "--pool", str(d / "pool.npz"),
        "--val_sets", str(d / "val.npz"), "--val_every", "10", "--steps", "30", "--init", str(d / "uncond" / "ckpt.pt"))
    out = d / "mix"
    rows = [json.loads(line) for line in open(out / "val.jsonl")]
    assert [r["step"] for r in rows] == [10, 20, 30]
    assert not (out / "best.pt").exists()
    last = torch.load(out / "last.pt", map_location="cpu")
    assert last["step"] == 30 and last["args"]["pool"] == str(d / "pool.npz")
    from celebaflow.unet import load_ema
    model, _ = load_ema(out / "last.pt", dev="cpu")
    assert model.n_states == 4
