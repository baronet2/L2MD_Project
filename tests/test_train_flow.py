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


ROLES = ("joint", "a_only", "b_only", "uncond")
STATE = {"uncond": 0, "a_only": 1, "b_only": 2, "joint": 3}


@pytest.fixture
def sets_run(fake_data, monkeypatch):
    """A stage-1 checkpoint plus train/val role sets over the 12 fake images; returns a function that
    runs --sets training up to the given step count."""
    d = fake_data
    run(monkeypatch, "--data", str(d / "fake.npz"), "--out", str(d / "uncond"))
    np.savez(d / "sets.npz", **{r: np.arange(3 * i, 3 * i + 3) for i, r in enumerate(ROLES)})
    np.savez(d / "val.npz", **{r: np.arange(3 * i, 3 * i + 2) for i, r in enumerate(ROLES)})

    def go(steps):
        run(monkeypatch, "--data", str(d / "fake.npz"), "--out", str(d / "mix"), "--sets", str(d / "sets.npz"),
            "--val_sets", str(d / "val.npz"), "--val_every", "10", "--ckpt_every", "1000", "--steps", str(steps),
            "--init", str(d / "uncond" / "ckpt.pt"))
    return go


def test_set_batch_fixed_slots():
    roles = {r: torch.arange(100 * i, 100 * i + 100) for i, r in enumerate(ROLES)}
    idx, state = train_flow.set_batch(roles, 64, torch.Generator().manual_seed(0))
    assert idx.shape == state.shape == (256,)
    for r in ROLES:
        in_slot = state == STATE[r]
        assert in_slot.sum() == 64
        assert torch.isin(idx[in_slot], roles[r]).all()


def test_sets_training_writes_best(fake_data, sets_run):
    sets_run(30)
    out = fake_data / "mix"
    rows = [json.loads(line) for line in open(out / "val.jsonl")]
    assert [r["step"] for r in rows] == [10, 20, 30]
    for r in rows:
        assert abs(r["mean"] - np.mean([r[f"loss_{k}"] for k in range(4)])) < 1e-9
    best = torch.load(out / "best.pt", map_location="cpu")
    assert best["args"]["sets"] == str(fake_data / "sets.npz")
    assert best["step"] == rows[int(np.argmin([r["mean"] for r in rows]))]["step"]
    ck = torch.load(out / "ckpt.pt", map_location="cpu")
    assert ck["best_val"] == min(r["mean"] for r in rows) and ck["best_step"] == best["step"]
    from celebaflow.unet import load_ema
    model, _ = load_ema(out / "best.pt", dev="cpu")
    assert model.n_states == 4


def test_resume_keeps_best(fake_data, sets_run, monkeypatch):
    out = fake_data / "mix"
    sets_run(20)
    before = (out / "best.pt").read_bytes()
    best_val = torch.load(out / "ckpt.pt", map_location="cpu")["best_val"]

    calls = []

    def worse(model, images, states, x0, t):
        calls.append(1)
        return {k: best_val + len(calls) for k in range(4)}
    monkeypatch.setattr(train_flow, "val_loss", worse)
    sets_run(30)
    assert len(calls) == 1
    assert (out / "best.pt").read_bytes() == before
    assert torch.load(out / "ckpt.pt", map_location="cpu")["best_val"] == best_val

    monkeypatch.setattr(train_flow, "val_loss", lambda *a: {k: 0.0 for k in range(4)})
    sets_run(40)
    assert torch.load(out / "best.pt", map_location="cpu")["step"] == 40
    assert torch.load(out / "ckpt.pt", map_location="cpu")["best_val"] == 0.0
