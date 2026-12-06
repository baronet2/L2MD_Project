"""Flow-matching training on CelebA 64x64. Two training modes:

Stage 1 (unconditional, no labels):
    python train_flow.py --out work/results/celeba/flow/uncond --compile
Pool mode (--pool): 4-state model on a composed pool with per-draw states. `last.pt` contains the final EMA weights:
    python train_flow.py --pool <pool>.npz --init <stage1 ckpt> --out ... --val_sets <dir>/val.npz

Resumes automatically from <out>/ckpt.pt.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.utils as vutils

from data import (CELL_WEIGHT, CELLS, STATE_PROBS, CelebA64, load_npz, open_xz, resolve,
                         to_float)
from sample_flow import generate, model_velocity, state_velocity
from unet import UNet

STAGE1_DEFAULTS = {"steps": 200000, "lr": 2e-4, "ema": 0.9999, "sample_every": 10000}
POOL_DEFAULTS = {"steps": 20000, "lr": 1e-4, "ema": 0.999, "sample_every": 5000}
VAL_ROLE_STATE = {"uncond": 0, "a_only": 1, "b_only": 2, "joint": 3}


def ema_update(ema, model, decay):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - decay)


def pool_batch(pool, batch, gen):
    """One batch of image indices drawn with replacement, weighted by cell, each with a state drawn from STATE_PROBS.
    pool: cell name -> tensor of image indices. Returns (image indices, states)."""
    idx = torch.cat([pool[c] for c in CELLS])
    cell_of_image = torch.cat([torch.full((len(pool[c]),), i) for i, c in enumerate(CELLS)])
    weights = torch.tensor([CELL_WEIGHT[c] for c in CELLS])[cell_of_image]
    pick = torch.multinomial(weights, batch, replacement=True, generator=gen)
    probs = torch.tensor([STATE_PROBS[c] for c in CELLS], dtype=torch.float)[cell_of_image[pick]]
    state = torch.multinomial(probs, 1, generator=gen).squeeze(1)
    return idx[pick], state


def val_loss(model, val_images, val_states, x0, t, batch=256):
    """Mean flow-matching loss of `model` per state, on fixed noise x0 and times t (one row per val image)."""
    losses = torch.zeros(len(val_images), device=val_images.device)
    with torch.no_grad():
        for i in range(0, len(losses), batch):
            s = slice(i, i + batch)
            x1, tt = to_float(val_images[s]), t[s]
            xt = (1 - tt[:, None, None, None]) * x0[s] + tt[:, None, None, None] * x1
            pred = model(xt, tt, val_states[s])
            losses[s] = ((pred - (x1 - x0[s])) ** 2).mean((1, 2, 3))
    return {k: float(losses[val_states == k].mean()) for k in range(4)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="work/data/celeba/celeba64.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="stage-1 checkpoint to fine-tune from")
    ap.add_argument("--pool", help="4-state composed pool (npz of image indices per cell)")
    ap.add_argument("--val_sets", default="work/results/celeba/mix/sets/val.npz")
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, help="default: STAGE1_DEFAULTS, or POOL_DEFAULTS with --pool")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, help="default: as --steps")
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--ema", type=float, help="default: as --steps")
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--sample_every", type=int, help="default: as --steps")
    ap.add_argument("--ckpt_every", type=int, default=5000)
    ap.add_argument("--snapshot_every", type=int, default=0, help="also keep EMA-only snapshots (for FID)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    for k, v in (POOL_DEFAULTS if args.pool else STAGE1_DEFAULTS).items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.init and not args.pool:
        ap.error("--init requires --pool")

    out = Path(args.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    dev = args.device
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.pool:
        images = torch.from_numpy(load_npz(args.data)["images"]).permute(0, 3, 1, 2).contiguous().to(dev)
        pool_file = load_npz(args.pool)
        pool = {c: torch.from_numpy(pool_file[c]) for c in CELLS}
        val = load_npz(args.val_sets)  # the role arrays hold global image indices
        val_idx = torch.cat([torch.from_numpy(val[r]) for r in VAL_ROLE_STATE])
        val_states = torch.cat([torch.full((len(val[r]),), s) for r, s in VAL_ROLE_STATE.items()]).to(dev)
        gv = torch.Generator().manual_seed(5)
        val_x0 = torch.randn(len(val_idx), 3, 64, 64, generator=gv).to(dev)
        val_t = torch.rand(len(val_idx), generator=gv).to(dev)
        val_images = images[val_idx.to(dev)]
        pool_gen = torch.Generator().manual_seed(args.seed)
    else:
        images = CelebA64(args.data, "train").images.to(dev)
    print(f"{len(images)} training images on {dev}", flush=True)

    model = UNet(n_states=4 if args.pool else 0, ch=args.ch, dropout=args.dropout).to(dev)
    if args.init:
        with open_xz(resolve(args.init)) as f:
            init_ema = torch.load(f, map_location=dev)["ema"]
        missing, unexpected = model.load_state_dict(init_ema, strict=False)
        assert not unexpected and all(k.startswith("yemb") for k in missing), (missing, unexpected)
        print("init from", args.init, "| new params:", missing, flush=True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)

    step = 0
    if (out / "ckpt.pt").exists():
        ck = torch.load(out / "ckpt.pt", map_location=dev)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print("resumed at step", step, flush=True)
    fwd = torch.compile(model) if args.compile else model

    g = torch.Generator(device=dev).manual_seed(1234)
    x0_fixed = torch.randn(64, 3, 64, 64, device=dev, generator=g)

    valf = open(out / "val.jsonl", "a")
    logf = open(out / "log.jsonl", "a")
    t_start, running, n_run = time.time(), 0.0, 0
    model.train()
    while step < args.steps:
        if args.pool:
            bi, state = pool_batch(pool, args.batch, pool_gen)
            bi, state = bi.to(dev), state.to(dev)
        else:
            bi = torch.randint(0, len(images), (args.batch,), device=dev)
        x1 = to_float(images[bi])
        flip = torch.rand(args.batch, device=dev) < 0.5
        x1 = torch.where(flip[:, None, None, None], x1.flip(3), x1)
        y = state if args.pool else None
        x0 = torch.randn_like(x1)
        t = torch.rand(args.batch, device=dev)
        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * x1
        for gr in opt.param_groups:
            gr["lr"] = args.lr * min(1.0, (step + 1) / args.warmup)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = fwd(xt, t, y)
        loss = ((pred.float() - (x1 - x0)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema_update(ema, model, min(args.ema, (1 + step) / (10 + step)))
        step += 1
        running += loss.item() if step % 10 == 0 else 0.0
        n_run += step % 10 == 0

        if step % args.log_every == 0:
            el = time.time() - t_start
            rec = {"step": step, "loss": running / max(n_run, 1), "gnorm": float(gnorm), "time": el}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"step {step:7d}  loss {rec['loss']:.4f}  gnorm {rec['gnorm']:.3f}  {el / 60:.1f} min", flush=True)
            running, n_run = 0.0, 0
        if args.sample_every and (step % args.sample_every == 0 or step == args.steps):
            if args.pool:  # rows of 16: states 0..3
                x = torch.cat([generate(state_velocity(ema, s), x0_fixed[16 * s:16 * s + 16], n_steps=100)
                               for s in range(4)])
            else:
                x = generate(model_velocity(ema), x0_fixed, n_steps=100)
            vutils.save_image((x + 1) / 2, out / "samples" / f"step{step:07d}.png", nrow=16)
        validated = bool(args.pool) and step % args.val_every == 0
        if validated:
            losses = val_loss(ema, val_images, val_states, val_x0, val_t)
            mean = float(np.mean(list(losses.values())))
            valf.write(json.dumps({"step": step, **{f"loss_{k}": v for k, v in losses.items()}, "mean": mean}) + "\n")
            valf.flush()
            print(f"step {step:7d}  val {mean:.4f}  per state {losses}", flush=True)
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step, "args": vars(args),}, out / "ckpt.pt.tmp")
            (out / "ckpt.pt.tmp").replace(out / "ckpt.pt")
        if args.snapshot_every and step % args.snapshot_every == 0:
            torch.save({"ema": ema.state_dict(), "step": step, "args": vars(args)}, out / f"ema_step{step:07d}.pt")
    if args.pool:
        torch.save({"ema": ema.state_dict(), "step": step, "args": vars(args)}, out / "last.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
