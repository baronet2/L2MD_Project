"""Flow-matching training on CelebA 64x64.

Stage 1 (unconditional, no labels):
    python -m celebaflow.train_flow --out runs/celeba/uncond --compile
Stage 2 (fine-tune with a label pair, flowtoy-style partial label observation; STAGE2_DEFAULTS apply):
    python -m celebaflow.train_flow --pair blond_male --clean --compile --init runs/celeba/uncond/ckpt.pt \
        --out runs/celeba/blond_male_pj0.1 --p_joint 0.1

Stage 2 labels are fixed per image (a fixed, partially labelled dataset): an image with both labels
shows both with prob p_joint, otherwise one at random. For classifier-free guidance, each shown label
is then dropped with prob p_drop_label and all labels with prob p_drop_all, resampled every batch.

Step 3 (80-dim literal labels, see conditions.py), one of three exposure designs:
    python -m celebaflow.train_flow --design natural --init <stage1 ckpt> --out ... --steps 30000
    python -m celebaflow.train_flow --design balanced --init <stage1 ckpt> --out ... --steps 30000
    python -m celebaflow.train_flow --design separate --attrs 17,28 --init <stage1 ckpt> --out ... --steps 10000
Stage 2 on a composed pool with per-draw labels (4-state model, last.pt = EMA at the end; see slurm/jobs/mix_train.sh):
    python -m celebaflow.train_flow --pool results/celeba/mix/sets/<name>.npz --init <stage1 ckpt> --out ...
Resumes automatically from <out>/ckpt.pt.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.utils as vutils

from celebaflow.conditions import (cfg_dropout, group_literals, make_y, reveal_balanced, reveal_fixed,
                                   reveal_natural)
from celebaflow.data import CelebA64, observed_labels, to_float
from celebaflow.sample import generate, model_velocity
from celebaflow.guidance_mix import state_velocity
from celebaflow.unet import UNet

STAGE1_DEFAULTS = {"steps": 200000, "lr": 2e-4, "ema": 0.9999, "sample_every": 10000}
STAGE2_DEFAULTS = {"steps": 20000, "lr": 1e-4, "ema": 0.999, "sample_every": 5000}


def ema_update(ema, model, decay):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - decay)


def build_labels(ds, args):
    """Returns (index of kept training images, their true pair labels, their fixed observed labels,
    per-image batch sampling weights, summary dict)."""
    g = torch.Generator().manual_seed(args.seed)
    full = ds.pair_labels(args.pair)
    keep = ds.pair_agrees(args.pair) if args.clean else torch.ones(len(full), dtype=torch.bool)
    full = full[keep]
    obs = observed_labels(full, args.p_joint, g)
    both = full.all(1)
    group = torch.where(both, 0, torch.where(full[:, 0], 1, torch.where(full[:, 1], 2, 3)))  # AB, A, B, neither
    if args.group_frac:
        frac = torch.tensor([float(f) for f in args.group_frac.split(",")])
        weights = (frac / torch.bincount(group, minlength=4).clamp(min=1))[group]
    else:
        weights = torch.ones(len(full))
    summary = {
        "n_images": int(keep.sum()), "n_true_A": int(full[:, 0].sum()), "n_true_B": int(full[:, 1].sum()),
        "n_true_AB": int(both.sum()), "n_shown_AB": int((obs.sum(1) == 2).sum()),
        "p_AB_given_A": float(both.sum() / full[:, 0].sum()), "p_AB_given_B": float(both.sum() / full[:, 1].sum()),
        "sampled_frac_AB_A_B_neither": [round(float(weights[group == k].sum() / weights.sum()), 4) for k in range(4)],
    }
    return keep.nonzero().squeeze(1), full, obs, weights, summary


VAL_ROLE_STATE = {"uncond": 0, "a_only": 1, "b_only": 2, "joint": 3}

CELLS = ("ab", "a_only", "b_only", "neither")
CELL_WEIGHT = {"ab": 3, "a_only": 1, "b_only": 1, "neither": 0.1}
# P(state | cell) over states (null, A, B, AB). A and B learn p(x | blond), p(x | male) exactly because 3 * 0.3 = 1 * 0.9.
STATE_PROBS = {"ab": (0.1, 0.3, 0.3, 0.3), "a_only": (0.1, 0.9, 0, 0), "b_only": (0.1, 0, 0.9, 0), "neither": (1, 0, 0, 0)}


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


def step3_label_fn(args, subsets):
    """attrs (B, 40) bool on the CPU -> y (B, 80) for this design, after CFG dropout."""
    attr_ids = tuple(int(a) for a in args.attrs.split(",")) if args.attrs else None

    def labels(attrs):
        if args.design == "natural":
            y = reveal_natural(attrs)
        elif args.design == "balanced":
            y = reveal_balanced(attrs, subsets)
        else:
            y = reveal_fixed(attrs, attr_ids)
        return cfg_dropout(y, args.p_uncond)
    return labels


def exposure_summary(labels, attrs, subsets, n=100_000):
    """Fraction of training examples that reveal exactly each evaluated attribute subset, exactly each
    single attribute of their union, and nothing; estimated from n draws of the label sampler."""
    known = labels(attrs[torch.randint(len(attrs), (n,))])[:, :40].bool()
    summary = {"frac_unconditional": float((~known.any(1)).float().mean())}
    for s in subsets:
        mask = torch.zeros(40, dtype=torch.bool)
        mask[list(s)] = True
        summary["frac_exact_" + "-".join(map(str, s))] = float((known == mask).all(1).float().mean())
    singles = known[known.sum(1) == 1].float().sum(0) / n
    for a in sorted({a for s in subsets for a in s}):
        summary[f"frac_single_{a}"] = float(singles[a])
    return summary


def preview_labels(groups, attrs=None, n_rows=4):
    """y for the preview grid, 16 samples per row: unconditional, then up to n_rows - 1 group conditions
    (restricted to `attrs` for a separate-design model)."""
    conds = []
    for row in groups.itertuples():
        lits = {a: v for a, v in group_literals(row.subset, row.cell).items() if attrs is None or a in attrs}
        if lits and lits not in conds:
            conds.append(lits)
    ys = [make_y({})] + [make_y(c) for c in conds[:n_rows - 1]]
    return torch.stack(ys).repeat_interleave(16, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/celeba/celeba64.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pair", default=None, help="stage 2 label pair; omit for stage 1")
    ap.add_argument("--init", default=None, help="stage-1 checkpoint to fine-tune from")
    ap.add_argument("--p_joint", type=float, default=0.1)
    ap.add_argument("--group_frac", default=None,
                    help="batch fractions of AB,A-only,B-only,neither images, e.g. 0.1,0.3,0.3,0.3 (default: as in the data)")
    ap.add_argument("--resample_obs", action="store_true",
                    help="redraw which labels an AB image reveals every batch (flowtoy rule) instead of fixing them")
    ap.add_argument("--clean", action="store_true", help="drop images where classifier and CelebA disagree on the pair")
    ap.add_argument("--pool", help="4-state composed pool (count_sets npz); label dropout flags are ignored")
    ap.add_argument("--val_sets", default="results/celeba/mix/sets/val.npz")
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--design", choices=["natural", "balanced", "separate"], help="step-3 exposure design")
    ap.add_argument("--groups", default="figures/celeba/step3/groups_small.csv", help="step 3: the evaluated groups")
    ap.add_argument("--attrs", help="design separate: the attributes this model is conditioned on, e.g. 17,28")
    ap.add_argument("--p_uncond", type=float, default=0.1, help="step 3: fraction of fully unconditional examples")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--p_drop_label", type=float, default=0.3)
    ap.add_argument("--p_drop_all", type=float, default=0.1)
    ap.add_argument("--steps", type=int, help="default: STAGE1/STAGE2_DEFAULTS")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, help="default: STAGE1/STAGE2_DEFAULTS")
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--ema", type=float, help="default: STAGE1/STAGE2_DEFAULTS")
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--sample_every", type=int, help="default: STAGE1/STAGE2_DEFAULTS")
    ap.add_argument("--ckpt_every", type=int, default=5000)
    ap.add_argument("--snapshot_every", type=int, default=0, help="also keep EMA-only snapshots (for FID)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert (args.design == "separate") == bool(args.attrs), "--attrs goes with --design separate"
    for k, v in (STAGE2_DEFAULTS if args.pair or args.design or args.pool else STAGE1_DEFAULTS).items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    out = Path(args.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    dev = args.device
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ds = CelebA64(args.data, "train")
    n_labels = 2 if args.pair else 80 if args.design else 0
    if args.pair:
        idx, full, obs, weights, summary = build_labels(ds, args)
        print("labels:", json.dumps(summary), flush=True)
        json.dump(summary, open(out / "labels_summary.json", "w"), indent=2)
        images, full, obs, weights = ds.images[idx].to(dev), full.to(dev), obs.to(dev), weights.to(dev)
    elif args.pool:
        images = torch.from_numpy(np.load(args.data)["images"]).permute(0, 3, 1, 2).contiguous().to(dev)
        pool_file = np.load(args.pool)
        pool = {c: torch.from_numpy(pool_file[c]) for c in CELLS}
        val = np.load(args.val_sets)  # the role arrays hold global image indices
        val_idx = torch.cat([torch.from_numpy(val[r]) for r in VAL_ROLE_STATE])
        val_states = torch.cat([torch.full((len(val[r]),), s) for r, s in VAL_ROLE_STATE.items()]).to(dev)
        gv = torch.Generator().manual_seed(5)
        val_x0 = torch.randn(len(val_idx), 3, 64, 64, generator=gv).to(dev)
        val_t = torch.rand(len(val_idx), generator=gv).to(dev)
        val_images = images[val_idx.to(dev)]
        pool_gen = torch.Generator().manual_seed(args.seed)
    else:
        images = ds.images.to(dev)
    if args.design:
        groups = pd.read_csv(args.groups)
        subsets = sorted({tuple(int(a) for a in s.split("-")) for s in groups.subset})
        step3_labels = step3_label_fn(args, subsets)
        summary = {"design": args.design, "attrs": args.attrs, "batch": args.batch, "steps": args.steps,
                   **exposure_summary(step3_labels, ds.attrs, subsets)}
        print("labels:", json.dumps(summary), flush=True)
        json.dump(summary, open(out / "labels_summary.json", "w"), indent=2)
    print(f"{len(images)} training images on {dev}", flush=True)

    model = UNet(n_labels, 4 if args.pool else 0, ch=args.ch, dropout=args.dropout).to(dev)
    if args.init:
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location=dev)["ema"], strict=False)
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
    y_fixed = None
    if args.pair:  # rows of 16: uncond, A, B, A&B
        y_fixed = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], device=dev, dtype=torch.float).repeat_interleave(16, 0)
    if args.design:
        attrs = {int(a) for a in args.attrs.split(",")} if args.attrs else None
        y_fixed = preview_labels(groups, attrs).to(dev)
        x0_fixed = x0_fixed[:len(y_fixed)]

    valf = open(out / "val.jsonl", "a")
    logf = open(out / "log.jsonl", "a")
    t_start, running, n_run = time.time(), 0.0, 0
    model.train()
    while step < args.steps:
        if args.pool:
            bi, state = pool_batch(pool, args.batch, pool_gen)
            bi, state = bi.to(dev), state.to(dev)
        elif args.pair:
            bi = torch.multinomial(weights, args.batch, replacement=True)
        else:
            bi = torch.randint(0, len(images), (args.batch,), device=dev)
        x1 = to_float(images[bi])
        flip = torch.rand(args.batch, device=dev) < 0.5
        x1 = torch.where(flip[:, None, None, None], x1.flip(3), x1)
        y = None
        if args.pair:
            y = observed_labels(full[bi], args.p_joint) if args.resample_obs else obs[bi]
            y = y * (torch.rand_like(y) >= args.p_drop_label)
            y = y * (torch.rand(args.batch, 1, device=dev) >= args.p_drop_all)
        if args.design:
            y = step3_labels(ds.attrs[bi.cpu()]).to(dev)
        if args.pool:
            y = state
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
                x = generate(model_velocity(ema, y_fixed), x0_fixed, n_steps=100)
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
