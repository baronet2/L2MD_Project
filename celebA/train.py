import argparse
import copy
import time
from pathlib import Path

import torch
import torchvision.utils as vutils

from celebA.data import CelebA64, observed_labels, to_float
from celebA.model import UNet
from celebA.sample import generate


def ema_update(ema, model, decay):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - decay)


def label_data(ds, group_frac):
    """Clean images with their true (Blond, Male) labels and per-image sampling weights so that
    batches contain the groups (both, Blond only, Male only, neither) in the given fractions."""
    keep = ds.agrees()
    full = ds.labels()[keep]
    group = torch.where(full.all(1), 0, torch.where(full[:, 0], 1, torch.where(full[:, 1], 2, 3)))
    frac = torch.tensor([float(f) for f in group_frac.split(",")])
    weights = (frac / torch.bincount(group, minlength=4).clamp(min=1))[group]
    return ds.images[keep], full, weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/celeba/celeba64.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="stage-1 checkpoint; if set, fine-tune with labels")
    ap.add_argument("--p_joint", type=float, default=0.3)
    ap.add_argument("--group_frac", default="0.15,0.3,0.3,0.25")
    ap.add_argument("--p_drop_label", type=float, default=0.3)
    ap.add_argument("--p_drop_all", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--ckpt_every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev, labelled = "cuda", args.init is not None
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ds = CelebA64(args.data, "train")
    if labelled:
        images, full, weights = (t.to(dev) for t in label_data(ds, args.group_frac))
    else:
        images = ds.images.to(dev)
    print(f"{len(images)} training images", flush=True)

    model = UNet(2 if labelled else 0).to(dev)
    if labelled:
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location=dev)["ema"], strict=False)
        assert not unexpected and all(k.startswith("yemb") for k in missing), (missing, unexpected)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    step = 0
    if (out / "ckpt.pt").exists():
        ck = torch.load(out / "ckpt.pt", map_location=dev)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print("resumed at step", step, flush=True)
    fwd = torch.compile(model) if args.compile else model

    x0_fixed = torch.randn(64, 3, 64, 64, device=dev, generator=torch.Generator(device=dev).manual_seed(1234))
    y_fixed = None
    if labelled:  # rows of 16: uncond, Blond, Male, both
        y_fixed = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], device=dev, dtype=torch.float).repeat_interleave(16, 0)

    start, running = time.time(), 0.0
    model.train()
    while step < args.steps:
        if labelled:
            bi = torch.multinomial(weights, args.batch, replacement=True)
        else:
            bi = torch.randint(0, len(images), (args.batch,), device=dev)
        x1 = to_float(images[bi])
        flip = torch.rand(args.batch, device=dev) < 0.5
        x1 = torch.where(flip[:, None, None, None], x1.flip(3), x1)
        y = None
        if labelled:
            y = observed_labels(full[bi], args.p_joint)
            y = y * (torch.rand_like(y) >= args.p_drop_label)
            y = y * (torch.rand(args.batch, 1, device=dev) >= args.p_drop_all)
        x0 = torch.randn_like(x1)
        t = torch.rand(args.batch, device=dev)
        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * x1
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / args.warmup)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = fwd(xt, t, y)
        loss = ((pred.float() - (x1 - x0)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema_update(ema, model, min(args.ema, (1 + step) / (10 + step)))
        step += 1
        if step % 10 == 0:
            running += loss.item()

        if step % 1000 == 0:
            print(f"step {step:7d}  loss {running / 100:.4f}  {(time.time() - start) / 60:.1f} min", flush=True)
            running = 0.0
        if step % args.ckpt_every == 0 or step == args.steps:
            x = generate(ema, x0_fixed, y_fixed)
            vutils.save_image((x + 1) / 2, out / f"samples_{step:07d}.png", nrow=16)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step, "args": vars(args)}, out / "ckpt.pt.tmp")
            (out / "ckpt.pt.tmp").replace(out / "ckpt.pt")


if __name__ == "__main__":
    main()
