import argparse
import time
from pathlib import Path

import torch

from data import Mixture
from model import VelocityMLP


def batch(mix, n, p_joint, p_drop_label, p_drop_all):
    x1, idx = mix.sample(n)
    y = mix.observed_labels(idx, p_joint)
    y = y * (torch.rand_like(y) >= p_drop_label)
    y = y * (torch.rand(n, 1) >= p_drop_all)
    x0 = torch.randn_like(x1)
    t = torch.rand(n)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    return xt, t, y, x1 - x0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p_ab", type=float, default=0.2)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--p_joint", type=float, default=0.1)
    ap.add_argument("--p_drop_label", type=float, default=0.3)
    ap.add_argument("--p_drop_all", type=float, default=0.1)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "model.pt"))
    args = ap.parse_args()

    torch.manual_seed(0)
    mix = Mixture(args.p_ab, args.sigma)
    model = VelocityMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    start, running = time.time(), 0.0
    for step in range(1, args.steps + 1):
        xt, t, y, target = batch(mix, args.batch, args.p_joint, args.p_drop_label, args.p_drop_all)
        loss = ((model(xt, t, y) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running += loss.item()
        if step % 2000 == 0:
            print(f"step {step:6d}  loss {running / 2000:.4f}  {time.time() - start:.0f}s", flush=True)
            running = 0.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.eval().state_dict(), "args": vars(args)}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
