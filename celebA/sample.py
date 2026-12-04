import argparse
from pathlib import Path

import torch
import torchvision.utils as vutils

from celebA.data import to_uint8
from celebA.model import load_flow

WEIGHTS = (1, 2, 4)


def euler(v, x0, n_steps=100):
    x, dt = x0.clone(), 1.0 / n_steps
    for i in range(n_steps):
        x = x + dt * v(x, i * dt)
    return x


def model_velocity(model, y=None):
    def v(x, t):
        tt = torch.full((x.shape[0],), float(t), device=x.device)
        yy = None if y is None else (y if y.dim() == 2 else y.expand(x.shape[0], -1))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x, tt, yy).float()
    return v


def compose(v_uncond, v_conds, weights):
    """Naive composition: v_u + sum_i w_i (v_i - v_u)."""
    def v(x, t):
        vu = v_uncond(x, t)
        return vu + sum(w * (vc(x, t) - vu) for vc, w in zip(v_conds, weights))
    return v


def generate(model, x0, y=None, n_steps=100, v=None, batch=500):
    """Euler-sample from x0 with model(., y) or a given velocity v; y may be per-sample (N, L)."""
    was_training = model.training
    model.eval()
    out = []
    for i in range(0, len(x0), batch):
        f = v or model_velocity(model, None if y is None else (y[i:i + batch] if y.dim() == 2 else y))
        out.append(euler(f, x0[i:i + batch], n_steps))
    model.train(was_training)
    return torch.cat(out)


def methods(model):
    """Unconditional, naive composition v_u + w (v_Blond - v_u) + w (v_Male - v_u), and joint v_u + w (v_both - v_u)."""
    y = lambda a, b: torch.tensor([a, b], dtype=torch.float, device="cuda")
    vu, va, vb, vab = (model_velocity(model, y(*c)) for c in [(0, 0), (1, 0), (0, 1), (1, 1)])
    out = {"uncond": vu}
    out |= {f"naive_w{w}": compose(vu, [va, vb], [w, w]) for w in WEIGHTS}
    out |= {f"joint_w{w}": vab if w == 1 else compose(vu, [vab], [w]) for w in WEIGHTS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="celebA/checkpoints/flow.pt")
    ap.add_argument("--out", default="runs/celeba/samples")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--n_steps", type=int, default=100)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_flow(args.ckpt)
    x0 = torch.randn(args.n, 3, 64, 64, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    for name, v in methods(model).items():
        x = to_uint8(generate(model, x0, v=v, n_steps=args.n_steps)).cpu()
        torch.save(x, out / f"{name}.pt")
        vutils.save_image(x[:64].float() / 255, out / f"{name}.png", nrow=8)
        print("sampled", name, flush=True)


if __name__ == "__main__":
    main()
