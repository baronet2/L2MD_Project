"""Image samplers. Reuses flowtoy's Euler integrator and naive CFG composition, which work for any
shape of x: a velocity fn has signature v(x, t) -> tensor like x."""
import torch

from flowtoy.sample import compose, euler  # noqa: F401  (compose re-exported for composition.py)


def model_velocity(model, y=None):
    """v(x, t) for fixed labels y: (L,) shared by all samples, or (N, L) for a batch of exactly N samples.
    y=None for a stage-1 model; zeros = unconditional."""
    def v(x, t):
        tt = torch.full((x.shape[0],), float(t), device=x.device)
        yy = None if y is None else y.expand(x.shape[0], -1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x, tt, yy).float()
    return v


def generate(vfn, x0, n_steps=100, batch=500):
    """Euler-sample from noise x0 with velocity fn vfn, `batch` samples at a time."""
    return torch.cat([euler(vfn, x0[i:i + batch], n_steps) for i in range(0, len(x0), batch)])
