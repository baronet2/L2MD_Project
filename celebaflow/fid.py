"""Image-quality metrics (FID, KID on pytorch-fid Inception pool3 features) and the stage-1 report.

    python -m celebaflow.fid --ckpt runs/celeba/uncond/ema_step0100000.pt --n 10000 --n_steps 100
    python -m celebaflow.fid --report runs/celeba/uncond --out figures/celeba/stage1
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_fid.inception import InceptionV3
from scipy import linalg

from celebaflow.data import CelebA64, to_uint8
from celebaflow.sample import generate, model_velocity
from celebaflow.unet import load_ema


class Inception:
    def __init__(self, dev="cuda"):
        self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def features(self, imgs_uint8, batch=500):
        feats = []
        for i in range(0, len(imgs_uint8), batch):
            x = imgs_uint8[i:i + batch].to(self.dev).float() / 255.0
            feats.append(self.net(x)[0].squeeze(-1).squeeze(-1).double().cpu())
        return torch.cat(feats).numpy()


def stats(feats):
    return feats.mean(0), np.cov(feats, rowvar=False)


def ref_stats(inc, data, cache):
    if Path(cache).exists():
        d = np.load(cache)
        return d["mu"], d["sigma"]
    mu, sigma = stats(inc.features(CelebA64(data, "train").images))
    np.savez(cache, mu=mu, sigma=sigma)
    return mu, sigma


def frechet_distance(mu1, s1, mu2, s2):
    # pytorch_fid's version passes disp= to scipy.linalg.sqrtm, which newer scipy no longer accepts
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        eps = 1e-6 * np.eye(len(s1))
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def fid(inc, imgs_uint8, ref):
    mu, sigma = stats(inc.features(imgs_uint8))
    return frechet_distance(mu, sigma, *ref)


def kid(f1, f2, n_sub=50, sub=1000, seed=0):
    """Kernel Inception Distance (polynomial kernel, unbiased MMD^2), mean over random subsets.
    Unlike FID it is unbiased at small sample sizes, so it suits groups with few real images."""
    rng = np.random.default_rng(seed)
    d, m = f1.shape[1], min(sub, len(f1), len(f2))
    vals = []
    for _ in range(n_sub):
        x, y = f1[rng.choice(len(f1), m, False)], f2[rng.choice(len(f2), m, False)]
        kxx, kyy, kxy = [(a @ b.T / d + 1) ** 3 for a, b in [(x, x), (y, y), (x, y)]]
        vals.append((kxx.sum() - np.trace(kxx) + kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals))


def poly_kernel(a, b):
    return (a @ b.T / a.shape[1] + 1) ** 3


def mmd2_from_kernels(kxx, kyy, kxy):
    """Unbiased MMD^2: off-diagonal means of kxx and kyy minus 2 * mean(kxy)."""
    n, m = len(kxx), len(kyy)
    return (kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean()


def kid_full(f_gen, f_ref):
    """Unbiased MMD^2 (polynomial kernel) over all rows of both sets, which may differ in size."""
    kxx, kyy, kxy = poly_kernel(f_gen, f_gen), poly_kernel(f_ref, f_ref), poly_kernel(f_gen, f_ref)
    return float(mmd2_from_kernels(kxx, kyy, kxy))


def weighted_mmd2(kxx, kyy, kxy, c, d):
    """Unbiased MMD^2 of a resample in which row i of x appears c[i] times and row j of y appears d[j] times.
    Pairs of copies of the same row are excluded from the within-set means, like the diagonal in the unweighted
    estimator; otherwise every duplicated row adds its k(x, x) as if it were a pair of distinct points."""
    def within(k, w):
        return (w @ k @ w - (w * w) @ np.diag(k)) / (w.sum() ** 2 - (w * w).sum())
    return within(kxx, c) + within(kyy, d) - 2 * (c @ kxy @ d) / (c.sum() * d.sum())


def kid_bootstrap_se(f_gen, f_ref, n_boot=200, seed=0):
    """Standard deviation of kid_full over resamples of the reference rows (with replacement)."""
    rng = np.random.default_rng(seed)
    kxx, kyy, kxy = poly_kernel(f_gen, f_gen), poly_kernel(f_ref, f_ref), poly_kernel(f_gen, f_ref)
    ones = np.ones(len(f_gen))
    vals = []
    for _ in range(n_boot):
        d = np.bincount(rng.integers(0, len(f_ref), len(f_ref)), minlength=len(f_ref))
        vals.append(weighted_mmd2(kxx, kyy, kxy, ones, d))
    return float(np.std(vals, ddof=1))


def report(run, out):
    """Stage-1 sanity check: loss curve, FID over training, latest sample grid."""
    run, out = Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "figure.dpi": 130})

    log = [json.loads(line) for line in open(run / "log.jsonl")]
    step, loss = np.array([r["step"] for r in log]), np.array([r["loss"] for r in log])
    fids = [json.loads(line) for line in open(run / "fid.jsonl")] if (run / "fid.jsonl").exists() else []

    fig, axes = plt.subplots(1, 2 if fids else 1, figsize=(8.5 if fids else 4.5, 3.0), squeeze=False)
    ax = axes[0, 0]
    ax.plot(step, loss, lw=0.6, color="#a9c8ee")
    k = max(1, len(loss) // 50)
    smooth = np.convolve(loss, np.ones(k) / k, mode="valid")
    ax.plot(step[k - 1:], smooth, lw=1.8, color="#2a78d6", label=f"moving avg ({k} logs)")
    ax.set_xlabel("step")
    ax.set_ylabel("flow-matching loss")
    lo, hi = np.percentile(loss, [1, 99.5])
    ax.set_ylim(lo - 0.01, min(hi, loss[len(loss) // 20:].max()) + 0.01)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("stage 1: unconditional training loss")
    if fids:
        ax = axes[0, 1]
        for n_steps in sorted({f["n_steps"] for f in fids}):
            pts = sorted((f["step"], f["fid"]) for f in fids if f["n_steps"] == n_steps)
            ax.plot(*zip(*pts), marker="o", ms=4, lw=1.8, label=f"{n_steps} Euler steps")
            for s, v in pts:
                ax.annotate(f"{v:.1f}", (s, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)
        ax.set_xlabel("step")
        ax.set_ylabel(f"FID ({fids[0]['n']} samples vs train)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=7)
        ax.set_title("stage 1: FID (EMA weights)")
    fig.tight_layout()
    fig.savefig(out / "loss_fid.png")
    plt.close(fig)

    latest = sorted((run / "samples").glob("step*.png"))[-1]
    shutil.copy(latest, out / f"samples_{latest.stem}.png")
    print("wrote", out / "loss_fid.png", "and", out / f"samples_{latest.stem}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="EMA checkpoint to score")
    ap.add_argument("--report", help="stage-1 run directory to plot instead of scoring")
    ap.add_argument("--out", default="figures/celeba/stage1")
    ap.add_argument("--data", default="data/celeba/celeba64.npz")
    ap.add_argument("--ref", default="data/celeba/fid_train64.npz")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--n_steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.report:
        report(args.report, args.out)
        return

    inc = Inception()
    ref = ref_stats(inc, args.data, args.ref)
    model, ck = load_ema(args.ckpt)
    g = torch.Generator(device="cuda").manual_seed(args.seed)
    x0 = torch.randn(args.n, 3, 64, 64, device="cuda", generator=g)
    imgs = to_uint8(generate(model_velocity(model), x0, n_steps=args.n_steps))
    score = fid(inc, imgs, ref)
    print(f"step {ck['step']}  FID@{args.n} ({args.n_steps} Euler steps): {score:.2f}", flush=True)
    with open(Path(args.ckpt).parent / "fid.jsonl", "a") as f:
        f.write(json.dumps({"step": ck["step"], "n": args.n, "n_steps": args.n_steps, "fid": score}) + "\n")


if __name__ == "__main__":
    main()
