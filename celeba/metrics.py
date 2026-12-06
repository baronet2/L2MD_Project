"""Sample-quality and attribute metrics: Inception features, KID estimators, nearest-neighbour ratio, the
P(A) / P(B) / P(A, B) shares, and the real-image KID baseline.

    python metrics.py kid-baseline        # GPU; writes work/results/celeba/kid_baseline/<pair>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from data import DATA, PAIRS, load_npz, load_split, pair_cols


class Inception:
    """pytorch-fid Inception pool3 (2048-d) features of uint8 images (N, 3, H, W)."""

    def __init__(self, dev="cuda"):
        from pytorch_fid.inception import InceptionV3  # imported here so the numpy metrics need no pytorch_fid
        self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def features(self, imgs_uint8, batch=500):
        feats = []
        for i in range(0, len(imgs_uint8), batch):
            x = imgs_uint8[i:i + batch].to(self.dev).float() / 255.0
            feats.append(self.net(x)[0].squeeze(-1).squeeze(-1).double().cpu())
        return torch.cat(feats).numpy()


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


def kid_subsets(f1, f2, n_sub=50, sub=1000, seed=0):
    """Kernel Inception Distance: unbiased MMD^2 with a cubic polynomial kernel, averaged over random subsets.
    This is the estimator behind Ethan's poster numbers; keep it unchanged so they reproduce."""
    rng = np.random.default_rng(seed)
    d, m = f1.shape[1], min(sub, len(f1), len(f2))
    vals = []
    for _ in range(n_sub):
        x, y = f1[rng.choice(len(f1), m, False)], f2[rng.choice(len(f2), m, False)]
        kxx, kyy, kxy = [(a @ b.T / d + 1) ** 3 for a, b in [(x, x), (y, y), (x, y)]]
        vals.append((kxx.sum() - np.trace(kxx) + kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals))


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


def nn_ratio(f_samples, f_train_joint, f_val_ab):
    """Median over samples of the distance to the nearest joint training image, divided by the same
    median for the val AB images. Near 0 means the samples copy training images."""
    def median_nn(f):
        d = torch.cdist(torch.as_tensor(f), torch.as_tensor(f_train_joint))
        return d.min(1).values.median().item()
    return median_nn(f_samples) / median_nn(f_val_ab)


def attr_shares(probs):
    """(P(A), P(B), P(A, B)) of (N, 4) cell probabilities: the shares of images whose argmax cell
    (cell = 1*A + 2*B) contains A, contains B, or is AB."""
    cell = probs.argmax(1)
    return float(np.isin(cell, (1, 3)).mean()), float(np.isin(cell, (2, 3)).mean()), float((cell == 3).mean())


# ---- real-image KID baseline ------------------------------------------------------------------------------------
# KID of real training images against the test reference: the floor for every test-KID figure. The training side
# is the AB-cell training images (at most KID_BASELINE_N_MAX, a seeded draw, to match the 1000 generated samples);
# the reference is the test-split AB images, as in the pair evaluation.

KID_BASELINE_DIR = Path("work/results/celeba/kid_baseline")
KID_BASELINE_N_MAX = 1000
KID_BASELINE_SEED = 0
AB = 3


def kid_baseline_load(pair):
    """The cached baseline KID (raw, not x1e3) for a pair, or None when it has not been computed."""
    path = KID_BASELINE_DIR / f"{pair}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)["kid"]


def kid_baseline_compute(pair, inception, data_path=DATA):
    cols = pair_cols(load_npz(data_path)["attr_names"], pair)
    train, train_cells = load_split("train", data_path, cols)
    test, test_cells = load_split("test", data_path, cols)
    train, test = train[train_cells == AB], test[test_cells == AB]
    if len(train) > KID_BASELINE_N_MAX:
        rng = np.random.default_rng(KID_BASELINE_SEED)
        train = train[np.sort(rng.choice(len(train), KID_BASELINE_N_MAX, replace=False))]
    kid = kid_full(inception.features(train), inception.features(test))
    return dict(kid=kid, n_train=len(train), n_test_ref=len(test), seed=KID_BASELINE_SEED)


def main():
    if sys.argv[1:] != ["kid-baseline"]:
        raise SystemExit("usage: python metrics.py kid-baseline")
    inception = Inception("cuda")
    KID_BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    for pair in PAIRS:
        result = kid_baseline_compute(pair, inception)
        with open(KID_BASELINE_DIR / f"{pair}.json", "w") as f:
            json.dump(result, f, indent=1)
        print(pair, result, flush=True)


if __name__ == "__main__":
    main()
