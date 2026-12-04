import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pytorch_fid.inception import InceptionV3

from celebA.classifier import load_classifier, predict
from celebA.data import ATTRS, CelebA64


class Inception:
    def __init__(self, dev="cuda"):
        self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def features(self, imgs, batch=500):
        feats = [self.net(imgs[i:i + batch].to(self.dev).float() / 255.0)[0].flatten(1).double().cpu()
                 for i in range(0, len(imgs), batch)]
        return torch.cat(feats).numpy()


def kid(f1, f2, n_sub=50, sub=1000, seed=0):
    """Kernel Inception Distance: unbiased MMD^2 with a cubic polynomial kernel, averaged over subsets."""
    rng = np.random.default_rng(seed)
    d, m = f1.shape[1], min(sub, len(f1), len(f2))
    vals = []
    for _ in range(n_sub):
        x, y = f1[rng.choice(len(f1), m, False)], f2[rng.choice(len(f2), m, False)]
        kxx, kyy, kxy = [(a @ b.T / d + 1) ** 3 for a, b in [(x, x), (y, y), (x, y)]]
        vals.append((kxx.sum() - np.trace(kxx) + kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="runs/celeba/samples")
    ap.add_argument("--classifier", default="celebA/checkpoints/classifier.pt")
    ap.add_argument("--data", default="data/celeba/celeba64.npz")
    ap.add_argument("--out", default="celebA/results.json")
    args = ap.parse_args()

    clf, names = load_classifier(args.classifier)
    k = [names.index(a) for a in ATTRS]
    inc = Inception()
    ds = CelebA64(args.data, "all")
    f_real = inc.features(ds.images[ds.labels().all(1) & ds.agrees()])

    results = {}
    for path in sorted(Path(args.samples).glob("*.pt")):
        x = torch.load(path)
        both = (predict(clf, x)[:, k] > 0.5).all(1).float().mean().item()
        results[path.stem] = {"frac_blond_male": both, "kid": kid(inc.features(x), f_real)}
        print(path.stem, results[path.stem], flush=True)
    json.dump(results, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
