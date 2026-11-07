"""Is the step-2 control's teacher sharper on train images than on held-out ones?

The control labels were sampled independently per attribute from the t = 1 `celeba` classifier (the teacher).
If the teacher fits train better than val/test, its train-split labels nearly copy the CelebA labels, with their
cross-attribute correlation, while its val/test labels are noisier. The control classifier would then be trained
and tested on different label distributions. Measured per teacher and split:
- accuracy of the teacher's p > 0.5 against the CelebA labels, and its mean binary entropy;
- attenuation: mean over attribute pairs of |phi(sampled labels)| / mean |phi(CelebA labels)| on the same images,
  phi the correlation of two binary labels. 1 = sampled labels keep all of the real labels' correlation.
  Each split is subsampled to the size of the smallest one: sample |phi| has a noise floor that grows as N
  shrinks, which would otherwise raise val/test attenuation for reasons unrelated to the teacher.

    python -m celebaflow.control_check     # writes figures/celeba/independence/control_check.json
"""
import argparse
import json

import numpy as np
import torch

from celebaflow.classifier import load_classifier, predict, sample_ci_labels
from celebaflow.data import SPLITS


def binary_entropy(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def mean_abs_phi(labels):
    """Mean |correlation| over all attribute pairs of an (N, 40) binary label matrix."""
    c = np.corrcoef(labels.astype(np.float64), rowvar=False)
    upper = np.triu_indices_from(c, k=1)
    return float(np.nanmean(np.abs(c[upper])))


def split_stats(probs, sampled, real):
    real_phi = mean_abs_phi(real)
    return {"n": len(real), "accuracy": float(((probs > 0.5) == real).mean()),
            "mean_entropy": float(binary_entropy(probs).mean()),
            "mean_abs_phi_real": real_phi, "mean_abs_phi_sampled": mean_abs_phi(sampled),
            "attenuation": mean_abs_phi(sampled) / real_phi}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/celeba/celeba64.npz")
    p.add_argument("--control_labels", default="results/celeba/classifiers/ci_labels_{split}.npy")
    p.add_argument("--out", default="figures/celeba/independence/control_check.json")
    args = p.parse_args()

    d = np.load(args.data)
    images = torch.from_numpy(d["images"]).permute(0, 3, 1, 2).contiguous()
    attrs, split = d["attrs"].astype(bool), d["split"]
    n_min = min(int((split == s).sum()) for s in SPLITS.values())
    rng = np.random.default_rng(0)
    rows = {name: np.sort(rng.choice((split == s).sum(), n_min, replace=False)) for name, s in SPLITS.items()}
    result = {}
    for teacher in ("celeba", "celeba_aug"):
        net, layout, _ = load_classifier(teacher, 1.0)
        probs = predict(net, layout, images).cpu().numpy()
        result[teacher] = {}
        for name, seed in (("train", 0), ("val", 1), ("test", 2)):
            keep = np.nonzero(split == SPLITS[name])[0][rows[name]]       # the same images for both teachers
            # celeba is the control's actual teacher: use the labels step 2 trained and tested on
            sampled = (np.load(args.control_labels.format(split=name))[rows[name]] if teacher == "celeba"
                       else sample_ci_labels(probs[keep], seed))
            assert sampled.shape == attrs[keep].shape
            result[teacher][name] = split_stats(probs[keep], sampled, attrs[keep])
            print(teacher, name, json.dumps(result[teacher][name]), flush=True)
    json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
