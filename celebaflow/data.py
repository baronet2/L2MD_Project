"""CelebA at 64x64 held in memory, plus the two-label observation model used for stage 2.

The file is built by `python -m celebaflow.preprocess`.
Time convention (as in flowtoy): t=0 is N(0, I) noise, t=1 is data. Pixels are scaled to [-1, 1].
"""
from pathlib import Path

import numpy as np
import torch

SPLITS = {"train": 0, "val": 1, "test": 2}

# Stage-2 label pairs: (display name, CelebA attribute, required value) for each of the two labels.
PAIRS = {
    "blond_male": [("Blond", "Blond_Hair", True), ("Male", "Male", True)],
    "glasses_female": [("Glasses", "Eyeglasses", True), ("Female", "Male", False)],
}


def pair_names(pair):
    return [name for name, _, _ in PAIRS[pair]]


class CelebA64:
    """All of CelebA as uint8 tensors; `images` can be moved to the GPU once."""

    def __init__(self, path="data/celeba/celeba64.npz", split="train"):
        d = np.load(path, allow_pickle=False)
        self.keep = d["split"] == SPLITS[split] if split != "all" else np.ones(len(d["split"]), bool)
        self.images = torch.from_numpy(d["images"][self.keep]).permute(0, 3, 1, 2).contiguous()  # N,3,H,W uint8
        self.attrs = torch.from_numpy(d["attrs"][self.keep])
        self.attr_names = [str(n) for n in d["attr_names"]]
        self.files = d["files"][self.keep]
        self.probs_path = Path(path).with_name("clf_probs.npy")

    def __len__(self):
        return len(self.images)

    def attr(self, name):
        return self.attrs[:, self.attr_names.index(name)]

    def pair_labels(self, pair):
        """(N, 2) bool: the CelebA values of the two pair labels."""
        return torch.stack([self.attr(a) == v for _, a, v in PAIRS[pair]], 1)

    def pair_agrees(self, pair):
        """(N,) bool: the attribute classifier agrees with CelebA on both pair labels. CelebA's labels
        are noisy (e.g. about half of Blond_Hair & Male images are not visibly blond), so stage 2 drops
        the images where they disagree."""
        if not self.probs_path.exists():
            raise FileNotFoundError(f"{self.probs_path} missing: run python -m celebaflow.classifier --cache")
        probs = torch.from_numpy(np.load(self.probs_path)[self.keep]).float()
        k = [self.attr_names.index(a) for _, a, _ in PAIRS[pair]]
        return ((probs[:, k] > 0.5) == self.attrs[:, k]).all(1)


def to_float(x_uint8):
    return x_uint8.float() / 127.5 - 1.0


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def observed_labels(full, p_joint, generator=None):
    """Same rule as flowtoy.data.Mixture.observed_labels: an image with both labels reveals both
    with prob p_joint, otherwise one of them chosen uniformly at random. 0 = unknown."""
    full = full.float()
    multi = full.sum(1) > 1
    keep_all = torch.rand(len(full), generator=generator, device=full.device) < p_joint
    pick = torch.randint(0, 2, (len(full),), generator=generator, device=full.device)
    one = torch.nn.functional.one_hot(pick, 2).float()
    return torch.where((multi & ~keep_all)[:, None], one, full)


def cell_index(values):
    """(..., k) bool -> int64 cell number sum_i values[..., i] * 2**i. The only definition of cell order."""
    k = values.shape[-1]
    if isinstance(values, torch.Tensor):
        powers = 2 ** torch.arange(k, device=values.device)
        return (values.long() * powers).sum(-1)
    return (values.astype(np.int64) * 2 ** np.arange(k)).sum(-1)
