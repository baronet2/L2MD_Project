import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

SPLITS = {"train": 0, "val": 1, "test": 2}
ATTRS = ["Blond_Hair", "Male"]


def preprocess(src, out, crop=140, res=64):
    """Aligned 178x218 crops -> centre 140x140 -> 64x64, stored as uint8."""
    src = Path(src)
    attr = pd.read_csv(src / "list_attr_celeba.txt", sep=r"\s+", skiprows=1)
    split = pd.read_csv(src / "list_eval_partition.txt", sep=r"\s+", header=None, index_col=0)[1]
    files = attr.index.tolist()
    imgs = np.empty((len(files), res, res, 3), np.uint8)
    z = zipfile.ZipFile(src / "img_align_celeba.zip")
    for i, f in enumerate(files):
        im = Image.open(io.BytesIO(z.read("img_align_celeba/" + f))).convert("RGB")
        w, h = im.size
        l, t = (w - crop) // 2, (h - crop) // 2
        imgs[i] = np.asarray(im.crop((l, t, l + crop, t + crop)).resize((res, res), Image.LANCZOS))
    np.savez(out, images=imgs, attrs=(attr.values == 1), attr_names=np.array(attr.columns, dtype=str),
             split=split.loc[files].values.astype(np.int8))
    print("saved", out, imgs.shape)


class CelebA64:
    def __init__(self, path="data/celeba/celeba64.npz", split="train"):
        d = np.load(path)
        keep = d["split"] == SPLITS[split] if split != "all" else np.ones(len(d["split"]), bool)
        self.images = torch.from_numpy(d["images"][keep]).permute(0, 3, 1, 2).contiguous()
        self.attrs = torch.from_numpy(d["attrs"][keep])
        self.attr_names = [str(n) for n in d["attr_names"]]
        probs = Path(path).with_name("clf_probs.npy")
        self.clf_probs = torch.from_numpy(np.load(probs)[keep]).float() if probs.exists() else None

    def labels(self):
        """(N, 2) bool CelebA labels for Blond and Male."""
        return self.attrs[:, [self.attr_names.index(a) for a in ATTRS]]

    def agrees(self):
        """Classifier and CelebA agree on both labels (CelebA's Blond_Hair is noisy)."""
        k = [self.attr_names.index(a) for a in ATTRS]
        return ((self.clf_probs[:, k] > 0.5) == self.attrs[:, k]).all(1)


def to_float(x):
    return x.float() / 127.5 - 1.0


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def observed_labels(full, p_joint):
    """An image with both labels shows both with prob p_joint, otherwise one at random. 0 = unknown."""
    full = full.float()
    keep_all = torch.rand(len(full), device=full.device) < p_joint
    one = torch.nn.functional.one_hot(torch.randint(0, 2, (len(full),), device=full.device), 2).float()
    return torch.where(((full.sum(1) > 1) & ~keep_all)[:, None], one, full)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/celeba")
    ap.add_argument("--out", default="data/celeba/celeba64.npz")
    args = ap.parse_args()
    preprocess(args.src, args.out)
