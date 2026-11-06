"""Raw CelebA -> one in-memory-friendly file of 64x64 images and attributes.

    python -m celebaflow.preprocess --src data/celeba --out data/celeba/celeba64.npz

Images: 178x218 aligned crops -> center 140x140 -> 64x64 (Lanczos), stored as uint8 NHWC.
The image zip is read directly, so it never has to be unpacked.
"""
import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def preprocess(src, out, crop=140, res=64):
    src = Path(src)
    attr = pd.read_csv(src / "list_attr_celeba.txt", sep=r"\s+", skiprows=1)
    split = pd.read_csv(src / "list_eval_partition.txt", sep=r"\s+", header=None, index_col=0)[1]
    files = attr.index.tolist()
    imgs = np.empty((len(files), res, res, 3), np.uint8)
    z = zipfile.ZipFile(src / "img_align_celeba.zip")
    for i, f in enumerate(files):
        im = Image.open(io.BytesIO(z.read("img_align_celeba/" + f))).convert("RGB")
        w, h = im.size
        left, top = (w - crop) // 2, (h - crop) // 2
        imgs[i] = np.asarray(im.crop((left, top, left + crop, top + crop)).resize((res, res), Image.LANCZOS))
        if i % 20000 == 0:
            print(f"{i}/{len(files)}", flush=True)
    np.savez(out, images=imgs, attrs=(attr.values == 1), attr_names=np.array(attr.columns, dtype=str),
             split=split.loc[files].values.astype(np.int8), files=np.array(files, dtype=str))
    print("saved", out, imgs.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/celeba")
    ap.add_argument("--out", default="data/celeba/celeba64.npz")
    args = ap.parse_args()
    preprocess(args.src, args.out)


if __name__ == "__main__":
    main()
