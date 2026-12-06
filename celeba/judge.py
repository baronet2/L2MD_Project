"""CLIP linear probes for the CelebA attribute pairs.

cell = 1*A + 2*B (0 neither, 1 A only, 2 B only, 3 AB), the same order as data.cell_index.

    python judge.py clip                              # Blond x Male probe -> work/results/celeba/judges/clip_probe
    python judge.py pair_probe --pairs black_smile,bangs_smile
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import DATA, PAIRS_ROOT, SPLITS, cells_of, load_split, load_npz, open_xz, pair_cols, resolve

JUDGES = Path("work/results/celeba/judges")


# ---- metrics and gate -------------------------------------------------------------------------------------------

def cell_metrics(pred_cell, true_cell):
    """Per-cell recall and precision (0 where a cell is never predicted), their mean recall as balanced_acc,
    the AB cell's recall and precision on their own, false_ab_rate[c] = P(pred = AB | true = c) for c in 0..2,
    and the 4x4 confusion counts (rows true, columns predicted)."""
    recall, precision = [], []
    for c in range(4):
        hit = ((pred_cell == c) & (true_cell == c)).sum()
        recall.append(float(hit / max((true_cell == c).sum(), 1)))
        precision.append(float(hit / max((pred_cell == c).sum(), 1)))
    false_ab_rate = [float(((pred_cell == 3) & (true_cell == c)).sum() / max((true_cell == c).sum(), 1))
                     for c in range(3)]
    confusion = [[int(((true_cell == t) & (pred_cell == p)).sum()) for p in range(4)] for t in range(4)]
    return {"balanced_acc": float(np.mean(recall)), "recall": recall, "precision": precision,
            "ab_recall": recall[3], "ab_precision": precision[3],
            "false_ab_rate": false_ab_rate, "confusion": confusion}


def passes_gate(metrics):
    return metrics["ab_recall"] >= 0.80 and metrics["balanced_acc"] >= 0.80


# ---- CLIP features and the linear probe -------------------------------------------------------------------------

# open_clip ViT-B-16, laion2b_s34b_b88k; compute nodes have no network, so this is a file path
CLIP_WEIGHTS = os.environ.get("CLIP_WEIGHTS", "/scratch/sl11412/.cache/clip/vitb16_laion2b.bin")
PROBE_C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1]


def load_clip(device):
    import open_clip  # imported here so the tests run without the package
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained=CLIP_WEIGHTS)
    return model.to(device).eval(), preprocess


@torch.no_grad()
def clip_features(images_uint8, model, preprocess, batch=500):
    """(N, D) L2-normalized image features. images_uint8: (N, 3, 64, 64); preprocess upsamples to 224 (bicubic)."""
    from PIL import Image
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(images_uint8), batch):
        hwc = np.asarray(images_uint8[i:i + batch]).transpose(0, 2, 3, 1)
        x = torch.stack([preprocess(Image.fromarray(im)) for im in hwc]).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f = model.encode_image(x)
        out.append(F.normalize(f.float(), dim=1).cpu())
    return torch.cat(out).numpy()


def probe_probs(f, W, b):
    return F.softmax(torch.as_tensor(f @ W + b), 1).numpy()


def fit_probe(f_train, cells_train, f_val, cells_val, max_iter=200):
    """Multinomial logistic regression with class-balanced loss weights. The penalty is ||W||^2 / (2 C N), as in
    scikit-learn, with C picked from PROBE_C_GRID by val balanced_acc. Returns numpy (W, b, C)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.as_tensor(f_train, dtype=torch.float32, device=device)
    y = torch.as_tensor(cells_train, device=device)
    class_weight = len(y) / (4 * torch.bincount(y, minlength=4).float())
    best_acc, best = -1.0, None
    for C in PROBE_C_GRID:
        W = torch.zeros(x.shape[1], 4, device=device, requires_grad=True)
        b = torch.zeros(4, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(x @ W + b, y, weight=class_weight) + W.pow(2).sum() / (2 * C * len(y))
            loss.backward()
            return loss

        opt.step(closure)
        W_np, b_np = W.detach().cpu().numpy(), b.detach().cpu().numpy()
        acc = cell_metrics(probe_probs(f_val, W_np, b_np).argmax(1), cells_val)["balanced_acc"]
        if acc > best_acc:
            best_acc, best = acc, (W_np, b_np, C)
    return best


def load_probe(folder):
    with open_xz(resolve(Path(folder) / "probe.pt")) as f:
        d = torch.load(f, weights_only=False)
    return d["W"], d["b"]


def load_clip_judge(probs_from_features):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = load_clip(device)
    return lambda imgs_uint8: probs_from_features(clip_features(imgs_uint8, model, preprocess))


def load_judge(name_or_folder):
    folder = Path(name_or_folder)
    if not folder.is_dir():
        folder = JUDGES / name_or_folder
    kind = (folder / "kind.txt").read_text().strip()
    if kind != "clip_probe":
        raise NotImplementedError(f"judge kind {kind!r} is not a known judge kind")
    W, b = load_probe(folder)
    return load_clip_judge(lambda f: probe_probs(f, W, b))


def run_clip():
    """Blond x Male probe on CLIP features of the train/val/test images (features cached under JUDGES/clip_feats)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = load_clip(device)
    feats, cells = {}, {}
    cache = JUDGES / "clip_feats"
    cache.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        images, cells[split] = load_split(split)
        path = cache / f"{split}.npy"
        if not resolve(path).exists():
            np.save(path, clip_features(images, model, preprocess).astype(np.float16))
        with open_xz(resolve(path)) as f:
            feats[split] = np.load(f).astype(np.float32)
        print(split, feats[split].shape, flush=True)

    W, b, C = fit_probe(feats["train"], cells["train"], feats["val"], cells["val"])
    metrics = {**cell_metrics(probe_probs(feats["val"], W, b).argmax(1), cells["val"]), "C": C}
    folder = JUDGES / "clip_probe"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"W": W, "b": b}, folder / "probe.pt")
    (folder / "val_metrics.json").write_text(json.dumps(metrics, indent=1))
    (folder / "kind.txt").write_text("clip_probe\n")
    print("clip_probe val", json.dumps(metrics), flush=True)


def run_pair_probe(pair, data_path=DATA):
    """Fit a CLIP probe for one pair on the cached features and write it under PAIRS_ROOT/judges/<pair>."""
    d = load_npz(data_path)
    cols = pair_cols(d["attr_names"], pair)
    feats, cells = {}, {}
    for split in ["train", "val"]:
        rows = np.nonzero(d["split"] == SPLITS[split])[0]
        with open_xz(resolve(JUDGES / "clip_feats" / f"{split}.npy")) as f:
            feats[split] = np.load(f).astype(np.float32)
        cells[split] = cells_of(d["attrs"][rows], cols)
        assert len(feats[split]) == len(rows)

    W, b, C = fit_probe(feats["train"], cells["train"], feats["val"], cells["val"])
    metrics = cell_metrics(probe_probs(feats["val"], W, b).argmax(1), cells["val"])
    train_ab = probe_probs(feats["train"][cells["train"] == 3], W, b).argmax(1)
    metrics = {**metrics, "C": C, "train_ab_rate": float((train_ab == 3).mean())}
    metrics["passes_gate"] = passes_gate(metrics)

    folder = PAIRS_ROOT / "judges" / pair
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"W": W, "b": b}, folder / "probe.pt")
    (folder / "kind.txt").write_text("clip_probe\n")
    (folder / "val_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(pair, json.dumps(metrics), flush=True)
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["clip", "pair_probe"])
    ap.add_argument("--pairs", default="")
    ap.add_argument("--data", default=str(DATA))
    args = ap.parse_args(argv)
    if args.command == "clip":
        run_clip()
    else:
        for pair in args.pairs.split(","):
            run_pair_probe(pair, args.data)


if __name__ == "__main__":
    main()
