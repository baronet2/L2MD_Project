"""Judges for the Blond_Hair (A) x Male (B) cell: metrics, a prior-tuned product rule, and the selection rule.

cell = 1*A + 2*B (0 neither, 1 A only, 2 B only, 3 AB), the same order as data.cell_index.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from celebaflow.classifier import augment, load_classifier, make_classifier, predict
from celebaflow.data import SPLITS, cell_index, to_float

JUDGES = Path("results/celeba/judges")
BLOND, MALE = 9, 20


def cells_of(attrs, cols=(BLOND, MALE)):
    return cell_index(attrs[:, list(cols)])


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


def cell_probs(p_blond, p_male):
    """(N, 4) cell probabilities from the two attribute probabilities, treated as independent."""
    return np.stack([(1 - p_blond) * (1 - p_male), p_blond * (1 - p_male),
                     (1 - p_blond) * p_male, p_blond * p_male], 1)


def product_rule(p_blond, p_male, prior):
    return (cell_probs(p_blond, p_male) * prior).argmax(1)


def fit_prior(p_blond, p_male, true_cell):
    """Grid search over log-priors of cells 1..3 (cell 0 fixed at 1) for the best balanced accuracy.
    Ties go to the first grid point found."""
    grid = np.arange(-4, 4.5, 0.5)
    best, best_prior = -1.0, None
    for logs in itertools.product(grid, repeat=3):
        prior = np.exp([0.0, *logs])
        acc = cell_metrics(product_rule(p_blond, p_male, prior), true_cell)["balanced_acc"]
        if acc > best:
            best, best_prior = acc, prior
    return best_prior


def select_judge(val_metrics):
    """Name with the best balanced_acc among those with AB recall >= 0.80 and false_ab_rate <= 0.10 for each
    of the cells 0, 1, 2, else None. Precision is not part of the rule (AB is 0.9% of the data)."""
    passing = {n: m for n, m in val_metrics.items()
               if m["ab_recall"] >= 0.80 and max(m["false_ab_rate"]) <= 0.10}
    return max(passing, key=lambda n: passing[n]["balanced_acc"]) if passing else None


class Judge:
    """Callable: (N, 3, 64, 64) uint8 images -> (N, 4) cell probabilities."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, imgs_uint8):
        return self.fn(imgs_uint8)


def load_judge(name_or_folder):
    folder = Path(name_or_folder)
    if not folder.is_dir():
        folder = JUDGES / name_or_folder
    kind = (folder / "kind.txt").read_text().strip()
    if kind == "prior_rule":
        return load_prior_rule(folder)
    if kind == "fourway":
        return load_fourway(folder)
    if kind == "clip_probe":
        W, b = load_probe(folder)
        return load_clip_judge(lambda f: probe_probs(f, W, b))
    if kind == "clip_zeroshot":
        text_feats = torch.load(folder / "text_feats.pt").numpy()
        return load_clip_judge(lambda f: zero_shot(f, text_feats))
    raise NotImplementedError(f"judge kind {kind!r} is not a known judge kind")


def load_prior_rule(folder):
    prior = np.load(folder / "prior.npy")
    net, layout, _ = load_classifier("celeba_aug", 1.0)

    def fn(imgs_uint8):
        p = predict(net, layout, torch.as_tensor(imgs_uint8)).cpu().numpy()
        probs = cell_probs(p[:, BLOND], p[:, MALE]) * prior
        return probs / probs.sum(1, keepdims=True)

    return Judge(fn)


@torch.no_grad()
def fourway_probs(net, imgs_uint8, device, batch=1000):
    net.eval()
    out = []
    for i in range(0, len(imgs_uint8), batch):
        x = to_float(imgs_uint8[i:i + batch].to(device))
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = net(x)
        out.append(F.softmax(logits.float(), 1).cpu())
    return torch.cat(out).numpy()


def train_fourway(images_train, cells_train, images_val, cells_val, out, steps=20000, batch=256, lr=1e-3,
                  val_every=1000, seed=0):
    """Train a 4-way cell classifier on class-balanced batches (batch/4 images per cell, drawn uniformly within
    the cell). images_*: uint8 tensors (N, 3, 64, 64); cells_*: int arrays in 0..3. Keeps the checkpoint with the
    best val balanced_acc over the whole val split; returns its metrics."""
    assert batch % 4 == 0, batch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    members = [np.nonzero(cells_train == c)[0] for c in range(4)]
    assert all(len(m) > 0 for m in members), [len(m) for m in members]
    images_train = images_train.to(device)
    labels = torch.as_tensor(cells_train, device=device)

    net = make_classifier(4).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    best, best_metrics = -1.0, None
    for step in range(1, steps + 1):
        net.train()
        idx = torch.as_tensor(np.concatenate([rng.choice(m, batch // 4) for m in members]), device=device)
        x = augment(to_float(images_train[idx]))
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = net(x)
        loss = F.cross_entropy(logits.float(), labels[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % val_every == 0 or step == steps:
            metrics = cell_metrics(fourway_probs(net, images_val, device).argmax(1), cells_val)
            print(json.dumps({"step": step, "loss": round(loss.item(), 4), "balanced_acc": metrics["balanced_acc"],
                              "ab_recall": metrics["ab_recall"], "ab_precision": metrics["ab_precision"]}),
                  flush=True)
            if metrics["balanced_acc"] > best:
                best, best_metrics = metrics["balanced_acc"], {**metrics, "step": step}
                torch.save(net.state_dict(), out / "net.pt")
                (out / "val_metrics.json").write_text(json.dumps(best_metrics, indent=1))
    (out / "kind.txt").write_text("fourway\n")
    return best_metrics


def load_fourway(folder):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = make_classifier(4)
    net.load_state_dict(torch.load(folder / "net.pt", map_location="cpu"))
    net.to(device).eval()
    return Judge(lambda imgs_uint8: fourway_probs(net, torch.as_tensor(imgs_uint8), device))


CLIP_WEIGHTS = "/scratch/sl11412/.cache/clip/vitb16_laion2b.bin"  # laion2b_s34b_b88k, downloaded on the login node
PROMPTS = ["a photo of a woman who does not have blond hair", "a photo of a woman with blond hair",
           "a photo of a man who does not have blond hair", "a photo of a man with blond hair"]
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
    d = torch.load(folder / "probe.pt", weights_only=False)
    return d["W"], d["b"]


def zero_shot(f, text_feats):
    """Cell probabilities from image-text similarity; 100 is CLIP's learned logit scale."""
    return F.softmax(torch.as_tensor(100.0 * f @ text_feats.T), 1).numpy()


def load_clip_judge(probs_from_features):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = load_clip(device)
    return Judge(lambda imgs_uint8: probs_from_features(clip_features(imgs_uint8, model, preprocess)))


def run_clip():
    import open_clip
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = load_clip(device)
    feats, cells = {}, {}
    cache = JUDGES / "clip_feats"
    cache.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        images, cells[split] = load_split(split)
        path = cache / f"{split}.npy"
        if not path.exists():
            np.save(path, clip_features(images, model, preprocess).astype(np.float16))
        feats[split] = np.load(path).astype(np.float32)
        print(split, feats[split].shape, flush=True)

    W, b, C = fit_probe(feats["train"], cells["train"], feats["val"], cells["val"])
    metrics = {**cell_metrics(probe_probs(feats["val"], W, b).argmax(1), cells["val"]), "C": C}
    folder = JUDGES / "clip_probe"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"W": W, "b": b}, folder / "probe.pt")
    (folder / "val_metrics.json").write_text(json.dumps(metrics, indent=1))
    (folder / "kind.txt").write_text("clip_probe\n")
    print("clip_probe val", json.dumps(metrics), flush=True)

    with torch.no_grad():
        tokens = open_clip.get_tokenizer("ViT-B-16")(PROMPTS).to(device)
        text_feats = F.normalize(model.encode_text(tokens).float(), dim=1).cpu()
    metrics = cell_metrics(zero_shot(feats["val"], text_feats.numpy()).argmax(1), cells["val"])
    folder = JUDGES / "clip_zeroshot"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(text_feats, folder / "text_feats.pt")
    (folder / "val_metrics.json").write_text(json.dumps(metrics, indent=1))
    (folder / "kind.txt").write_text("clip_zeroshot\n")
    print("clip_zeroshot val", json.dumps(metrics), flush=True)


def passes_gate(metrics):
    return metrics["ab_recall"] >= 0.85 and metrics["balanced_acc"] >= 0.85


def run_pair_probe(pair, data_path="data/celeba/celeba64.npz"):
    """Fit a CLIP probe for one pair on the cached features and write it under pair_sets.ROOT/judges/<pair>."""
    from celebaflow import pair_sets  # pair_sets imports this module

    d = np.load(data_path)
    cols = pair_sets.pair_cols(d["attr_names"], pair)
    feats, cells = {}, {}
    for split in ["train", "val"]:
        rows = np.nonzero(d["split"] == SPLITS[split])[0]
        feats[split] = np.load(JUDGES / "clip_feats" / f"{split}.npy").astype(np.float32)
        cells[split] = cells_of(d["attrs"][rows], cols)
        assert len(feats[split]) == len(rows)

    W, b, C = fit_probe(feats["train"], cells["train"], feats["val"], cells["val"])
    metrics = cell_metrics(probe_probs(feats["val"], W, b).argmax(1), cells["val"])
    train_ab = probe_probs(feats["train"][cells["train"] == 3], W, b).argmax(1)
    metrics = {**metrics, "C": C, "train_ab_rate": float((train_ab == 3).mean())}
    metrics["passes_gate"] = passes_gate(metrics)

    folder = pair_sets.ROOT / "judges" / pair
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"W": W, "b": b}, folder / "probe.pt")
    (folder / "kind.txt").write_text("clip_probe\n")
    (folder / "val_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(pair, json.dumps(metrics), flush=True)
    return metrics


def load_split(split, path="data/celeba/celeba64.npz", cols=(BLOND, MALE)):
    d = np.load(path)
    rows = np.nonzero(d["split"] == SPLITS[split])[0]
    images = torch.from_numpy(d["images"][rows]).permute(0, 3, 1, 2).contiguous()
    return images, cells_of(d["attrs"][rows], cols)


def label_noise_grid(images, out_png, title, max_images=64, seed=0):
    """Save up to max_images of the (N, 3, 64, 64) uint8 images, 8 per row, chosen with a fixed seed.
    The title may use {shown} and {total}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_total = len(images)
    shown = np.sort(np.random.default_rng(seed).permutation(n_total)[:max_images])
    cols = 8
    rows = max((len(shown) + cols - 1) // cols, 1)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.2 + 0.5), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), shown):
        ax.imshow(np.asarray(images[i]).transpose(1, 2, 0))
    fig.suptitle(title.format(shown=len(shown), total=n_total), fontsize=10)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def celeba_aug_attr_probs(imgs_uint8):
    net, layout, _ = load_classifier("celeba_aug", 1.0)
    p = predict(net, layout, torch.as_tensor(imgs_uint8)).cpu().numpy()
    return p[:, BLOND], p[:, MALE]


def fit_prior_rule(images_val, cells_val):
    """Fit the prior_rule candidate's prior on val and save it."""
    p_blond, p_male = celeba_aug_attr_probs(images_val)
    folder = JUDGES / "prior_rule"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "prior.npy", fit_prior(p_blond, p_male, cells_val))
    (folder / "kind.txt").write_text("prior_rule\n")


def predicted_cells(judge, images):
    return np.asarray(judge(images)).argmax(1)


def run_select(candidates=("prior_rule", "fourway", "clip_probe", "clip_zeroshot"), fig_dir="figures/celeba/mix"):
    images_val, cells_val = load_split("val")
    images_test, cells_test = load_split("test")
    fit_prior_rule(images_val, cells_val)

    judges, val_metrics, test_metrics = {}, {}, {}
    for name in candidates:
        if not (JUDGES / name / "kind.txt").exists():
            print(f"skipping {name}: no {JUDGES / name / 'kind.txt'}", flush=True)
            continue
        judges[name] = load_judge(name)
        val_metrics[name] = cell_metrics(predicted_cells(judges[name], images_val), cells_val)
        test_metrics[name] = cell_metrics(predicted_cells(judges[name], images_test), cells_test)

    selected = select_judge(val_metrics)
    (JUDGES / "selection.json").write_text(json.dumps(
        {"val": val_metrics, "test": test_metrics, "selected": selected}, indent=1))
    print(f"{'candidate':15s} {'split':5s} {'bal_acc':>8s} {'AB_rec':>7s} {'AB_prec':>8s}  false_ab_rate[0,1,2]")
    for name in val_metrics:
        for split, metrics in (("val", val_metrics), ("test", test_metrics)):
            m = metrics[name]
            print(f"{name:15s} {split:5s} {m['balanced_acc']:8.3f} {m['ab_recall']:7.3f} {m['ab_precision']:8.3f}  "
                  + " ".join(f"{r:.3f}" for r in m["false_ab_rate"]))

    selected_file = JUDGES / "selected.txt"
    selected_file.unlink(missing_ok=True)
    if selected is None:
        print("no candidate has val AB recall >= 0.80 and false_ab_rate <= 0.10 in each of cells 0, 1, 2; "
              "nothing selected", flush=True)
        return
    selected_file.write_text(selected + "\n")
    print(f"selected: {selected}")

    judge = judges[selected]
    images_train, cells_train = load_split("train")
    train_ab = predicted_cells(judge, images_train[cells_train == 3]) == 3
    print(f"AB rate of {selected}: train {train_ab.mean():.3f} (n={len(train_ab)}), "
          f"val {val_metrics[selected]['ab_recall']:.3f}, test {test_metrics[selected]['ab_recall']:.3f}")

    pred_val = predicted_cells(judge, images_val)
    label_noise_grid(images_val[(cells_val == 3) & (pred_val != 3)], Path(fig_dir) / "judge_rejected_val_ab.png",
                     "Val blond men the judge rejects ({shown} shown / {total} total)")
    label_noise_grid(images_val[(cells_val != 3) & (pred_val == 3)], Path(fig_dir) / "judge_false_ab_val.png",
                     "Val non-blond-men the judge calls AB ({shown} shown / {total} total)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["fourway", "clip", "select", "pair_probe"])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--pairs", default="")
    args = p.parse_args()
    if args.command == "pair_probe":
        for pair in args.pairs.split(","):
            run_pair_probe(pair)
        return
    if args.command == "clip":
        run_clip()
        return
    if args.command == "select":
        run_select()
        return
    images_train, cells_train = load_split("train")
    images_val, cells_val = load_split("val")
    best = train_fourway(images_train, cells_train, images_val, cells_val, JUDGES / "fourway", steps=args.steps)
    print("best val", json.dumps(best))


if __name__ == "__main__":
    main()
