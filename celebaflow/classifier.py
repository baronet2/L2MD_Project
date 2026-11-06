"""Attribute classifiers at fixed noise levels t, each with single and joint outputs.

One ResNet-50 per t sees x_t = (1-t) x0 + t x1 (t=1 is the clean image). Every model has
  - 40 single outputs: p(attribute | x_t), whose product is the "product" estimate of a group, and
  - joint outputs: for each selected attribute subset, a softmax over its 2^k cells (value patterns),
    the "joint" estimate.
All models train in one process on one GPU; each step draws one batch of images and one noise draw,
and every model trains on that batch noised to its own t. The t=1 model is also the attribute judge.

    python -m celebaflow.classifier --name celeba --ts 0.2,0.4,0.6,0.8,0.9,1.0   # --heads sample1000 by default
    python -m celebaflow.classifier --name celeba --cache                 # t=1 probabilities -> data/celeba/clf_probs.npy
    python -m celebaflow.classifier --name celeba --sample_ci_labels out.npy --split train --seed 0
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from celebaflow.data import SPLITS, cell_index, to_float

RUNS = Path("results/celeba/classifiers")


class HeadLayout:
    """Where each output lives in the logit vector: 40 singles, then per k the joint cells of each subset."""

    def __init__(self, subsets, n_attr=40):
        self.subsets = {int(k): np.asarray(v, dtype=np.int64) for k, v in subsets.items()}
        self.n_attr = n_attr
        self.n_logits = n_attr + sum(len(v) * 2 ** k for k, v in self.subsets.items())

    def split(self, logits):
        single, joint, start = logits[:, :self.n_attr], {}, self.n_attr
        for k, subs in self.subsets.items():
            size = len(subs) * 2 ** k
            joint[k] = logits[:, start:start + size].reshape(len(logits), len(subs), 2 ** k)
            start += size
        return single, joint

    def to_json(self):
        return json.dumps({"n_attr": self.n_attr, "subsets": {k: v.tolist() for k, v in self.subsets.items()}})

    @staticmethod
    def from_json(s):
        d = json.loads(s)
        return HeadLayout(d["subsets"], d["n_attr"])


def select_subsets(table, n_attr=40, heads="full", n_quad_top=1000, n_quad_random=1000, seed=0):
    """Attribute subsets that get joint outputs, from the step-1 table (columns k, subset, log_lift).
    heads="none": no joint outputs. "pairs": all pairs. "sample<N>": N random subsets per k among those with a
    frequent cell. "full": all pairs and triples; for quadruples (too many for one output layer) the n_quad_top
    subsets whose frequent cells have the largest |log lift|, plus n_quad_random others with a frequent cell."""
    if heads == "none":
        return {}
    if heads == "pairs":
        return {2: np.array(list(itertools.combinations(range(n_attr), 2)))}
    if heads.startswith("sample"):
        n, rng, out = int(heads[len("sample"):]), np.random.default_rng(seed), {}
        for k, t in table.groupby("k"):
            subs = t.subset.unique()
            pick = sorted(rng.choice(len(subs), min(n, len(subs)), replace=False))
            out[int(k)] = np.array([[int(a) for a in subs[i].split("-")] for i in pick])
        return out
    assert heads == "full", heads
    out = {k: np.array(list(itertools.combinations(range(n_attr), k))) for k in (2, 3)}
    quads = table[table.k == 4].assign(abs_lift=lambda d: d.log_lift.abs())
    by_subset = quads.groupby("subset").abs_lift.max().sort_values(ascending=False)
    top = list(by_subset.index[:n_quad_top])
    rest = list(by_subset.index[n_quad_top:])
    rng = np.random.default_rng(seed)
    rand = [rest[i] for i in rng.choice(len(rest), min(n_quad_random, len(rest)), replace=False)]
    if top + rand:
        out[4] = np.array([[int(a) for a in s.split("-")] for s in top + rand])
    return out


def make_classifier(n_logits):
    net = torchvision.models.resnet50(num_classes=n_logits)
    net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)  # 64x64 input: keep resolution early
    net.maxpool = nn.Identity()
    return net


def noisy(x1, t, x0):
    return (1 - t) * x0 + t * x1


def augment(x, max_shift=4):
    """Per image: random left-right flip and a random shift of up to max_shift pixels (edges replicated).
    Without it the clean (t=1) classifier memorises the training images; noise already augments t<1.
    A flip is invertible, so labels independent given the image stay independent given the flipped image."""
    b, _, h, w = x.shape
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    padded = F.pad(x, (max_shift,) * 4, mode="replicate")
    dy, dx = torch.randint(0, 2 * max_shift + 1, (2, b), device=x.device)
    rows = (torch.arange(h, device=x.device)[None] + dy[:, None])[:, :, None]    # (B, H, 1)
    cols = (torch.arange(w, device=x.device)[None] + dx[:, None])[:, None, :]    # (B, 1, W)
    out = padded.permute(0, 2, 3, 1)[torch.arange(b, device=x.device)[:, None, None], rows, cols]  # (B, H, W, C)
    return out.permute(0, 3, 1, 2).contiguous()


def loss_parts(logits, attrs, layout):
    """{"single": BCE over the 40 single outputs, "k<k>": mean cross-entropy of the size-k joint outputs
    on the image's true cell}."""
    single, joint = layout.split(logits.float())
    parts = {"single": F.binary_cross_entropy_with_logits(single, attrs.float())}
    for k, subs in layout.subsets.items():
        cells = cell_index(attrs[:, torch.as_tensor(subs, device=attrs.device)])  # (B, S_k)
        parts[f"k{k}"] = F.cross_entropy(joint[k].reshape(-1, 2 ** k), cells.reshape(-1))
    return parts


def loss_fn(logits, attrs, layout):
    return sum(loss_parts(logits, attrs, layout).values())


def log_probs(logits, layout):
    """Single log-probs (B, 40, 2) as [log p(attr=0), log p(attr=1)], and joint log-probs per k."""
    single, joint = layout.split(logits.float())
    single_lp = torch.stack([F.logsigmoid(-single), F.logsigmoid(single)], -1)
    return single_lp, {k: F.log_softmax(v, -1) for k, v in joint.items()}


def product_cell_log_probs(single_lp, subs):
    """log of prod_i p(attribute subs[i] = bit i of the cell): (N, S, 2^k) from single log-probs (N, 40, 2)."""
    k = subs.shape[1]
    lp_sub = single_lp[:, torch.as_tensor(subs, device=single_lp.device)]           # (N, S, k, 2)
    cells = [sum(lp_sub[:, :, i, (c >> i) & 1] for i in range(k)) for c in range(2 ** k)]
    return torch.stack(cells, -1)


@torch.no_grad()
def accuracy_metrics(logits, attrs, layout):
    """Single outputs: mean accuracy and balanced accuracy over attributes (balanced only where both classes
    occur) against an always-majority baseline. Joint outputs per k: how often the exact value pattern of an
    attribute subset is predicted, by the joint head and by the product of single outputs, against always
    predicting each subset's most common pattern."""
    single_lp, joint_lp = log_probs(logits, layout)
    pred, y = single_lp[..., 1] > single_lp[..., 0], attrs.bool()
    pos, neg = y.float().sum(0), (~y).float().sum(0)
    tpr = ((pred & y).float().sum(0) / pos).cpu().numpy()
    tnr = ((~pred & ~y).float().sum(0) / neg).cpu().numpy()
    both = ((pos > 0) & (neg > 0)).cpu().numpy()
    out = {"single_acc": (pred == y).float().mean().item(),
           "single_balanced_acc": float(((tpr + tnr) / 2)[both].mean()),
           "single_majority_acc": torch.maximum(pos, neg).div(len(y)).mean().item(),
           "per_attr_acc": (pred == y).float().mean(0).tolist(),
           "per_attr_balanced_acc": [float(b) if ok else None for b, ok in zip((tpr + tnr) / 2, both)],
           "per_attr_positive_rate": pos.div(len(y)).tolist()}
    for k, subs in layout.subsets.items():
        cells = cell_index(y[:, torch.as_tensor(subs, device=y.device)])                 # (N, S)
        majority = torch.stack([torch.bincount(cells[:, s], minlength=2 ** k).max() for s in range(len(subs))])
        out[f"k{k}"] = {"joint_acc": (joint_lp[k].argmax(-1) == cells).float().mean().item(),
                        "product_acc": (product_cell_log_probs(single_lp, subs).argmax(-1) == cells).float().mean().item(),
                        "majority_acc": majority.float().div(len(y)).mean().item()}
    return out


def train_indices(split):
    return np.nonzero(split == SPLITS["train"])[0]


def sample_ci_labels(probs, seed):
    """Labels drawn independently per attribute: conditionally independent given the image by construction."""
    return np.random.default_rng(seed).random(probs.shape) < probs


@torch.no_grad()
def mean_loss_parts(net, layout, x1, x0, attrs, t, batch=1000):
    total = {}
    for i in range(0, len(x1), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(noisy(to_float(x1[i:i + batch]), t, x0[i:i + batch]))
        for name, v in loss_parts(logits, attrs[i:i + batch], layout).items():
            total[name] = total.get(name, 0.0) + v.item() * len(logits)
    return {name: v / len(x1) for name, v in total.items()}


def model_key(t, heads):
    """Checkpoint name of one model: t1.0 for the standard full-head model, t1.0_pairs etc. otherwise."""
    return f"t{t:.1f}" if heads == "full" else f"t{t:.1f}_{heads}"


def train(args):
    dev = "cuda"
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    d = np.load(args.data)
    attr_names = [str(n) for n in d["attr_names"]]
    tr = train_indices(d["split"])
    images = torch.from_numpy(d["images"][tr]).permute(0, 3, 1, 2).contiguous().to(dev)
    attrs = np.load(args.labels) if args.labels else d["attrs"][tr]
    assert attrs.shape == (len(tr), len(attr_names)), attrs.shape
    attrs = torch.from_numpy(attrs).to(dev)
    va = np.nonzero(d["split"] == SPLITS["val"])[0][:5000]
    val_x1 = torch.from_numpy(d["images"][va]).permute(0, 3, 1, 2).contiguous().to(dev)
    val_attrs = torch.from_numpy(np.load(args.val_labels)[:len(va)] if args.val_labels else d["attrs"][va]).to(dev)
    val_x0 = torch.randn(val_x1.shape, generator=torch.Generator().manual_seed(1)).to(dev)

    # one model per (t, heads) pair; a single --heads value applies to every t
    ts = [float(t) for t in args.ts.split(",")]
    heads = args.heads.split(",")
    heads = heads * len(ts) if len(heads) == 1 else heads
    assert len(heads) == len(ts), (args.ts, args.heads)
    keys = [model_key(t, h) for t, h in zip(ts, heads)]
    assert len(set(keys)) == len(keys), f"two models would save to the same file: {keys}"
    table = pd.read_csv(args.table)
    layouts = [HeadLayout(select_subsets(table, len(attr_names), h, seed=args.seed), len(attr_names)) for h in heads]
    print(f"{len(images)} training images; outputs per model: "
          + ", ".join(f"{k} {lay.n_logits}" for k, lay in zip(keys, layouts)), flush=True)

    nets = [make_classifier(lay.n_logits).to(dev).to(memory_format=torch.channels_last) for lay in layouts]
    opts = [torch.optim.AdamW(n.parameters(), lr=args.lr, weight_decay=0.05) for n in nets]
    scheds = [torch.optim.lr_scheduler.OneCycleLR(o, args.lr, total_steps=args.steps) for o in opts]
    best = [float("inf")] * len(ts)
    step = 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev)
        for i in range(len(ts)):
            nets[i].load_state_dict(ck["nets"][i])
            opts[i].load_state_dict(ck["opts"][i])
            scheds[i].load_state_dict(ck["scheds"][i])
        step, best = ck["step"], ck["best"]
        print("resumed at step", step, flush=True)

    def save_best(i):
        torch.save({"state_dict": nets[i].state_dict(), "layout": layouts[i].to_json(), "t": ts[i], "heads": heads[i],
                    "step": step, "val_loss": best[i], "attr_names": attr_names, "args": vars(args)},
                   out / f"{keys[i]}.pt")

    logf = open(out / "log.jsonl", "a")
    t_start = time.time()
    for n in nets:
        n.train()
    while step < args.steps:
        bi = torch.randint(0, len(images), (args.batch,), device=dev)
        x1, y = to_float(images[bi]), attrs[bi]
        if args.augment:
            x1 = augment(x1)
        x0 = torch.randn_like(x1)
        losses = []
        for t, layout, net, opt, sched in zip(ts, layouts, nets, opts, scheds):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(noisy(x1, t, x0).contiguous(memory_format=torch.channels_last))
            loss = loss_fn(logits, y, layout)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss)
        step += 1

        if step % args.log_every == 0:
            el = time.time() - t_start
            rec = {"step": step, "loss": {k: round(l.item(), 4) for k, l in zip(keys, losses)},
                   "s_per_step": el / step, "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(json.dumps(rec), flush=True)
        if step % args.val_every == 0 or step == args.steps:
            val = {}
            for i, net in enumerate(nets):
                net.eval()
                parts = mean_loss_parts(net, layouts[i], val_x1, val_x0, val_attrs, ts[i])
                net.train()
                val[keys[i]] = {name: round(v, 4) for name, v in parts.items()}
                if sum(parts.values()) < best[i]:
                    best[i] = sum(parts.values())
                    save_best(i)
            rec = {"step": step, "val": val}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(json.dumps(rec), flush=True)
            torch.save({"nets": [n.state_dict() for n in nets], "opts": [o.state_dict() for o in opts],
                        "scheds": [s.state_dict() for s in scheds], "step": step, "best": best}, out / "last.pt.tmp")
            (out / "last.pt.tmp").replace(out / "last.pt")
    print("done", flush=True)


def load_checkpoint(path, dev="cuda"):
    ck = torch.load(path, map_location=dev)
    layout = HeadLayout.from_json(ck["layout"])
    net = make_classifier(layout.n_logits).to(dev)
    net.load_state_dict(ck["state_dict"])
    return net.eval(), layout, ck


def load_classifier(name, t, heads="sample1000", dev="cuda"):
    net, layout, ck = load_checkpoint(RUNS / name / f"{model_key(t, heads)}.pt", dev)
    return net, layout, ck["attr_names"]


@torch.no_grad()
def val_accuracy(name, data, n_val=5000, batch=1000):
    """accuracy_metrics of every model in a run on the first n_val val images (fixed noise, seed 1)."""
    d = np.load(data)
    va = np.nonzero(d["split"] == SPLITS["val"])[0][:n_val]
    x1 = torch.from_numpy(d["images"][va]).permute(0, 3, 1, 2).contiguous().cuda()
    attrs = torch.from_numpy(d["attrs"][va]).cuda()
    x0 = torch.randn(x1.shape, generator=torch.Generator().manual_seed(1)).cuda()
    out = {}
    for path in sorted((RUNS / name).glob("t*.pt")):
        net, layout, ck = load_checkpoint(path)
        logits = []
        for i in range(0, len(x1), batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits.append(net(noisy(to_float(x1[i:i + batch]), ck["t"], x0[i:i + batch])).float())
        m = accuracy_metrics(torch.cat(logits), attrs, layout)
        for key in ("per_attr_acc", "per_attr_balanced_acc", "per_attr_positive_rate"):
            m[key] = dict(zip(ck["attr_names"], m[key]))
        out[path.stem] = {"step": ck["step"], **m}
    return out


@torch.no_grad()
def predict(net, layout, imgs_uint8, t=1.0, x0=None, batch=1000):
    """Single-attribute probabilities (N, 40) for uint8 images (N, 3, 64, 64), noised to t with x0 if t < 1."""
    out = []
    for i in range(0, len(imgs_uint8), batch):
        x = to_float(imgs_uint8[i:i + batch].cuda())
        if t < 1:
            x = noisy(x, t, x0[i:i + batch].cuda())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            single, _ = layout.split(net(x).float())
        out.append(torch.sigmoid(single))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name under results/celeba/classifiers/")
    ap.add_argument("--ts", default="0.2,0.4,0.6,0.8,0.9,1.0")
    ap.add_argument("--heads", default="sample1000", help="joint outputs per model: full, pairs, none or sample<N>; "
                                                    "one value for all models or one per --ts entry")
    ap.add_argument("--data", default="data/celeba/celeba64.npz")
    ap.add_argument("--table", default="results/celeba/independence/label_table.csv.gz")
    ap.add_argument("--labels", help="(n_train, 40) bool .npy replacing the CelebA train labels")
    ap.add_argument("--val_labels", help="(n_val, 40) bool .npy replacing the CelebA val labels (first 5000 used)")
    ap.add_argument("--augment", action="store_true", help="random flips and small shifts of the training images")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--val_every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", action="store_true", help="write t=1 probabilities for all images to clf_probs.npy")
    ap.add_argument("--sample_ci_labels", help="write conditionally independent labels for --split to this .npy")
    ap.add_argument("--split", default="train")
    ap.add_argument("--accuracy", action="store_true", help="validation accuracies of every model in the run")
    args = ap.parse_args()

    if args.accuracy:
        acc = val_accuracy(args.name, args.data)
        json.dump(acc, open(RUNS / args.name / "val_accuracy.json", "w"), indent=1)
        print(json.dumps(acc, indent=1))
        return
    if args.cache or args.sample_ci_labels:
        d = np.load(args.data)
        keep = np.ones(len(d["split"]), bool) if args.cache else d["split"] == SPLITS[args.split]
        net, layout, _ = load_classifier(args.name, 1.0, args.heads)
        imgs = torch.from_numpy(d["images"][keep]).permute(0, 3, 1, 2).contiguous()
        probs = predict(net, layout, imgs).cpu().numpy()
        if args.cache:
            np.save(Path(args.data).with_name("clf_probs.npy"), probs.astype(np.float16))
            print("cached probabilities", probs.shape)
        else:
            np.save(args.sample_ci_labels, sample_ci_labels(probs, args.seed))
            print("wrote", args.sample_ci_labels, probs.shape)
        return
    train(args)


if __name__ == "__main__":
    main()
