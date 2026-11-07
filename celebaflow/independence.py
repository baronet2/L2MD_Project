"""Is the joint label probability equal to the product of single-label probabilities?

A *group* is 2-4 literals on distinct attributes, e.g. {Male=1, Eyeglasses=1, Bald=0}. Its attribute
subset has 2^k *cells* (value patterns); cell c sets attribute subset[i] to bit i of c.

Step 1 (label table only):
    python -m celebaflow.independence labels --split train
Step 2 (per-t classifiers: joint output vs product of single outputs, on test images):
    python -m celebaflow.independence classifiers --name celeba
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from celebaflow.classifier import RUNS, load_checkpoint, log_probs, model_key, noisy, product_cell_log_probs
from celebaflow.data import SPLITS, cell_index, to_float


def group_name(attr_names, subset, cell):
    return "|".join(f"{attr_names[a]}={(cell >> i) & 1}" for i, a in enumerate(subset))


def group_counts(attrs, k):
    """All k-attribute subsets (S, k) and the number of images in each of their 2^k cells (S, 2^k)."""
    subsets = np.array(list(itertools.combinations(range(attrs.shape[1]), k)))
    counts = np.stack([np.bincount(cell_index(attrs[:, s]), minlength=2 ** k) for s in subsets])
    return subsets, counts


def label_table(attrs, attr_names, max_k=4, min_count=100):
    """One row per group with at least `min_count` images: joint vs product of single-label frequencies.
    log_lift = log P(S) - sum_a log P(a); log_lift_se is the counting error of log P(S)."""
    n_img = len(attrs)
    p1 = attrs.mean(0)
    rows = []
    for k in range(2, max_k + 1):
        subsets, counts = group_counts(attrs, k)
        bits = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1).astype(bool)          # (2^k, k)
        p_sub = p1[subsets][:, None, :]                                                   # (S, 1, k)
        p_prod = np.where(bits[None], p_sub, 1 - p_sub).prod(-1)                          # (S, 2^k)
        s_idx, cells = np.nonzero(counts >= min_count)
        n = counts[s_idx, cells]
        p_joint = n / n_img
        rows.append(pd.DataFrame({
            "k": k,
            "subset": ["-".join(map(str, subsets[s])) for s in s_idx],
            "cell": cells,
            "name": [group_name(attr_names, subsets[s], c) for s, c in zip(s_idx, cells)],
            "n": n,
            "p_joint": p_joint,
            "p_prod": p_prod[s_idx, cells],
            "log_lift": np.log(p_joint) - np.log(p_prod[s_idx, cells]),
            "log_lift_se": np.sqrt((1 - p_joint) / n),
        }))
    return pd.concat(rows, ignore_index=True)


def summarize_labels(table, n_top=20):
    out = {}
    for k, t in table.groupby("k"):
        a = t.log_lift.abs()
        top = t.loc[a.sort_values(ascending=False).index[:n_top]]
        out[f"k{k}"] = {
            "n_groups": len(t),
            "abs_log_lift_q50_q90_q99": [round(float(q), 4) for q in a.quantile([0.5, 0.9, 0.99])],
            "frac_beyond_2se": round(float((a > 1.96 * t.log_lift_se).mean()), 4),
            "frac_beyond_log2": round(float((a > np.log(2)).mean()), 4),
            "top": [{"name": r.name, "n": int(r.n), "log_lift": round(float(r.log_lift), 3)} for r in top.itertuples()],
        }
    return out


def run_labels(args):
    d = np.load(args.data)
    split = SPLITS[args.split]
    attrs = d["attrs"][d["split"] == split]
    names = [str(n) for n in d["attr_names"]]
    table = label_table(attrs, names, args.max_k, args.min_count)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "label_table.csv.gz", index=False)
    summary = {"split": args.split, "n_images": int(len(attrs)), "min_count": args.min_count,
               "max_k": args.max_k, **summarize_labels(table)}
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(args.summary, "w"), indent=1)
    print(json.dumps(summary, indent=1))


def cell_gaps(single_lp, joint_lp, layout):
    """Per image, subset and cell: log p_joint(cell | x_t) - log prod_i p(attribute i = bit i | x_t).
    At w=1 this is exactly the term naive composition drops (its x-gradient is the guidance error)."""
    return {k: joint_lp[k] - product_cell_log_probs(single_lp, subs) for k, subs in layout.subsets.items()}


def bootstrap_mean_ci(values, n_boot=200, seed=0):
    """95% percentile bootstrap interval of the column means of values (N, S), resampling rows (images)."""
    n, dev = len(values), values.device
    idx = torch.randint(0, n, (n_boot, n), generator=torch.Generator(device=dev).manual_seed(seed), device=dev)
    weights = torch.zeros(n_boot, n, device=dev).scatter_add_(1, idx, torch.ones(n_boot, n, device=dev)) / n
    means = weights @ values.float()
    q = torch.tensor([0.025, 0.975], device=dev)
    lo, hi = torch.quantile(means, q, dim=0)
    return lo.cpu().numpy(), hi.cpu().numpy()


def load_test(data, labels_test=None, seed=0, dev="cuda"):
    """Test images (uint8, CPU), their labels (on dev) and one fixed noise draw per image, shared by every t."""
    d = np.load(data)
    te = np.nonzero(d["split"] == SPLITS["test"])[0]
    x1 = torch.from_numpy(d["images"][te]).permute(0, 3, 1, 2).contiguous()
    attrs = torch.from_numpy(np.load(labels_test) if labels_test else d["attrs"][te]).to(dev)
    x0 = torch.randn(x1.shape, generator=torch.Generator().manual_seed(seed))
    return x1, attrs, x0


@torch.no_grad()
def evaluate_t(net, layout, x1, attrs, x0, t, batch=500, dev="cuda"):
    """Accumulate, for one classifier, the per-image gap at each image's true cell (N, S) and per-cell sums."""
    acc = {k: {"g_true": [], "lp_joint": 0.0, "pos_sum": 0.0, "pos_abs": 0.0, "pos_n": 0.0, "all_sum": 0.0}
           for k in layout.subsets}
    for i in range(0, len(x1), batch):
        xb = noisy(to_float(x1[i:i + batch].to(dev)), t, x0[i:i + batch].to(dev))
        logits = net(xb)  # fp32: bf16 rounding of the logits would add a positive floor to mean |gap|
        single_lp, joint_lp = log_probs(logits, layout)
        gaps = cell_gaps(single_lp, joint_lp, layout)
        y = attrs[i:i + batch]
        for k, subs in layout.subsets.items():
            cells = cell_index(y[:, torch.as_tensor(subs, device=y.device)])            # (B, S)
            g_true = gaps[k].gather(-1, cells[..., None]).squeeze(-1)                   # (B, S)
            flat = (torch.arange(len(subs), device=y.device) * 2 ** k + cells).reshape(-1)
            size = len(subs) * 2 ** k
            a = acc[k]
            a["g_true"].append(g_true)
            a["lp_joint"] += joint_lp[k].gather(-1, cells[..., None]).squeeze(-1).sum(0)
            a["pos_sum"] += torch.zeros(size, device=y.device).scatter_add_(0, flat, g_true.reshape(-1))
            a["pos_abs"] += torch.zeros(size, device=y.device).scatter_add_(0, flat, g_true.abs().reshape(-1))
            a["pos_n"] += torch.zeros(size, device=y.device).scatter_add_(0, flat, torch.ones_like(g_true).reshape(-1))
            a["all_sum"] += gaps[k].sum(0).reshape(-1)
    return acc


@torch.no_grad()
def subset_log_probs(net, layout, x1, x0, t, subset, batch=500, dev="cuda"):
    """Per image, log p(cell | x_t) of one attribute subset's 2^k cells (bit i = attribute subset[i]) from the
    joint output and from the product of the single outputs, two (N, 2^k) tensors, and the single outputs'
    log p(attribute = 0), log p(attribute = 1) for the subset's attributes, (N, k, 2)."""
    k = len(subset)
    s = [tuple(p) for p in layout.subsets[k]].index(tuple(subset))
    joint, prod, single = [], [], []
    for i in range(0, len(x1), batch):
        xb = noisy(to_float(x1[i:i + batch].to(dev)), t, x0[i:i + batch].to(dev))
        single_lp, joint_lp = log_probs(net(xb), layout)
        joint.append(joint_lp[k][:, s].cpu())
        prod.append(product_cell_log_probs(single_lp, np.array([subset]))[:, 0].cpu())
        single.append(single_lp[:, list(subset)].cpu())
    return torch.cat(joint), torch.cat(prod), torch.cat(single)


def gradient_parts(net, layout, x1, x0, t, subset, cells, batch=200, dev="cuda"):
    """Guidance directions at each image's cell (bit i = value of attribute subset[i]), w.r.t. the noisy image:
    g_i = grad log p(a_i | x_t), the product's sum_i g_i and the joint's grad log p(a_1..a_k | x_t). Returns
    per-image norms: norm_single (N, k), norm_prod, norm_joint, norm_diff = ||joint - product|| and the cosine
    between the joint and product directions. The net must be in eval mode, so images do not interact."""
    k = len(subset)
    s = [tuple(p) for p in layout.subsets[k]].index(tuple(subset))
    parts = {key: [] for key in ("norm_single", "norm_prod", "norm_joint", "norm_diff", "cos")}
    for i in range(0, len(x1), batch):
        xt = noisy(to_float(x1[i:i + batch].to(dev)), t, x0[i:i + batch].to(dev)).requires_grad_()
        c = torch.as_tensor(cells[i:i + batch], device=dev)
        bits = (c[:, None] >> torch.arange(k, device=dev)) & 1                                    # (B, k)
        single_lp, joint_lp = log_probs(net(xt), layout)
        lp_single = single_lp[:, list(subset)].gather(-1, bits[..., None])[..., 0]                # (B, k)
        lp_joint = joint_lp[k][:, s].gather(1, c[:, None])[:, 0]                                  # (B,)
        g_single = [torch.autograd.grad(lp_single[:, a].sum(), xt, retain_graph=True)[0].flatten(1)
                    for a in range(k)]
        g_joint = torch.autograd.grad(lp_joint.sum(), xt)[0].flatten(1)
        g_prod = sum(g_single)
        parts["norm_single"].append(torch.stack([g.norm(dim=1) for g in g_single], 1).cpu())
        parts["norm_prod"].append(g_prod.norm(dim=1).cpu())
        parts["norm_joint"].append(g_joint.norm(dim=1).cpu())
        parts["norm_diff"].append((g_joint - g_prod).norm(dim=1).cpu())
        parts["cos"].append(torch.nn.functional.cosine_similarity(g_joint, g_prod, dim=1).detach().cpu())
    return {key: torch.cat(v).detach().numpy() for key, v in parts.items()}


def pick_subsets(table, heads, n_per_k, min_n=1000):
    """Subsets for the per-subset figures, chosen from the training-label table only, never from test results.
    Strength of a subset = max |log lift| over its cells with >= min_n training images. Per size k with
    n_per_k[k] = (n_dep, n_ind): the n_dep strongest ("dependent"), then the n_ind weakest ("independent"),
    skipping any subset that shares an attribute with one already picked, so each attribute appears once."""
    out, used = [], set()
    for k, (n_dep, n_ind) in n_per_k.items():
        with_head = {"-".join(map(str, s)) for s in heads[k]}
        t = table[(table.k == k) & (table.n >= min_n) & table.subset.isin(with_head)]
        strength = t.assign(a=t.log_lift.abs()).groupby("subset").a.max().sort_values()
        for kind, order, n in (("dependent", strength.index[::-1], n_dep), ("independent", strength.index, n_ind)):
            picked = 0
            for s in order:
                attrs = tuple(int(a) for a in s.split("-"))
                if picked == n:
                    break
                if used.isdisjoint(attrs):
                    out.append((attrs, kind))
                    used.update(attrs)
                    picked += 1
    return out


def run_pairs(args):
    """Saves, per classifier run, joint and product log-probs of each pair at each t on the test images."""
    x1, _, x0 = load_test(args.data, seed=0)
    ts = [float(t) for t in args.ts.split(",")]
    pairs = [tuple(int(a) for a in p.split("-")) for p in args.pairs.split(",")]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.names.split(","):
        joint = np.zeros((len(ts), len(pairs), len(x1), 4), np.float32)
        prod = np.zeros_like(joint)
        for i, t in enumerate(ts):
            net, layout, _ = load_checkpoint(RUNS / name / f"{model_key(t, args.heads)}.pt")
            for j, pair in enumerate(pairs):
                jl, pl, _ = subset_log_probs(net, layout, x1, x0, t, pair)
                joint[i, j], prod[i, j] = jl.numpy(), pl.numpy()
        np.savez(out / f"{name}.npz", joint=joint, prod=prod, ts=np.array(ts), pairs=np.array(pairs))
        print("wrote", out / f"{name}.npz", flush=True)


# CelebA attributes that are near mutually exclusive by definition; a subset holding two from one group shows
# how the labels were defined, not a dependence learned from faces.
REDUNDANT_GROUPS = [
    ["Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair", "Bald"],
    ["Straight_Hair", "Wavy_Hair", "Bald"],
    ["No_Beard", "Goatee", "Mustache"],
]


def redundant_index_groups(attr_names):
    return [{attr_names.index(a) for a in group} for group in REDUNDANT_GROUPS]


def pick_by_gain(gains, n_per_k, exclusive=()):
    """gains: {k: (subsets (S, k), mean gain per subset (S,))}. Per size k, the n_per_k[k] subsets with the
    largest gain, skipping any that shares an attribute with one already picked or holds two attributes of one
    `exclusive` group (sets of attribute indices, e.g. redundant_index_groups)."""
    out, used = [], set()
    for k, n in n_per_k.items():
        subs, gain = gains[k]
        picked = 0
        for s in np.argsort(-gain):
            attrs = tuple(int(a) for a in subs[s])
            if picked == n:
                break
            redundant = any(len(group.intersection(attrs)) > 1 for group in exclusive)
            if used.isdisjoint(attrs) and not redundant:
                out.append((attrs, "top gain"))
                used.update(attrs)
                picked += 1
    return out


def train_gains(name, heads, t, data, n_select, seed=0):
    """Per size k: (subsets (S, k), mean over n_select random training images of log p_joint - log p_product at
    each image's true pattern), for the run's classifier at noise level t."""
    d = np.load(data)
    train = np.nonzero(d["split"] == SPLITS["train"])[0]
    sel = np.sort(np.random.default_rng(seed).choice(train, n_select, replace=False))
    xs = torch.from_numpy(d["images"][sel]).permute(0, 3, 1, 2).contiguous()
    x0s = torch.randn(xs.shape, generator=torch.Generator().manual_seed(seed + 1))
    net, layout, _ = load_checkpoint(RUNS / name / f"{model_key(t, heads)}.pt")
    acc = evaluate_t(net, layout, xs, torch.from_numpy(d["attrs"][sel]).cuda(), x0s, t)
    return {k: (subs, torch.cat(acc[k]["g_true"]).mean(0).cpu().numpy()) for k, subs in layout.subsets.items()}


def run_subsets(args):
    """Picks the per-subset figure subsets and saves, for each, joint and product log-probs of every cell on the
    test images at each t, plus each image's true cell.
    --pick label_lift: pick_subsets on the training-label table; all test images are saved.
    --pick gain: the subsets whose joint output beats the product most at t = select_t (mean log-prob gain at
    the true pattern), measured on n_select random training images; the figures use the test images only."""
    x1, attrs, x0 = load_test(args.data, seed=0)
    ts = [float(t) for t in args.ts.split(",")]
    if args.pick == "label_lift":
        _, layout, _ = load_checkpoint(RUNS / args.name / f"{model_key(1.0, args.heads)}.pt")
        picked = pick_subsets(pd.read_csv(args.table), layout.subsets, {2: (2, 1), 3: (2, 1), 4: (2, 2)})
    else:
        gains = train_gains(args.name, args.heads, args.select_t, args.data, args.n_select)
        names = [str(n) for n in np.load(args.data)["attr_names"]]
        picked = pick_by_gain(gains, {2: 3, 3: 3, 4: 4}, redundant_index_groups(names))
        for subset, _ in picked:
            k = len(subset)
            s = [tuple(p) for p in gains[k][0]].index(subset)
            print(f"picked {subset}: train gain at t={args.select_t} {gains[k][1][s]:.3f} nats", flush=True)
    arrays = {"ts": np.array(ts), "subsets": np.array(["-".join(map(str, s)) for s, _ in picked]),
              "kinds": np.array([kind for _, kind in picked])}
    for j, (subset, _) in enumerate(picked):
        arrays[f"cell_{j}"] = cell_index(attrs[:, torch.as_tensor(subset, device=attrs.device)]).cpu().numpy()
    for i, t in enumerate(ts):
        net, layout, _ = load_checkpoint(RUNS / args.name / f"{model_key(t, args.heads)}.pt")
        for j, (subset, kind) in enumerate(picked):
            jl, pl, _ = subset_log_probs(net, layout, x1, x0, t, subset)
            for key, lp in (("joint", jl), ("prod", pl)):
                arrays.setdefault(f"{key}_{j}", np.zeros((len(ts), *lp.shape), np.float32))[i] = lp.numpy()
            cell = torch.from_numpy(arrays[f"cell_{j}"])
            acc = [float((lp.argmax(1) == cell).float().mean()) for lp in (jl, pl)]
            print(f"t={t} {kind:11s} {arrays['subsets'][j]:12s} exact acc joint {acc[0]:.4f} product {acc[1]:.4f}",
                  flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (f"{args.name}.npz" if args.pick == "label_lift" else f"{args.name}_{args.pick}.npz")
    np.savez(path, **arrays)
    print("wrote", path, flush=True)


LIFT_KINDS = {"co-occur more than chance": lambda lift: lift >= np.log(2),
              "co-occur less than chance": lambda lift: lift <= -np.log(2),
              "independent": lambda lift: np.abs(lift) <= 0.05}


def pick_by_lift(table, heads, sizes=(2, 4), seed=0, min_n=1000, exclusive=()):
    """Example groups chosen from the training-label counts only, never from classifier output: for each size
    and each kind in LIFT_KINDS, one random group (subset and cell) with >= min_n training images, a joint
    output, and no two attributes of one `exclusive` group. Returns [(subset, cell, kind, log_lift)]."""
    rng = np.random.default_rng(seed)
    out = []
    for kind, rule in LIFT_KINDS.items():
        for k in sizes:
            with_head = {"-".join(map(str, s)) for s in heads[k]}
            t = table[(table.k == k) & (table.n >= min_n) & table.subset.isin(with_head) & rule(table.log_lift)]
            ok = [not any(len(g.intersection(int(a) for a in s.split("-"))) > 1 for g in exclusive) for s in t.subset]
            row = t[ok].iloc[rng.integers(sum(ok))]
            out.append((tuple(int(a) for a in row.subset.split("-")), int(row.cell), kind, float(row.log_lift)))
    return out


def run_examples(args):
    """Data for the example figures. --pick gain: per size the 2 subsets with the largest gain of the real
    classifier on training images at t = select_t (pick_by_gain). --pick lift: random groups by their
    training-label lift (pick_by_lift), and for every test image with the group's pattern the guidance
    directions of the real classifier at each t (gradient_parts). Then on every test image, for the real and the
    control classifier at each t: joint and product log-probs of every cell and the single outputs' log-probs.
    Arrays are (run, t, image, ...)."""
    names = [str(n) for n in np.load(args.data)["attr_names"]]
    groups = redundant_index_groups(names)
    arrays = {}
    if args.pick == "lift":
        _, layout, _ = load_checkpoint(RUNS / args.real / f"{model_key(1.0, args.heads)}.pt")
        lift_picks = pick_by_lift(pd.read_csv(args.table), layout.subsets, exclusive=groups)
        picked = [(s, kind) for s, _, kind, _ in lift_picks]
        arrays["group_cells"] = np.array([c for _, c, _, _ in lift_picks])
        arrays["lifts"] = np.array([lift for _, _, _, lift in lift_picks])
    else:
        gains = train_gains(args.real, args.heads, args.select_t, args.data, args.n_select)
        picked = pick_by_gain(gains, {2: 2, 3: 2, 4: 2}, groups)
    for subset, kind in picked:
        print(f"picked {subset} ({kind})", flush=True)
    x1, attrs, x0 = load_test(args.data, seed=0)
    runs, ts = [args.real, args.control], [float(t) for t in args.ts.split(",")]
    arrays.update({"runs": np.array(runs), "ts": np.array(ts),
                   "subsets": np.array(["-".join(map(str, s)) for s, _ in picked]),
                   "kinds": np.array([kind for _, kind in picked])})
    for j, (subset, _) in enumerate(picked):
        arrays[f"cell_{j}"] = cell_index(attrs[:, torch.as_tensor(subset, device=attrs.device)]).cpu().numpy()
    for r, run in enumerate(runs):
        for i, t in enumerate(ts):
            net, layout, _ = load_checkpoint(RUNS / run / f"{model_key(t, args.heads)}.pt")
            for j, (subset, _) in enumerate(picked):
                for key, lp in zip(("joint", "prod", "single"), subset_log_probs(net, layout, x1, x0, t, subset)):
                    shape = (len(runs), len(ts), *lp.shape)
                    arrays.setdefault(f"{key}_{j}", np.zeros(shape, np.float32))[r, i] = lp.numpy()
                if args.pick == "lift" and r == 0:
                    idx = np.nonzero(arrays[f"cell_{j}"] == arrays["group_cells"][j])[0]
                    arrays[f"grad_index_{j}"] = idx
                    parts = gradient_parts(net, layout, x1[idx], x0[idx], t, subset, arrays[f"cell_{j}"][idx])
                    for key, v in parts.items():
                        arrays.setdefault(f"grad_{key}_{j}", np.zeros((len(ts), *v.shape), np.float32))[i] = v
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / args.out_name, **arrays)
    print("wrote", out / args.out_name, flush=True)


def run_gradient_groups(args):
    """Aggregate guidance-direction comparison: n_groups random groups per LIFT_KINDS kind (sizes 2-4, from the
    training-label table), up to n_img test images with each group's pattern, real and control classifier, each t.
    Writes per group and t the median relative error ||joint - product|| / ||joint|| and the mean cosine."""
    names = [str(n) for n in np.load(args.data)["attr_names"]]
    table = pd.read_csv(args.table)
    _, layout, _ = load_checkpoint(RUNS / args.real / f"{model_key(1.0, args.heads)}.pt")
    picks = []
    for seed in range(args.n_groups):
        picks += pick_by_lift(table, layout.subsets, sizes=(2 + seed % 3,), seed=seed,
                              exclusive=redundant_index_groups(names))
    picks = list(dict.fromkeys(picks))                              # the same group can come up twice
    x1, attrs, x0 = load_test(args.data, seed=0)
    rows = []
    for run in (args.real, args.control):
        for t in [float(t) for t in args.ts.split(",")]:
            net, layout, _ = load_checkpoint(RUNS / run / f"{model_key(t, args.heads)}.pt")
            for subset, cell, kind, lift in picks:
                cells = cell_index(attrs[:, torch.as_tensor(subset, device=attrs.device)]).cpu().numpy()
                idx = np.nonzero(cells == cell)[0][:args.n_img]
                p = gradient_parts(net, layout, x1[idx], x0[idx], t, subset, cells[idx])
                rows.append({"run": run, "t": t, "kind": kind, "k": len(subset), "subset": "-".join(map(str, subset)),
                             "cell": cell, "log_lift": lift, "n": len(idx),
                             "rel_error_median": float(np.median(p["norm_diff"] / p["norm_joint"])),
                             "cos_mean": float(p["cos"].mean())})
            print(f"{run} t={t}: done", flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "gradient_groups.csv", index=False)
    print("wrote", out / "gradient_groups.csv", flush=True)


def evaluate(name, heads, table, ts, data, labels_test=None, seed=0):
    """by_group: per group and t, the gap on test images that have the group (n_test of them) and on all images.
    by_subset: per attribute subset and t, held-out NLL of the true cell under the joint output and under the
    product; nll_diff = NLL_prod - NLL_joint > 0 means the joint output predicts better."""
    x1, attrs, x0 = load_test(data, labels_test, seed)
    n = len(x1)
    by_group, by_subset = [], []
    for t in ts:
        net, layout, _ = load_checkpoint(RUNS / name / f"{model_key(t, heads)}.pt")
        acc = evaluate_t(net, layout, x1, attrs, x0, t)
        for k, subs in layout.subsets.items():
            a = acc[k]
            g_true = torch.cat(a["g_true"])                                                # (N, S)
            lo, hi = bootstrap_mean_ci(g_true)
            nll_joint = (-a["lp_joint"] / n).cpu().numpy()
            nll_diff = g_true.mean(0).cpu().numpy()
            sub_names = ["-".join(map(str, s)) for s in subs]
            by_subset.append(pd.DataFrame({"k": k, "subset": sub_names, "t": t, "nll_joint": nll_joint,
                                           "nll_prod": nll_joint + nll_diff, "nll_diff": nll_diff,
                                           "nll_diff_lo": lo, "nll_diff_hi": hi}))
            row_of = {s: r for r, s in enumerate(sub_names)}
            groups = table[(table.k == k) & table.subset.isin(row_of)]
            flat = np.array([row_of[s] for s in groups.subset]) * 2 ** k + groups.cell.to_numpy()
            pos_n = a["pos_n"].cpu().numpy()[flat]
            with np.errstate(invalid="ignore", divide="ignore"):
                by_group.append(pd.DataFrame({
                    "name": groups["name"].to_numpy(), "k": k, "t": t, "n_test": pos_n.astype(int),
                    "mean_gap_pos": a["pos_sum"].cpu().numpy()[flat] / pos_n,
                    "abs_gap_pos": a["pos_abs"].cpu().numpy()[flat] / pos_n,
                    "mean_gap_all": a["all_sum"].cpu().numpy()[flat] / n}))
        print(f"t={t}: done", flush=True)
    return pd.concat(by_group, ignore_index=True), pd.concat(by_subset, ignore_index=True)


def score_error(name, heads, groups, ts, data, labels_test=None, n_img=500, batch=100, seed=0):
    """Per group and t: mean ||grad_x gap|| / mean ||grad_x log p_joint(S | x_t)|| over up to n_img test images
    that have S, i.e. the size of naive guidance's direction error relative to the joint guidance direction."""
    x1, attrs, x0 = load_test(data, labels_test, seed)
    rows = []
    for t in ts:
        net, layout, _ = load_checkpoint(RUNS / name / f"{model_key(t, heads)}.pt")
        for g in groups.itertuples():
            subs = layout.subsets[g.k]
            s = [r for r, row in enumerate(subs) if "-".join(map(str, row)) == g.subset][0]
            has = (cell_index(attrs[:, torch.as_tensor(subs[s], device=attrs.device)]) == g.cell).nonzero()[:n_img, 0]
            norm_gap, norm_joint = [], []
            for i in range(0, len(has), batch):
                idx = has[i:i + batch].cpu()
                xt = noisy(to_float(x1[idx].cuda()), t, x0[idx].cuda()).requires_grad_()
                single_lp, joint_lp = log_probs(net(xt), layout)
                lp_joint = joint_lp[g.k][:, s, g.cell]
                lp_prod = product_cell_log_probs(single_lp, subs[s:s + 1])[:, 0, g.cell]
                d_gap, = torch.autograd.grad((lp_joint - lp_prod).sum(), xt, retain_graph=True)
                d_joint, = torch.autograd.grad(lp_joint.sum(), xt)
                norm_gap.append(d_gap.flatten(1).norm(dim=1))
                norm_joint.append(d_joint.flatten(1).norm(dim=1))
            ng, nj = torch.cat(norm_gap).mean().item(), torch.cat(norm_joint).mean().item()
            rows.append({"name": g.name, "k": g.k, "t": t, "n": len(has), "grad_gap": ng, "grad_joint": nj,
                         "relative_error": ng / nj})
        print(f"score error t={t}: done", flush=True)
    return pd.DataFrame(rows)


def summarize(by_group, by_subset, min_n_test=30):
    out = {}
    for (k, t), g in by_group[by_group.n_test >= min_n_test].groupby(["k", "t"]):
        s = by_subset[(by_subset.k == k) & (by_subset.t == t)]
        out.setdefault(f"k{k}", {})[f"t{t:.1f}"] = {
            "n_groups": int(len(g)),
            "abs_gap_median": float(g.abs_gap_pos.median()),
            "abs_gap_p90": float(g.abs_gap_pos.quantile(0.9)),
            "mean_gap_median": float(g.mean_gap_pos.median()),
            "n_subsets": int(len(s)),
            "frac_joint_better": float((s.nll_diff_lo > 0).mean()),
            "frac_product_better": float((s.nll_diff_hi < 0).mean()),
            "nll_diff_median": float(s.nll_diff.median()),
        }
    return out


def run_classifiers(args):
    ts = [float(t) for t in args.ts.split(",")]
    table = pd.read_csv(args.table)
    by_group, by_subset = evaluate(args.name, args.heads, table, ts, args.data, args.labels_test)
    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    by_group.to_csv(out / "by_group.csv.gz", index=False)
    by_subset.to_csv(out / "by_subset.csv.gz", index=False)
    # Groups for the gradient comparison are picked from the training-label table (largest |log lift| among
    # groups with >=100 test images), not by their test gap: picking by test gap and then measuring on the
    # same images overstates the error.
    big = by_group[(by_group.t == ts[0]) & (by_group.n_test >= 100)]["name"]
    cand = table[table["name"].isin(big)].assign(abs_lift=lambda d: d.log_lift.abs())
    groups = cand.sort_values("abs_lift", ascending=False).head(50)[["name", "k", "subset", "cell"]]
    err = score_error(args.name, args.heads, groups, ts, args.data, args.labels_test)
    err.to_csv(out / "score_error.csv", index=False)
    summary = {"name": args.name, "heads": args.heads, "labels_test": args.labels_test, "noise_seed": 0,
               **summarize(by_group, by_subset),
               "relative_score_error_median_top50_by_label_lift": {
                   f"t{t:.1f}": round(v, 4) for t, v in err.groupby("t").relative_error.median().items()}}
    path = Path(args.summary_dir) / f"step2_{args.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(path, "w"), indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lab = sub.add_parser("labels", help="step 1: joint vs product in the label table")
    lab.add_argument("--data", default="data/celeba/celeba64.npz")
    lab.add_argument("--split", default="train")
    lab.add_argument("--max_k", type=int, default=4)
    lab.add_argument("--min_count", type=int, default=100)
    lab.add_argument("--out_dir", default="results/celeba/independence")
    lab.add_argument("--summary", default="figures/celeba/independence/step1_summary.json")
    clf = sub.add_parser("classifiers", help="step 2: joint vs product under the per-t classifiers")
    clf.add_argument("--name", required=True, help="classifier run under results/celeba/classifiers/")
    clf.add_argument("--heads", default="sample1000")
    clf.add_argument("--ts", default="0.2,0.4,0.6,0.8,0.9,1.0")
    clf.add_argument("--data", default="data/celeba/celeba64.npz")
    clf.add_argument("--table", default="results/celeba/independence/label_table.csv.gz")
    clf.add_argument("--labels_test", help="(n_test, 40) bool .npy replacing the CelebA test labels (control)")
    clf.add_argument("--out_dir", default="results/celeba/independence")
    clf.add_argument("--summary_dir", default="figures/celeba/independence")
    sbs = sub.add_parser("subsets", help="step 2 figure data: per-image joint and product probabilities, 10 subsets")
    sbs.add_argument("--name", default="celeba_aug")
    sbs.add_argument("--heads", default="sample1000")
    sbs.add_argument("--ts", default="0.2,0.4,0.6,0.8,0.9,1.0")
    sbs.add_argument("--table", default="results/celeba/independence/label_table.csv.gz")
    sbs.add_argument("--data", default="data/celeba/celeba64.npz")
    sbs.add_argument("--out_dir", default="results/celeba/independence/subsets")
    sbs.add_argument("--pick", choices=["label_lift", "gain"], default="label_lift")
    sbs.add_argument("--select_t", type=float, default=0.2, help="--pick gain: noise level of the gain")
    sbs.add_argument("--n_select", type=int, default=20000, help="--pick gain: training images used to pick")
    exs = sub.add_parser("examples", help="step 2 example figures: log-probs of picked subsets, real and control")
    exs.add_argument("--real", default="celeba_aug")
    exs.add_argument("--control", default="ci_aug")
    exs.add_argument("--heads", default="sample1000")
    exs.add_argument("--ts", default="0.2,1.0")
    exs.add_argument("--n_select", type=int, default=20000)
    exs.add_argument("--data", default="data/celeba/celeba64.npz")
    exs.add_argument("--out_dir", default="results/celeba/independence/subsets")
    exs.add_argument("--out_name", default="examples.npz")
    exs.add_argument("--select_t", type=float, default=1.0, help="noise level of the training-image gain")
    exs.add_argument("--pick", choices=["gain", "lift"], default="gain")
    exs.add_argument("--table", default="results/celeba/independence/label_table.csv.gz")
    ggs = sub.add_parser("gradient_groups", help="step 2: joint vs product guidance directions, random groups")
    ggs.add_argument("--real", default="celeba_aug")
    ggs.add_argument("--control", default="ci_aug")
    ggs.add_argument("--heads", default="sample1000")
    ggs.add_argument("--ts", default="0.2,0.4,0.6,0.8,0.9,1.0")
    ggs.add_argument("--n_groups", type=int, default=30, help="random groups per kind")
    ggs.add_argument("--n_img", type=int, default=200)
    ggs.add_argument("--table", default="results/celeba/independence/label_table.csv.gz")
    ggs.add_argument("--data", default="data/celeba/celeba64.npz")
    ggs.add_argument("--out_dir", default="results/celeba/independence/subsets")
    prs = sub.add_parser("pairs", help="step 2 figure data: per-image joint and product probabilities of pairs")
    prs.add_argument("--names", default="celeba_aug,ci_aug", help="classifier runs (real, control)")
    prs.add_argument("--heads", default="sample1000")
    prs.add_argument("--ts", default="0.2,0.4,0.6,0.8,0.9,1.0")
    prs.add_argument("--pairs", default="17-28,27-31", help="attribute pairs, e.g. Gray_Hair-Receding_Hairline")
    prs.add_argument("--data", default="data/celeba/celeba64.npz")
    prs.add_argument("--out_dir", default="results/celeba/independence/pairs")
    args = ap.parse_args()
    if args.cmd == "labels":
        run_labels(args)
    elif args.cmd == "gradient_groups":
        run_gradient_groups(args)
    elif args.cmd == "examples":
        run_examples(args)
    elif args.cmd == "subsets":
        run_subsets(args)
    elif args.cmd == "pairs":
        run_pairs(args)
    else:
        run_classifiers(args)


if __name__ == "__main__":
    main()
