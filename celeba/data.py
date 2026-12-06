"""CelebA at 64x64: preprocessing, in-memory dataset, attribute cells, and the training pools of both mixing studies.

Time convention (as in toy_example): t=0 is N(0, I) noise, t=1 is data. Pixels are scaled to [-1, 1].
A cell is 1*A + 2*B for a pair of attributes (0 neither, 1 A only, 2 B only, 3 AB); `cell_index` is its only definition.

    python data.py preprocess --src work/data/celeba --out work/data/celeba/celeba64.npz
    python data.py pools-blond-male
    python data.py pools-pairs --pairs black_smile,bangs_smile [--variant m100]
"""
import argparse
import csv
import io
import lzma
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

SPLITS = {"train": 0, "val": 1, "test": 2}
BLOND, MALE = 9, 20  # column numbers in CelebA's attribute list
DATA = Path("work/data/celeba/celeba64.npz")


# ---- compressed files -------------------------------------------------------------------------------------------

def open_xz(path):
    """A binary file object for `path`; a `.xz` suffix is decompressed on the fly."""
    path = Path(path)
    return lzma.open(path, "rb") if path.suffix == ".xz" else open(path, "rb")


def packed_path(path):
    """Location of the compressed copy of a training checkpoint
    (work/results/celeba/flow/... or work/results/celeba/*/models/...): checkpoints/<rest>.xz. None for any other file;
    packed results are in the release tar bundles."""
    path = Path(path)
    relative = path.absolute().parts
    root_parts = Path("work/results/celeba").absolute().parts
    rest = relative[len(root_parts):]
    if relative[:len(root_parts)] != root_parts or path.suffix != ".pt" or not (rest[:1] == ("flow",) or "models" in rest):
        return None
    return Path("checkpoints").joinpath(*rest).with_name(path.name + ".xz")


def resolve(path):
    """`path` if it exists, else its packed copy (`<path>.xz` beside it, or the `packed_path` one), else `path`
    (so the error names the plain file)."""
    path = Path(path)
    if path.exists():
        return path
    checkpoint = packed_path(path)
    candidates = [path.with_name(path.name + ".xz")]
    if checkpoint is not None:
        candidates.extend((checkpoint, checkpoint.with_suffix("")))
    for packed in candidates:
        if packed is not None and packed.exists():
            return packed
    return path


def load_npz(path):
    """np.load of an .npz that may only exist as .npz.xz. A packed file is decompressed into memory first."""
    path = resolve(path)
    if path.suffix != ".xz":
        return np.load(path)
    with open_xz(path) as f:
        return np.load(io.BytesIO(f.read()))


# ---- dataset ----------------------------------------------------------------------------------------------------

def preprocess(src, out, crop=140, res=64):
    """Aligned 178x218 crops -> centre 140x140 -> 64x64 (Lanczos), stored as uint8 NHWC. Reads the image zip directly."""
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
    np.savez(out, images=imgs, attrs=(attr.values == 1), attr_names=np.array(attr.columns, dtype=str),
             split=split.loc[files].values.astype(np.int8), files=np.array(files, dtype=str))
    print("saved", out, imgs.shape)


class CelebA64:
    """All of CelebA (or one split) as uint8 tensors; `images` can be moved to the GPU once."""

    def __init__(self, path=DATA, split="train"):
        d = load_npz(path)
        self.keep = d["split"] == SPLITS[split] if split != "all" else np.ones(len(d["split"]), bool)
        self.images = torch.from_numpy(d["images"][self.keep]).permute(0, 3, 1, 2).contiguous()  # N,3,H,W uint8
        self.attrs = torch.from_numpy(d["attrs"][self.keep])
        self.attr_names = [str(n) for n in d["attr_names"]]
        self.files = d["files"][self.keep] if "files" in d.files else None

    def __len__(self):
        return len(self.images)

    def attr(self, name):
        return self.attrs[:, self.attr_names.index(name)]

    def pair_labels(self, pair):
        """(N, 2) bool: the CelebA values of the two attributes of a PAIRS entry."""
        return torch.stack([self.attr(a) for a in PAIRS[pair]], 1)

def to_float(x_uint8):
    return x_uint8.float() / 127.5 - 1.0


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


# ---- attribute cells --------------------------------------------------------------------------------------------

def cell_index(values):
    """(..., k) bool -> int64 cell number sum_i values[..., i] * 2**i."""
    k = values.shape[-1]
    if isinstance(values, torch.Tensor):
        powers = 2 ** torch.arange(k, device=values.device)
        return (values.long() * powers).sum(-1)
    return (values.astype(np.int64) * 2 ** np.arange(k)).sum(-1)


def cells_of(attrs, cols=(BLOND, MALE)):
    """Cell of every row of the (N, 40) attribute matrix; cols = (A column, B column)."""
    return cell_index(attrs[:, list(cols)])


def load_split(split, path=DATA, cols=(BLOND, MALE)):
    """(images (N, 3, 64, 64) uint8, cells (N,)) of one split."""
    d = load_npz(path)
    rows = np.nonzero(d["split"] == SPLITS[split])[0]
    images = torch.from_numpy(d["images"][rows]).permute(0, 3, 1, 2).contiguous()
    return images, cells_of(d["attrs"][rows], cols)


# ---- training pools ---------------------------------------------------------------------------------------------
# A pool holds the image indices of the four cells; the labels shown to the model are drawn per draw during
# training from STATE_PROBS, not stored with the pool.

CELLS = ("ab", "a_only", "b_only", "neither")  # cell numbers 3, 1, 2, 0
CELL_WEIGHT = {"ab": 3, "a_only": 1, "b_only": 1, "neither": 0.1}
# P(state | cell) over states (null, A, B, AB). A and B learn p(x | blond), p(x | male) exactly because 3 * 0.3 = 1 * 0.9.
STATE_PROBS = {"ab": (0.1, 0.3, 0.3, 0.3), "a_only": (0.1, 0.9, 0, 0), "b_only": (0.1, 0, 0.9, 0), "neither": (1, 0, 0, 0)}
STEPS, BATCH = 20000, 256  # for the views-per-image column

# First study (Blond x Male)
BM_SETS = Path("work/results/celeba/mix/sets")
BM_N_NEITHER = 60000
BM_REPS = 3
CONDITIONS = {  # condition -> (m, n_A, n_B)
    "center": (500, 10000, 10000),
    "m_low": (250, 10000, 10000),
    "m_high": (1000, 10000, 10000),
    "n_low": (500, 5000, 5000),
    "n_high": (500, 20000, 20000),
    "A_scarce": (500, 5000, 20000),
    "B_scarce": (500, 20000, 5000),
}
N_BLOND_MEN = 1387  # all of them, in the reference pools
REFS = {"ref_r1": 2001, "ref_r2": 2002}

# Attribute-pair study: the first study's center condition on other pairs. Pools go under mix_pairs, never under mix.
PAIRS_ROOT = Path("work/results/celeba/mix_pairs")
PAIRS = {
    "black_smile": ("Black_Hair", "Smiling"),
    "bangs_smile": ("Bangs", "Smiling"),
    "bangs_blond": ("Bangs", "Blond_Hair"),
    "bangs_male": ("Bangs", "Male"),
    "male_wavy": ("Male", "Wavy_Hair"),
    "blond_male": ("Blond_Hair", "Male"),
}
SPARES = {
    "smile_straight": ("Smiling", "Straight_Hair"),
    "bangs_straight": ("Bangs", "Straight_Hair"),
    "blond_wavy": ("Blond_Hair", "Wavy_Hair"),
    "brown_male": ("Brown_Hair", "Male"),
}
SPARE_FOR = {"smile_straight": "black_smile", "bangs_straight": "bangs_smile",
             "blond_wavy": "bangs_blond", "brown_male": "bangs_male"}

# log(P(AB) / (P(A) P(B))) in the CelebA train labels
LOG_LIFT = {"black_smile": -0.001, "bangs_smile": 0.123, "bangs_blond": 0.435, "bangs_male": -0.581,
            "male_wavy": -0.803, "blond_male": -1.993,
            "smile_straight": 0.012, "bangs_straight": 0.110, "blond_wavy": 0.381, "brown_male": -0.293}

PAIR_M, PAIR_N_A, PAIR_N_B, PAIR_N_NEITHER, PAIR_REPS = 500, 10000, 10000, 50000, 5
N_MOMENT_IMAGES = 1000
# Joint-pool size variants: the same pools with fewer AB images.
M_VARIANTS = {"m100": 100}


def build_pool(cells, train_idx, m, n_A, n_B, rng, n_neither):
    """Each cell drawn without replacement from the train images of that cell."""
    pool = {}
    for name, cell, n in (("ab", 3, m), ("a_only", 1, n_A), ("b_only", 2, n_B), ("neither", 0, n_neither)):
        eligible = train_idx[cells[train_idx] == cell]
        if n > len(eligible):
            raise ValueError(f"{name}: need {n} images, only {len(eligible)} in the train split")
        pool[name] = rng.choice(eligible, n, replace=False)
    return pool


def build_val(cells, val_idx, rng):
    """Validation roles; images may repeat across roles. A = cells 1 and 3, B = cells 2 and 3."""
    blond = val_idx[(cells[val_idx] == 1) | (cells[val_idx] == 3)]
    male = val_idx[(cells[val_idx] == 2) | (cells[val_idx] == 3)]
    return {"joint": val_idx[cells[val_idx] == 3],
            "a_only": rng.choice(blond, 1000, replace=False),
            "b_only": rng.choice(male, 1000, replace=False),
            "uncond": rng.choice(val_idx, 2000, replace=False)}


def expected_exposure(m, n_A, n_B, n_neither):
    """Expected state shares per batch, AB draws per batch, and views per image over STEPS steps."""
    n = dict(zip(CELLS, (m, n_A, n_B, n_neither)))
    total = sum(CELL_WEIGHT[c] * n[c] for c in CELLS)
    share = {c: CELL_WEIGHT[c] * n[c] / total for c in CELLS}
    state = {s: sum(share[c] * STATE_PROBS[c][i] for c in CELLS) for i, s in enumerate(("null", "A", "B", "AB"))}
    views = STEPS * BATCH / total
    return {"share_null": state["null"], "share_A": state["A"], "share_B": state["B"],
            "ab_per_batch": BATCH * state["AB"],
            "views_ab": views * CELL_WEIGHT["ab"], "views_single": views * CELL_WEIGHT["a_only"],
            "views_neither": views * CELL_WEIGHT["neither"]}


def summary_row(name, pool):
    n = {c: len(pool[c]) for c in CELLS}
    return {"pool": name, **{f"n_{c}": n[c] for c in CELLS}, **expected_exposure(n["ab"], n["a_only"], n["b_only"], n["neither"])}


def save_pool(path, pool, condition, rep, m, n_A, n_B):
    np.savez(path, **pool, condition=condition, rep=rep, m=m, n_A=n_A, n_B=n_B, n_neither=BM_N_NEITHER)


def pair_cols(attr_names, pair):
    a, b = (PAIRS | SPARES)[pair]
    names = [str(n) for n in attr_names]
    return names.index(a), names.index(b)


def sets_dir(pair):
    return PAIRS_ROOT / "sets" / pair


def condition_name(pair, variant=None):
    return pair if variant is None else f"{pair}_{variant}"


def base_pair(condition):
    for variant in M_VARIANTS:
        if condition.endswith(f"_{variant}"):
            return condition[: -len(variant) - 1]
    return condition


def m_of(condition):
    variant = next((v for v in M_VARIANTS if condition.endswith(f"_{v}")), None)
    return PAIR_M if variant is None else M_VARIANTS[variant]


def pool_seed(pair, rep, variant=None):
    if variant is not None:
        return 1000 * (30 + list(PAIRS).index(pair)) + rep
    if pair in PAIRS:
        return 1000 * (10 + list(PAIRS).index(pair)) + rep
    return 1000 * (20 + list(SPARES).index(pair)) + rep


def build_pair(pair, data, out_dir, variant=None):
    """Write <condition>_r1..PAIR_REPS.npz to out_dir, plus val.npz for the main condition only (a variant reuses
    the pair's val.npz); returns the model names.
    All pools are drawn before anything is written, so an undersized cell leaves out_dir untouched."""
    out_dir = Path(out_dir)
    cells = cells_of(data["attrs"], pair_cols(data["attr_names"], pair))
    train_idx = np.where(data["split"] == 0)[0]
    val_idx = np.where(data["split"] == 1)[0]

    condition = condition_name(pair, variant)
    m = PAIR_M if variant is None else M_VARIANTS[variant]
    pools = {}
    for rep in range(1, PAIR_REPS + 1):
        rng = np.random.default_rng(pool_seed(pair, rep, variant))
        pools[rep] = build_pool(cells, train_idx, m, PAIR_N_A, PAIR_N_B, rng, PAIR_N_NEITHER)

    val = None
    if variant is None:
        val = build_val(cells, val_idx, np.random.default_rng(0))
        joint = val["joint"]
        val["moments"] = np.random.default_rng(0).choice(joint, min(N_MOMENT_IMAGES, len(joint)), replace=False)

    n_ab_total = int((cells[train_idx] == 3).sum())
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for rep, pool in pools.items():
        name = f"{condition}_r{rep}"
        np.savez(out_dir / f"{name}.npz", **pool, condition=condition, rep=rep, m=m, n_A=PAIR_N_A, n_B=PAIR_N_B,
                 n_neither=PAIR_N_NEITHER, n_ab_total=n_ab_total, pair=pair)
        names.append(name)
    if val is not None:
        np.savez(out_dir / "val.npz", **val)
    return names


def write_summary(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(Path(path).read_text())


def write_blond_male_pools():
    data = load_npz(DATA)
    cells = cells_of(data["attrs"])
    train_idx, val_idx = np.where(data["split"] == 0)[0], np.where(data["split"] == 1)[0]
    BM_SETS.mkdir(parents=True, exist_ok=True)
    names, rows = [], []

    for position, (condition, (m, n_A, n_B)) in enumerate(CONDITIONS.items()):
        for rep in range(1, BM_REPS + 1):
            rng = np.random.default_rng(1000 * position + rep)
            pool = build_pool(cells, train_idx, m, n_A, n_B, rng, BM_N_NEITHER)
            name = f"{condition}_r{rep}"
            save_pool(BM_SETS / f"{name}.npz", pool, condition, rep, m, n_A, n_B)
            names.append(name)
            rows.append(summary_row(name, pool))

    _, n_A, n_B = CONDITIONS["center"]
    for rep, (name, seed) in enumerate(REFS.items(), start=1):
        pool = build_pool(cells, train_idx, N_BLOND_MEN, n_A, n_B, np.random.default_rng(seed), BM_N_NEITHER)
        save_pool(BM_SETS / f"{name}.npz", pool, "ref", rep, N_BLOND_MEN, n_A, n_B)
        names.append(name)
        rows.append(summary_row(name, pool))

    np.savez(BM_SETS / "val.npz", **build_val(cells, val_idx, np.random.default_rng(0)))
    (BM_SETS / "tasks.txt").write_text("\n".join(names) + "\n")
    write_summary(BM_SETS / "summary.csv", rows)


def write_pair_pools(pairs, variant=None):
    data = load_npz(DATA)
    data = {k: data[k] for k in ("attrs", "attr_names", "split")}
    tasks_path = PAIRS_ROOT / "sets" / "tasks.txt"
    tasks_path.parent.mkdir(parents=True, exist_ok=True)
    listed = tasks_path.read_text().splitlines() if tasks_path.exists() else []
    rows = []
    for pair in pairs:
        names = build_pair(pair, data, sets_dir(pair), variant)
        listed += [f"{pair} {n}" for n in names if f"{pair} {n}" not in listed]
        rows += [{"pair": pair, **summary_row(n, np.load(sets_dir(pair) / f"{n}.npz"))} for n in names]
    tasks_path.write_text("\n".join(listed) + "\n")

    summary_path = PAIRS_ROOT / "sets" / "summary.csv"
    old = list(csv.DictReader(open(summary_path))) if summary_path.exists() else []
    new_pools = {r["pool"] for r in rows}
    write_summary(summary_path, [r for r in old if r["pool"] not in new_pools] + rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preprocess")
    p.add_argument("--src", default="work/data/celeba")
    p.add_argument("--out", default=str(DATA))
    sub.add_parser("pools-blond-male")
    p = sub.add_parser("pools-pairs")
    p.add_argument("--pairs", required=True, help="comma-separated names from PAIRS or SPARES")
    p.add_argument("--variant", choices=list(M_VARIANTS), help="write only this joint-pool-size variant")
    args = ap.parse_args(argv)
    if args.command == "preprocess":
        preprocess(args.src, args.out)
    elif args.command == "pools-blond-male":
        write_blond_male_pools()
    else:
        write_pair_pools(args.pairs.split(","), args.variant)


if __name__ == "__main__":
    main()
