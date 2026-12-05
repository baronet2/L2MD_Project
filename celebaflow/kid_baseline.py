"""KID of real training images against the test reference, the floor for every test-KID figure.

    python -m celebaflow.kid_baseline        # GPU; writes results/celeba/kid_baseline/<pair>.json

The training side is the AB-cell training images (at most 1000, a seeded draw, to match the 1000 generated
samples). The reference is the one pair_mix_eval uses for test KID: the test-split images of the AB cell.
blond_male serves the first study and the blond_male pair.
"""
import json
from pathlib import Path

import numpy as np

from celebaflow.pair_sets import DATA, PAIRS, pair_cols

DIR = Path("results/celeba/kid_baseline")
N_MAX = 1000
SEED = 0
AB = 3


def load(pair):
    """The cached baseline KID (raw, not x1e3) for a pair, or None when it has not been computed."""
    path = DIR / f"{pair}.json"
    return json.load(open(path))["kid"] if path.exists() else None


def compute(pair, inception, data_path=DATA):
    from celebaflow.fid import kid_full
    from celebaflow.judge import load_split

    cols = pair_cols(np.load(data_path)["attr_names"], pair)
    train, train_cells = load_split("train", data_path, cols)
    test, test_cells = load_split("test", data_path, cols)
    train, test = train[train_cells == AB], test[test_cells == AB]
    if len(train) > N_MAX:
        train = train[np.sort(np.random.default_rng(SEED).choice(len(train), N_MAX, replace=False))]
    kid = kid_full(inception.features(train), inception.features(test))
    return dict(kid=kid, n_train=len(train), n_test_ref=len(test), seed=SEED)


def main():
    from celebaflow.fid import Inception

    inception = Inception("cuda")
    DIR.mkdir(parents=True, exist_ok=True)
    for pair in PAIRS:
        result = compute(pair, inception)
        json.dump(result, open(DIR / f"{pair}.json", "w"), indent=1)
        print(pair, result, flush=True)


if __name__ == "__main__":
    main()
