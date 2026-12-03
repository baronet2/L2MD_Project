import numpy as np
import pytest
import torch

from celebaflow import count_sets
from celebaflow.count_sets import CELLS, CONDITIONS, build_pool, expected_exposure
from celebaflow.train_flow import CELL_WEIGHT, STATE_PROBS, pool_batch

# cell counts 0/1/2/3 of the real train split
CELL_OF = np.repeat([0, 1, 2, 3], [71629, 22880, 66874, 1387])
TRAIN_IDX = np.arange(len(CELL_OF))
CELL_NUMBER = {"ab": 3, "a_only": 1, "b_only": 2, "neither": 0}


def make(condition, rep=1, position=0):
    m, n_A, n_B = CONDITIONS[condition]
    return build_pool(CELL_OF, TRAIN_IDX, m, n_A, n_B, np.random.default_rng(1000 * position + rep))


@pytest.mark.parametrize("condition,position", [("center", 0), ("n_high", 4), ("B_scarce", 6)])
def test_pool_counts_cells_and_no_duplicates(condition, position):
    pool = make(condition, position=position)
    m, n_A, n_B = CONDITIONS[condition]
    assert [len(pool[c]) for c in CELLS] == [m, n_A, n_B, count_sets.N_NEITHER]
    for c in CELLS:
        assert (CELL_OF[pool[c]] == CELL_NUMBER[c]).all()
    everything = np.concatenate(list(pool.values()))
    assert len(np.unique(everything)) == len(everything)


def test_replicates_differ():
    assert not np.array_equal(make("center", rep=1)["ab"], make("center", rep=2)["ab"])


def test_pool_shortfall_raises():
    with pytest.raises(ValueError, match="ab: need 2000"):
        build_pool(CELL_OF, TRAIN_IDX, 2000, 10, 10, np.random.default_rng(0))


def test_expected_exposure_matches_spec_table():
    # spec section 5: null %, A %, B %, AB per batch, views per AB / single-label / neither image
    table = {"center": (29.6, 34.4, 34.4, 4.2, 559, 186, 19), "n_low": (40.9, 28.3, 28.3, 6.6, 878, 293, 29),
             "m_low": (30.2, 34.5, 34.5, 2.2, 574, 191, 19), "A_scarce": (26.6, 15.2, 56.8, 3.5, 473, 158, 16)}
    for condition, (null, a, b, ab, v_ab, v_single, v_neither) in table.items():
        e = expected_exposure(*CONDITIONS[condition], count_sets.N_NEITHER)
        assert 100 * e["share_null"] == pytest.approx(null, abs=0.1)
        assert 100 * e["share_A"] == pytest.approx(a, abs=0.1)
        assert 100 * e["share_B"] == pytest.approx(b, abs=0.1)
        assert e["ab_per_batch"] == pytest.approx(ab, abs=0.05)
        assert e["views_ab"] == pytest.approx(v_ab, abs=1)
        assert e["views_single"] == pytest.approx(v_single, abs=1)
        assert e["views_neither"] == pytest.approx(v_neither, abs=1)


def test_sampler_matches_cell_and_state_targets():
    pool = {c: torch.from_numpy(a) for c, a in make("center").items()}
    n = 200_000
    idx, state = pool_batch(pool, n, torch.Generator().manual_seed(0))
    cell = torch.from_numpy(CELL_OF)[idx]
    n_img = {c: len(pool[c]) for c in CELLS}
    total = sum(CELL_WEIGHT[c] * n_img[c] for c in CELLS)
    for c in CELLS:
        in_cell = cell == CELL_NUMBER[c]
        p = CELL_WEIGHT[c] * n_img[c] / total
        assert abs(in_cell.float().mean() - p) < 3 * np.sqrt(p * (1 - p) / n)
        n_c = int(in_cell.sum())
        for s, p_s in enumerate(STATE_PROBS[c]):
            freq = (state[in_cell] == s).float().mean()
            assert abs(freq - p_s) < 3 * np.sqrt(p_s * (1 - p_s) / n_c) + 1e-9
