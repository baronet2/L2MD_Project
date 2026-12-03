import numpy as np
import pytest

from celebaflow.count_sets import CONDITIONS, build_set, joint_sets

# cell counts 0/1/2/3 of the real train split
CELLS = np.repeat([0, 1, 2, 3], [71629, 22880, 66874, 1387])
TRAIN_IDX = np.arange(len(CELLS))
AB_IDX = np.where(CELLS == 3)[0]


def make(cond_name, rep=1, position=0, reps=4):
    cond = CONDITIONS[cond_name]
    joint = joint_sets(AB_IDX, cond["m"], reps, 1000 + position)[rep - 1]
    return build_set(CELLS, TRAIN_IDX, cond, joint, np.random.default_rng(rep))


def n_ab(idx):
    return int((CELLS[idx] == 3).sum())


def test_role_sizes_and_composition():
    roles = make("center")
    assert [len(roles[k]) for k in ("joint", "a_only", "b_only", "uncond")] == [100, 4000, 4000, 16000]
    assert n_ab(roles["a_only"]) == 229
    assert n_ab(roles["b_only"]) == 81
    assert (CELLS[roles["a_only"]] == 1).sum() == 4000 - 229
    assert (CELLS[roles["b_only"]] == 2).sum() == 4000 - 81


def test_roles_disjoint_within_set():
    roles = make("n_high")
    everything = np.concatenate(list(roles.values()))
    assert len(np.unique(everything)) == len(everything)


def test_joint_sets_disjoint_across_reps():
    cond = CONDITIONS["m_high"]
    joints = joint_sets(AB_IDX, cond["m"], 4, 1000 + 2)
    assert [len(j) for j in joints] == [300] * 4
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(np.intersect1d(joints[i], joints[j])) == 0
    for rep in range(1, 5):
        roles = make("m_high", rep=rep, position=2)
        others = np.concatenate([roles["a_only"], roles["b_only"], roles["uncond"]])
        assert len(np.intersect1d(others, roles["joint"])) == 0


def test_kappa_zero_and_high():
    zero = make("q_zero", position=7)
    assert n_ab(zero["a_only"]) == 0 and n_ab(zero["b_only"]) == 0
    high = make("q_high", position=8)
    assert n_ab(high["a_only"]) == 572 and n_ab(high["b_only"]) == 203


def test_pool_shortfall_raises():
    with pytest.raises(ValueError, match=r"1600.*1387"):
        joint_sets(np.arange(1387), 400, 4, 0)


@pytest.mark.parametrize("cond_name,position", [("center", 0), ("n_high", 4), ("q_high", 8)])
def test_uncond_is_exact_stratified_sample(cond_name, position):
    roles = make(cond_name, position=position)
    assert np.bincount(CELLS[roles["uncond"]], minlength=4).tolist() == [7041, 2249, 6574, 136]
    everything = np.concatenate(list(roles.values()))
    assert len(np.unique(everything)) == len(everything)
