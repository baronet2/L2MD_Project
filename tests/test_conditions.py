import torch

from celebaflow.conditions import cfg_dropout, encode, make_y, reveal_balanced, reveal_fixed, reveal_natural

N = 100_000


def random_attrs(n=N, seed=0):
    return torch.rand(n, 40, generator=torch.Generator().manual_seed(seed)) < 0.3


def known_of(y):
    return y[:, :40].bool()


def test_make_y_three_states():
    y = make_y({3: True, 7: False})
    assert y.shape == (80,)
    assert (y[3], y[43]) == (1, 1)            # present
    assert (y[7], y[47]) == (1, 0)            # absent
    assert (y[5], y[45]) == (0, 0)            # unknown
    assert y.sum() == 3
    assert make_y({}).abs().sum() == 0        # unconditional


def test_encode_hides_unknown_values():
    attrs = torch.ones(2, 40, dtype=torch.bool)
    known = torch.zeros(2, 40, dtype=torch.bool)
    known[0, 1] = True
    y = encode(attrs, known)
    assert y[1].sum() == 0 and y[0].sum() == 2 and y[0, 41] == 1


def test_reveal_natural_sizes_and_true_values():
    attrs = random_attrs()
    y = reveal_natural(attrs, max_m=4, gen=torch.Generator().manual_seed(1))
    m = known_of(y).sum(1)
    assert m.min() == 1 and m.max() == 4
    for size in range(1, 5):
        assert abs((m == size).float().mean() - 0.25) < 0.01
    k = known_of(y)
    assert torch.equal(y[:, 40:].bool(), attrs & k)
    assert abs(k.float().mean(0) - k.float().mean()).max() < 0.01   # attributes chosen uniformly


def test_reveal_balanced_frequencies():
    attrs = random_attrs()
    subsets = [(0, 1), (2, 3, 4), (1, 5, 6, 7)]
    y = reveal_balanced(attrs, subsets, gen=torch.Generator().manual_seed(2))
    k = known_of(y)
    assert torch.equal(y[:, 40:].bool(), attrs & k)
    union = sorted({a for s in subsets for a in s})
    for s in subsets:
        target = torch.zeros(40, dtype=torch.bool)
        target[list(s)] = True
        assert abs((k == target).all(1).float().mean() - 0.5 / len(subsets)) < 0.01
    singles = k.sum(1) == 1
    assert abs(singles.float().mean() - 0.5) < 0.01
    per_attr = k[singles].float().sum(0) / N
    assert abs(per_attr[union] - 0.5 / len(union)).max() < 0.01
    assert per_attr[[a for a in range(40) if a not in union]].sum() == 0


def test_reveal_fixed():
    attrs = random_attrs(1000)
    y = reveal_fixed(attrs, (4, 9))
    k = known_of(y)
    assert k[:, [4, 9]].all() and k.sum() == 2 * 1000
    assert torch.equal(y[:, 40:].bool(), attrs & k)


def test_cfg_dropout_ten_percent_unconditional():
    attrs = random_attrs()
    g = torch.Generator().manual_seed(3)
    for y in (reveal_natural(attrs, gen=g), reveal_balanced(attrs, [(0, 1), (2, 3)], gen=g), reveal_fixed(attrs, (5,))):
        out = cfg_dropout(y, p=0.1, gen=g)
        uncond = (out == 0).all(1).float().mean()
        assert abs(uncond - 0.1) < 0.005
        kept = (out != 0).any(1)
        assert torch.equal(out[kept], y[kept])


def test_group_literals_bit_order():
    from celebaflow.conditions import group_literals
    assert group_literals("17-28", 3) == {17: True, 28: True}
    assert group_literals("3-20", 1) == {3: True, 20: False}
    assert group_literals("8-12-20-31", 2) == {8: False, 12: True, 20: False, 31: False}
