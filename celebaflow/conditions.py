"""Step-3 condition vectors and the label-exposure samplers of the three training designs.

A condition is a set of literals (attribute, value). y has 80 entries: y[:40] says which attributes are
known, y[40:] their values where known. So present = (1, 1), absent = (1, 0), unknown = (0, 0), and
y = 0 is unconditional.

Every sampler reveals at least one literal; cfg_dropout then makes a fixed fraction fully unconditional,
so the unconditional field gets the same share of training in every design.
"""
import torch

N_ATTR = 40


def encode(attrs, known):
    """attrs, known: (B, 40) bool -> y (B, 80) float."""
    return torch.cat([known, attrs & known], dim=1).float()


def make_y(literals, n_attr=N_ATTR):
    """literals: {attribute index: value} -> y (80,)."""
    attrs = torch.zeros(1, n_attr, dtype=torch.bool)
    known = torch.zeros(1, n_attr, dtype=torch.bool)
    for a, value in literals.items():
        known[0, a], attrs[0, a] = True, bool(value)
    return encode(attrs, known)[0]


def reveal_natural(attrs, max_m=4, gen=None):
    """Design (a): each image reveals m of its own literals, m uniform on {1..max_m}, attributes uniform."""
    b, n = attrs.shape
    m = torch.randint(1, max_m + 1, (b, 1), generator=gen)
    rank = torch.rand(b, n, generator=gen).argsort(1).argsort(1)   # a uniform random order of the attributes
    return encode(attrs, rank < m)


def reveal_balanced(attrs, subsets, gen=None):
    """Design (b): half the images reveal one evaluated subset (uniform), half one attribute of their union."""
    b, n = attrs.shape
    masks = torch.zeros(len(subsets), n, dtype=torch.bool)
    for i, s in enumerate(subsets):
        masks[i, list(s)] = True
    union = torch.tensor(sorted({a for s in subsets for a in s}))
    singles = torch.zeros(len(union), n, dtype=torch.bool)
    singles[torch.arange(len(union)), union] = True
    use_subset = torch.rand(b, 1, generator=gen) < 0.5
    known = torch.where(use_subset,
                        masks[torch.randint(len(subsets), (b,), generator=gen)],
                        singles[torch.randint(len(union), (b,), generator=gen)])
    return encode(attrs, known)


def reveal_fixed(attrs, attr_ids):
    """Design (c): a model trained on one condition always sees these attributes."""
    known = torch.zeros_like(attrs)
    known[:, list(attr_ids)] = True
    return encode(attrs, known)


def cfg_dropout(y, p=0.1, gen=None):
    """Zero whole rows with probability p (classifier-free guidance dropout)."""
    keep = torch.rand(len(y), 1, generator=gen) >= p
    return y * keep


def group_literals(subset, cell):
    """A groups.csv row ("17-28", 3) -> {17: True, 28: True}; bit i of cell is the i-th attribute's value."""
    return {int(a): bool((int(cell) >> i) & 1) for i, a in enumerate(subset.split("-"))}
