import torch

from celebaflow.data import PAIRS, observed_labels


def test_observed_labels_rules():
    full = torch.tensor([[1, 1], [1, 0], [0, 1], [0, 0]], dtype=torch.bool)
    assert (observed_labels(full, p_joint=1.0) == full.float()).all()
    y = observed_labels(full, p_joint=0.0)
    assert y[0].sum() == 1
    assert (y[1:] == full[1:].float()).all()


def test_pairs_entries():
    assert PAIRS["glasses_female"] == [("Glasses", "Eyeglasses", True), ("Female", "Male", False)]
