import torch

from celebaflow.sample import generate


def test_generate_zero_field():
    x0 = torch.randn(3, 3, 8, 8)
    assert torch.equal(generate(lambda x, t: torch.zeros_like(x), x0, n_steps=10), x0)


def test_generate_batches_match_single_pass():
    x0 = torch.randn(5, 3, 8, 8)
    vfn = lambda x, t: -x
    assert torch.allclose(generate(vfn, x0, n_steps=10, batch=2), generate(vfn, x0, n_steps=10, batch=5))
