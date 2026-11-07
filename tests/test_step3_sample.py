import pytest
import torch

from celebaflow.conditions import make_y
from celebaflow.step3_sample import fixed_noise, guidance_terms, velocity


class Stub:
    """A model whose field is constant in x: c0 + (y . u)^2, so joint != product and models differ at y = 0."""
    def __init__(self, c0, seed):
        self.c0, self.u = c0, torch.randn(80, generator=torch.Generator().manual_seed(seed))

    def __call__(self, x, t, y):
        value = self.c0 if y is None else self.c0 + (y @ self.u) ** 2
        return torch.zeros_like(x) + torch.as_tensor(value).reshape(-1, 1, 1, 1)

    def at(self, literals):
        return self.c0 + float(make_y(literals) @ self.u) ** 2


X = torch.zeros(2, 3, 4, 4)
LITS = {3: True, 7: False}


def value(vfn):
    out = vfn(X, 0.5)
    assert torch.allclose(out, out.flatten()[0].expand_as(out))
    return float(out.flatten()[0])


def test_single_model_designs():
    cond, stage1 = Stub(0.3, 0), Stub(-1.0, 9)
    models = {"cond": cond}
    vu = cond.at({})
    w = 2.5
    product = vu + w * sum(cond.at({a: v}) - vu for a, v in LITS.items())
    joint = vu + w * (cond.at(LITS) - vu)
    assert value(velocity(guidance_terms(models, LITS, "product"), w)) == pytest.approx(product, rel=1e-5)
    assert value(velocity(guidance_terms(models, LITS, "joint"), w)) == pytest.approx(joint, rel=1e-5)
    assert value(velocity(guidance_terms(models, LITS, "joint"), 0.0)) == pytest.approx(vu, rel=1e-5)
    single = vu + w * (cond.at({7: False}) - vu)
    assert value(velocity(guidance_terms(models, {7: False}, "product"), w)) == pytest.approx(single, rel=1e-5)


def test_separate_models_differences_within_one_model():
    p3, p7, joint_model, stage1 = Stub(0.1, 1), Stub(0.7, 2), Stub(-0.4, 3), Stub(2.0, 4)
    models = {"joint": joint_model, "single": {3: p3, 7: p7}}
    w = 3.0
    diffs = (p3.at({3: True}) - p3.at({})) + (p7.at({7: False}) - p7.at({}))
    terms = guidance_terms(models, LITS, "product")
    assert value(velocity(terms, w, base=stage1)) == pytest.approx(2.0 + w * diffs, rel=1e-5)
    c_sym = (p3.at({}) + p7.at({})) / 2
    assert value(velocity(terms, w)) == pytest.approx(c_sym + w * diffs, rel=1e-5)
    jt = guidance_terms(models, LITS, "joint")
    assert value(velocity(jt, w, base=stage1)) == pytest.approx(2.0 + w * (joint_model.at(LITS) - joint_model.at({})),
                                                                rel=1e-5)
    assert value(velocity(jt, 0.0)) == pytest.approx(joint_model.at({}), rel=1e-5)


def test_fixed_noise_reproducible():
    assert torch.equal(fixed_noise(4, seed=0), fixed_noise(4, seed=0))
    assert not torch.equal(fixed_noise(4, seed=0), fixed_noise(4, seed=1))
    assert fixed_noise(4).shape == (4, 3, 64, 64)


def test_fixed_noise_prefix():
    assert torch.equal(fixed_noise(20), fixed_noise(100)[:20])
