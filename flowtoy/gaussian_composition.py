"""Numerical check of the Gaussian counterexample in docs/naive_composition_proof.pdf (Theorem 1).

Prior x1 ~ N(0, I), two observations A = x1 + eps_A, B = x1 + eps_B with eps ~ N(0, sigma2 I), both observed
at 0. Then p(x|A) = p(x|B) = N(0, s2 I) with s2 = sigma2 / (1 + sigma2), the true p(x|A,B) has variance
sigma2 / (sigma2 + 2), and the theorem says naive composition with weight w ends at variance s2 ** (2 w).
"""
import torch

from flowtoy.analytic import gmm_velocity
from flowtoy.sample import compose, euler

ORIGIN = torch.zeros(1, 2)
ONE = torch.ones(1)


def gaussian_velocity(var):
    """Exact flow-matching velocity for the target N(0, var I) in 2D."""
    return lambda x, t: gmm_velocity(x, t, ORIGIN, ONE, var ** 0.5)


def _final_variance(vfn, n, n_steps, seed):
    x0 = torch.randn(n, 2, generator=torch.Generator().manual_seed(seed))
    return euler(vfn, x0, n_steps).var(0).mean().item()


def single_final_variance(sigma2, n=200_000, n_steps=2000, seed=0):
    s2 = sigma2 / (1 + sigma2)
    return _final_variance(gaussian_velocity(s2), n, n_steps, seed)


def naive_final_variance(sigma2, w, n=200_000, n_steps=2000, seed=0):
    s2 = sigma2 / (1 + sigma2)
    v_u, v_a = gaussian_velocity(1.0), gaussian_velocity(s2)
    return _final_variance(compose(v_u, [v_a, v_a], [w, w]), n, n_steps, seed)
