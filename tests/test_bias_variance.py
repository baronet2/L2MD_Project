import numpy as np
import torch

from celebaflow.bias_variance import (MomentSums, _sq, estimates, field_lambda, jackknife_se,
                                    paired_jdiag)

R, D = 4, 50


def synthetic(gen, n):
    """R replicate (J, P) pairs at n points: J = g + noise, P = g + bias + correlated noise.

    Per coordinate: var(J) = sj2, var(P) = sp2, corr(J noise, P noise) = rho, bias = bc.
    Per vector (D coordinates): var_J = D*sj2, var_P = D*sp2, cov = D*rho*sqrt(sj2*sp2), b2 = D*bc^2.
    Closed form: lambda* = (var_P + b2 - cov) / (var_J + var_P + b2 - 2 cov)."""
    sj2, sp2, rho, bc = 1.0, 2.0, 0.3, 0.5
    g = torch.randn(1, n, D, generator=gen)
    z1, z2 = torch.randn(2, R, n, D, generator=gen)
    J = g + sj2 ** 0.5 * z1
    P = g + bc + sp2 ** 0.5 * (rho * z1 + (1 - rho ** 2) ** 0.5 * z2)
    truth = dict(var_J=D * sj2, var_P=D * sp2, cov=D * rho * (sj2 * sp2) ** 0.5, b2=D * bc ** 2)
    truth["lam"] = (truth["var_P"] + truth["b2"] - truth["cov"]) / (
        truth["var_J"] + truth["var_P"] + truth["b2"] - 2 * truth["cov"])
    return J, P, truth


def test_estimators_unbiased_on_synthetic():
    gen = torch.Generator().manual_seed(0)
    n = 2000
    J, P, truth = synthetic(gen, n)
    per_point = {k: [] for k in ("var_J", "var_P", "cov", "b2")}
    for i in range(n):
        e = estimates(J[:, i:i + 1], P[:, i:i + 1])
        for k in per_point:
            per_point[k].append(float(e[k]))
    for k, vals in per_point.items():
        vals = np.array(vals)
        se = vals.std(ddof=1) / np.sqrt(n)
        assert abs(vals.mean() - truth[k]) < 3 * se, (k, vals.mean(), truth[k], se)

    sums = MomentSums(R, n_t=1)
    sums.add(J, P, 0)
    assert abs(sums.lambda_star() - truth["lam"]) < 0.02


def test_loo_excludes_own_model():
    gen = torch.Generator().manual_seed(1)
    J, P, _ = synthetic(gen, 20)
    a = MomentSums(R, n_t=1)
    a.add(J, P, 0)
    J2, P2 = J.clone(), P.clone()
    J2[0] += 5.0
    P2[0] -= 3.0
    b = MomentSums(R, n_t=1)
    b.add(J2, P2, 0)
    assert a.lambda_star(subset=0) == b.lambda_star(subset=0)
    assert a.lambda_star(subset=1) != b.lambda_star(subset=1)


def test_degenerate_gives_nan():
    J = torch.randn(1, 5, D).expand(R, 5, D).clone()
    sums = MomentSums(R, n_t=1)
    sums.add(J, J.clone(), 0)  # identical replicates and J = P, so every moment is 0
    assert np.isnan(sums.lambda_star())
    assert "zero_denominator" in sums.flags()


def test_field_lambda_closed_form():
    gen = torch.Generator().manual_seed(2)
    J, P, _ = synthetic(gen, 10)
    num, den = field_lambda(J, P, J_ref=J)
    assert abs(float(num / den) - 1.0) < 1e-6
    num, den = field_lambda(J, P, J_ref=P)
    assert abs(float(num / den)) < 1e-6


def test_jackknife_se():
    # for the sample mean, the jackknife SE equals the usual standard error
    x = np.array([1.0, 2.0, 4.0, 7.0])
    loo_means = np.array([np.delete(x, i).mean() for i in range(4)])
    assert abs(jackknife_se(loo_means) - x.std(ddof=1) / 2) < 1e-12


def test_paired_jdiag_unbiased_when_conditions_share_noise():
    # Same mean in both conditions, but replicate r shares a large noise component across them,
    # as conditions do when they reuse the same single-label draws for a replicate id.
    gen = torch.Generator().manual_seed(3)
    g = torch.randn(D, generator=gen)
    paired, unpaired = [], []
    for _ in range(500):
        shared = 3.0 * torch.randn(R, 1, D, generator=gen)
        Ja = g + shared + 0.5 * torch.randn(R, 1, D, generator=gen)
        Jc = g + shared + 0.5 * torch.randn(R, 1, D, generator=gen)
        paired.append(paired_jdiag(Ja, Jc))
        # the earlier statistic: |mean Ja - mean Jc|^2 - (var_a / R + var_c / R)
        unpaired.append(_sq(Ja.mean(0) - Jc.mean(0))
                        - (estimates(Ja, Ja)["var_J"] + estimates(Jc, Jc)["var_J"]) / R)
    paired, unpaired = np.array(paired), np.array(unpaired)
    assert abs(paired.mean()) < 3 * paired.std(ddof=1) / np.sqrt(len(paired))
    # the unpaired statistic subtracts shared variance it should not, so it is clearly negative
    assert unpaired.mean() < -3 * unpaired.std(ddof=1) / np.sqrt(len(unpaired))
