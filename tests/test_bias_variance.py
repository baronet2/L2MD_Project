import numpy as np
import pytest
import torch

from celebaflow.bias_variance import (MomentSums, conditions_in, correct_overlap, estimates, field_lambda,
                                      jackknife_se, jdiag, overlap_fraction)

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

    sums = MomentSums(R, n_t=1, f=0.0)
    sums.add(J, P, 0)
    assert abs(sums.lambda_star() - truth["lam"]) < 0.02


def test_loo_excludes_own_model():
    gen = torch.Generator().manual_seed(1)
    J, P, _ = synthetic(gen, 20)
    a = MomentSums(R, n_t=1, f=0.0)
    a.add(J, P, 0)
    J2, P2 = J.clone(), P.clone()
    J2[0] += 5.0
    P2[0] -= 3.0
    b = MomentSums(R, n_t=1, f=0.0)
    b.add(J2, P2, 0)
    assert a.lambda_star(subset=0) == b.lambda_star(subset=0)
    assert a.lambda_star(subset=1) != b.lambda_star(subset=1)


def test_degenerate_gives_nan():
    J = torch.randn(1, 5, D).expand(R, 5, D).clone()
    sums = MomentSums(R, n_t=1, f=0.0)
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


N_IMG, M_SUB, R_OV, DIM = 100, 50, 3, 4
F_OV = M_SUB / N_IMG
SIG_J, SIG_P, RHO, BIAS = 1.0, 2.0, 0.3, 0.2


def image_noise(gen):
    """Per-image noise of the N shared images: sd SIG_J (J) and SIG_P (P) per coordinate, correlation RHO."""
    zj, zp = torch.randn(2, N_IMG, DIM, generator=gen)
    return SIG_J * zj, SIG_P * (RHO * zj + (1 - RHO ** 2) ** 0.5 * zp)


def overlapping_replicates(noise, gen):
    """R replicates that are means of the image noise over random m-of-N subsets; P also has a bias BIAS.

    Over images and subsets, a replicate's variance is sigma^2 / m and two replicates share sigma^2 / N."""
    noise_J, noise_P = noise
    subsets = [torch.randperm(N_IMG, generator=gen)[:M_SUB] for _ in range(R_OV)]
    J = torch.stack([noise_J[s].mean(0) for s in subsets])[:, None]
    P = torch.stack([BIAS + noise_P[s].mean(0) for s in subsets])[:, None]
    return J, P


def test_sens_overlap_correction_removes_the_bias_of_b2_for_the_superpopulation_target():
    gen = torch.Generator().manual_seed(5)
    truth = dict(var_J=DIM * SIG_J ** 2 / M_SUB, var_P=DIM * SIG_P ** 2 / M_SUB,
                 cov=DIM * RHO * SIG_J * SIG_P / M_SUB, b2=DIM * BIAS ** 2)
    n_rep = 20000
    raw, corrected = {k: [] for k in truth}, {k: [] for k in truth}
    for _ in range(n_rep):
        sums = MomentSums(R_OV, n_t=1, f=F_OV)
        sums.add(*overlapping_replicates(image_noise(gen), gen), 0)
        for k in truth:
            raw[k].append(sums.terms()[k][0])
            corrected[k].append(sums.terms(sens=True)[k][0])
    for k in truth:
        c, r = np.array(corrected[k]), np.array(raw[k])
        se = c.std(ddof=1) / np.sqrt(n_rep)
        print(f"{k}: true {truth[k]:.5f} corrected {c.mean():.5f} raw {r.mean():.5f} se {se:.5f}")
        assert abs(c.mean() - truth[k]) < 3 * se, k
    # b2 is the term that overlap biases upward; the variances are only rescaled
    b2_se = np.array(corrected["b2"]).std(ddof=1) / np.sqrt(n_rep)
    assert np.mean(raw["b2"]) - truth["b2"] > 3 * b2_se


def test_correct_overlap_formulas_sens():
    raw = dict(var_J=2.0, var_P=4.0, cov=1.0, b2=3.0, var_D=1.5)
    got = correct_overlap(raw, 0.5)
    assert got == dict(var_J=4.0, var_P=8.0, cov=2.0, b2=3.0 - 0.5 * 1.5 / 0.5)


def test_leave_one_out_with_three_replicates_is_finite():
    gen = torch.Generator().manual_seed(6)
    J, P, _ = synthetic(gen, 30)
    sums = MomentSums(3, n_t=1, f=0.36)
    sums.add(J[:3], P[:3], 0)
    assert all(np.isfinite(sums.lambda_star(s)) for s in range(-1, 3))
    with pytest.raises(ValueError):
        MomentSums(2, n_t=1, f=0.36)
    with pytest.raises(ValueError):
        MomentSums(3, n_t=1, f=1.0)


def test_raw_moments_are_unbiased_for_the_finite_population_target():
    # The pool's per-image values are fixed; only the subsets vary. The target is the procedure on these N images.
    gen = torch.Generator().manual_seed(8)
    noise_J, noise_P = image_noise(gen)
    d = (noise_P + BIAS) - noise_J

    def pop_cov(a, b):
        """Per-subset-mean covariance of two per-image fields, with the finite-population correction."""
        return float(((a - a.mean(0)) * (b - b.mean(0))).sum()) / (N_IMG - 1) * (1 / M_SUB - 1 / N_IMG)

    truth = dict(var_J=pop_cov(noise_J, noise_J), var_P=pop_cov(noise_P, noise_P), cov=pop_cov(noise_J, noise_P),
                 b2=float((d.mean(0) ** 2).sum()))
    n_rep = 20000
    got = {k: [] for k in truth}
    for _ in range(n_rep):
        sums = MomentSums(R_OV, n_t=1, f=F_OV)
        sums.add(*overlapping_replicates((noise_J, noise_P), gen), 0)
        for k in truth:
            got[k].append(sums.terms()[k][0])
    for k, vals in got.items():
        vals = np.array(vals)
        se = vals.std(ddof=1) / np.sqrt(n_rep)
        print(f"raw {k}: true {truth[k]:.5f} mean {vals.mean():.5f} se {se:.5f}")
        assert abs(vals.mean() - truth[k]) < 3 * se, k


def test_jdiag_is_zero_in_expectation_for_conditions_drawing_subsets_of_the_same_images():
    # Same J mean and subset size, subsets of the same N images: the raw variance is exactly the variance
    # of the replicate-mean difference, so the statistic averages to 0.
    gen = torch.Generator().manual_seed(7)
    stats = []
    for _ in range(4000):
        noise = image_noise(gen)
        jbar, var = [], []
        for _ in range(2):
            J, P = overlapping_replicates(noise, gen)
            sums = MomentSums(R_OV, n_t=1, f=F_OV)
            sums.add(J, P, 0)
            jbar.append(J.mean(0)[None].numpy())
            var.append(sums.terms()["var_J"][0])
        stats.append(jdiag(jbar[0], jbar[1], var[0], R_OV, var[1], R_OV))
    stats = np.array(stats)
    se = stats.std(ddof=1) / np.sqrt(len(stats))
    print(f"jdiag mean {stats.mean():.5f} se {se:.5f}")
    assert abs(stats.mean()) < 3 * se


def test_flags_mark_high_overlap_only_above_half():
    gen = torch.Generator().manual_seed(9)
    J, P, _ = synthetic(gen, 30)
    for f, expected in ((0.36, False), (0.72, True)):
        sums = MomentSums(3, n_t=1, f=f)
        sums.add(J[:3], P[:3], 0)
        assert ("high_overlap" in sums.flags()) == expected


def test_conditions_in_reads_last_pt_and_skips_refs(tmp_path):
    for name in ["center_r2", "center_r1", "m_low_r1", "ref_r1"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "last.pt").write_text("")
    (tmp_path / "center_r3").mkdir()
    (tmp_path / "center_r3" / "best.pt").write_text("")
    found = conditions_in(tmp_path)
    assert set(found) == {"center", "m_low"}
    assert [p.split("/")[-2] for p in found["center"]] == ["center_r1", "center_r2"]


def test_overlap_fraction_reads_m_from_the_pool(tmp_path):
    np.savez(tmp_path / "m_low_r1.npz", m=250)
    assert overlap_fraction("m_low", tmp_path) == 250 / 1387


def test_overlap_fraction_uses_pair_total(tmp_path):
    np.savez(tmp_path / "p_r1.npz", m=500, n_ab_total=5000)
    assert overlap_fraction("p", tmp_path) == 0.1


def test_overlap_fraction_without_total_still_uses_1387(tmp_path):
    np.savez(tmp_path / "q_r1.npz", m=500)
    assert overlap_fraction("q", tmp_path) == 500 / 1387
