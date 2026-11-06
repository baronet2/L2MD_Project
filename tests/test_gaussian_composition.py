from flowtoy.gaussian_composition import naive_final_variance, single_final_variance


def test_single_condition_transports_correctly():
    assert abs(single_final_variance(1.0) - 0.5) < 0.005  # s^2


def test_naive_w1_matches_proof_not_target():
    v = naive_final_variance(1.0, 1.0)
    assert abs(v - 0.25) < 0.005  # (s^2)^(2w)
    assert abs(v - 1 / 3) > 0.05  # correct p(x|A,B) variance


def test_naive_w2():
    assert abs(naive_final_variance(1.0, 2.0) - 0.0625) < 0.003
