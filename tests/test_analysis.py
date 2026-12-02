import numpy as np

import analyze_study as S


def test_trend_rho_zero_variance_is_zero_and_monotone_is_one():
    M = np.array([[0.2] * 6, [0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]], float)
    rho, _, den = S.trend_rho(M)
    assert rho.tolist() == [0.0, 1.0, -1.0]
    assert den[0] == 0


def test_permutation_null_centred_and_p_bounds():
    rng = np.random.default_rng(0)
    M = rng.random((30, 6))
    rho, Rc, den = S.trend_rho(M)
    null = S.perm_null(Rc, den, rng, n=2000)
    assert abs(null.mean()) < 0.02
    p = S.p_dir(1.0, null, 1)
    assert 0 < p <= 1 / 2001 * 2


def test_holm_monotone_and_capped():
    adj = S.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
