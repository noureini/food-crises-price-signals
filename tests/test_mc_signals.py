import numpy as np

from sahel_signals import mc_signals as MC


def _mix(n, k=3, seed=0):
    r = np.random.default_rng(seed)
    return r.random((n, k)), r.normal(0, 0.05, (n, k)), r.uniform(0.02, 0.1, (n, k))


def test_row_draws_do_not_depend_on_other_rows():
    a, m, b = _mix(5)
    keys = MC.row_keys(["A"] * 5, list("abcde"), ["2021-01"] * 5)
    full = MC.mc_entropy_divergence(a, m, b, np.zeros(5), np.full(5, 0.06), keys, n_draws=2000)
    sub = MC.mc_entropy_divergence(a[[3, 1]], m[[3, 1]], b[[3, 1]], np.zeros(2), np.full(2, 0.06),
                                   keys[[3, 1]], n_draws=2000)
    assert np.allclose(full[0][[3, 1]], sub[0]) and np.allclose(full[1][[3, 1]], sub[1])


def test_zero_weight_padding_is_ignored():
    a, m, b = _mix(1)
    keys = MC.row_keys(["A"], ["x"], ["2021-01"])
    h1 = MC.mc_entropy_divergence(a, m, b, [0.0], [0.06], keys, n_draws=2000)[0]
    pad = lambda x, v: np.hstack([x, np.full((1, 2), v)])
    h2 = MC.mc_entropy_divergence(pad(a, 0.0), pad(m, 0.0), pad(b, 1.0), [0.0], [0.06], keys, n_draws=2000)[0]
    assert np.allclose(h1, h2)
