"""Monte Carlo entropy H and regime distance D of a forecast mixture.

One implementation for every simulated H and D in the paper: market level
(scripts/analysis/07), admin2 and region pools (scripts/analysis/07
``admin2_pooled_signals``, ``sahel_signals.regional.region``) and the
comparison models (``sahel_signals.regional.variants``, SI S22-S24).

    H = -E_f[log f(Y)],   D = E_f[log f(Y) - log f_0(Y)],   Y ~ f,

where f is a K-component Laplace (or Gaussian) mixture and f_0 the country
Laplace baseline.  Each row is simulated with its own random stream, seeded by
(SEED, a hash of the row's identity: country, unit and month), so a row's draws
do not depend on which other rows are computed or in what order.  Identical
mixtures therefore always give identical H and D.

The number of draws is a precision setting.  ``N_DRAWS`` is the smallest round
number at which the mean Monte Carlo standard error of the pooled H and D is
below 1 % of their within-unit SD over the household window (at 20,000 draws it
is 2.8 % for H and 1.9 % for D at region level), and coefficients agree across
seeds.
"""
from __future__ import annotations

import zlib

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

N_DRAWS = 200_000
SEED = 42


def row_keys(*cols) -> np.ndarray:
    """Stable 32-bit keys from row identities (e.g. country, unit, month)."""
    parts = [np.asarray(c).astype(str) for c in cols]
    joined = ["|".join(t) for t in zip(*parts)]
    return np.array([zlib.crc32(s.encode("utf-8")) for s in joined], dtype=np.uint64)


def month_str(dates) -> np.ndarray:
    import pandas as pd
    return pd.to_datetime(pd.Series(np.asarray(dates))).dt.strftime("%Y-%m").to_numpy()


def mc_entropy_divergence(alpha, mu, b, mu0, b0, keys, kind: str = "laplace",
                          n_draws: int | None = None, seed: int | None = None):
    """H, D and their Monte Carlo standard errors, one row per mixture.

    alpha, mu, b: (N, K) arrays (zero-weight padding allowed); mu0, b0: (N,)
    Laplace baseline; keys: (N,) row identities from ``row_keys``.
    """
    S = int(N_DRAWS if n_draws is None else n_draws)
    sd = int(SEED if seed is None else seed)
    alpha = np.asarray(alpha, float); mu = np.asarray(mu, float); b = np.asarray(b, float)
    mu0 = np.asarray(mu0, float); b0 = np.asarray(b0, float)
    N, K = alpha.shape
    H = np.full(N, np.nan); D = np.full(N, np.nan)
    H_se = np.full(N, np.nan); D_se = np.full(N, np.nan)
    for i in range(N):
        a = alpha[i]
        s = a.sum()
        if not np.isfinite(s) or s <= 0:
            continue
        a = a / s
        keep = a > 0
        a, m, sc = a[keep], mu[i, keep], b[i, keep]
        rng = np.random.default_rng([sd, int(keys[i])])
        comp = np.searchsorted(np.cumsum(a), rng.random(S), side="right").clip(0, len(a) - 1)
        if kind == "laplace":
            x = rng.laplace(m[comp], sc[comp])
            lk = -np.log(2.0 * sc)[None, :] - np.abs(x[:, None] - m[None, :]) / sc[None, :]
        else:
            x = rng.normal(m[comp], sc[comp])
            lk = norm.logpdf(x[:, None], m[None, :], sc[None, :])
        lf = logsumexp(np.log(a)[None, :] + lk, axis=1)
        lf0 = -np.log(2.0 * b0[i]) - np.abs(x - mu0[i]) / b0[i]
        d = lf - lf0
        H[i] = -lf.mean(); D[i] = d.mean()
        H_se[i] = lf.std(ddof=1) / np.sqrt(S); D_se[i] = d.std(ddof=1) / np.sqrt(S)
    return H, D, H_se, D_se
