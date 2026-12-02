"""Helpers shared by the household-coping regressions.

Few-cluster inference helpers: z-scoring, two-way demeaning, cluster-robust
OLS and wild-cluster bootstrap p-values.
"""

from __future__ import annotations


import numpy as np


import pandas as pd


from sahel_signals.household import exposure as k68


from sahel_signals.household import novelty as kme


compute_ae = k68.compute_admin2_ambiguity_exposure


load_hfid_outcomes = k68.load_hfid_outcomes


load_ch_share35 = k68.load_ch_share35


join_outcomes = k68.join_outcomes


_logit = k68._logit


build_novelty = kme.build_novelty_exposure


SIGNALS = ["U_a", "H_a", "D_a", "kappa_a"]


def _z(s) -> np.ndarray:
    v = np.asarray(s, dtype=float)
    sd = np.nanstd(v, ddof=1)
    return (v - np.nanmean(v)) / sd if sd > 0 else v * 0.0


def _demean(df: pd.DataFrame, cols: list[str], ent: str, tim: str,
              n_iter: int = 60) -> dict[str, np.ndarray]:
    e, t = df[ent].to_numpy(), df[tim].to_numpy()
    out = {}
    for c in cols:
        x = df[c].to_numpy(dtype=float).copy()
        for _ in range(n_iter):
            x = x - pd.Series(x).groupby(e).transform("mean").to_numpy()
            x = x - pd.Series(x).groupby(t).transform("mean").to_numpy()
        out[c] = x
    return out


def _cluster_ols(y: np.ndarray, X: np.ndarray, clusters: np.ndarray):
    XtXinv = np.linalg.inv(X.T @ X)
    beta = XtXinv @ (X.T @ y)
    e = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(clusters):
        Xg, eg = X[clusters == g], e[clusters == g]
        s = Xg.T @ eg
        meat += np.outer(s, s)
    V = XtXinv @ meat @ XtXinv
    return beta, V, e


def _wcb_p(y: np.ndarray, X: np.ndarray, clusters: np.ndarray, j: int,
             n_boot: int = 9999, seed: int = 42) -> tuple[float, float]:
    """Wild-cluster bootstrap p-value for H0: beta_j = 0 (Rademacher,
    restricted residuals). p = (1 + #{|t*| >= |t|}) / (1 + #valid draws)
    (Davidson-MacKinnon convention: never zero, min = 1/(1+B)). With
    B = 9,999 the smallest attainable p is 1e-4, so the p<0.001 tier is
    reachable (unlike B = 999, where the floor is 0.001)."""
    beta, V, _ = _cluster_ols(y, X, clusters)
    t_obs = beta[j] / np.sqrt(V[j, j])
    Xr = np.delete(X, j, axis=1)
    br, _, _ = _cluster_ols(y, Xr, clusters)
    yhat_r = Xr @ br
    er = y - yhat_r
    rng = np.random.default_rng(seed)
    cl = np.unique(clusters)
    cnt = ok = 0
    for _ in range(n_boot):
        w = {g: (1.0 if rng.random() < 0.5 else -1.0) for g in cl}
        wv = np.array([w[g] for g in clusters])
        ystar = yhat_r + wv * er
        try:
            bs, Vs, _ = _cluster_ols(ystar, X, clusters)
            ts = bs[j] / np.sqrt(Vs[j, j])
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(ts):
            ok += 1
            if abs(ts) >= abs(t_obs):
                cnt += 1
    return float(t_obs), ((1 + cnt) / (1 + ok) if ok else np.nan)
