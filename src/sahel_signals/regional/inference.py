"""Vectorised few-cluster inference for the region-level regressions.

* ``wcb``: wild-cluster bootstrap (Rademacher, restricted residuals) for
  H0: beta_j = 0, numerically identical in design to
  ``household.inference._wcb_p`` but vectorised over draws, so that 9,999
  replications take seconds rather than minutes.  Draws can be supplied
  externally (``weights``) so that several hypotheses share the same
  bootstrap draws, as required for Romano-Wolf.
* ``romano_wolf``: step-down family-wise error control from bootstrap
  t-statistics (Romano & Wolf 2005; Clarke, Romano & Wolf 2020).
* ``bh``: Benjamini-Hochberg q-values.
"""
from __future__ import annotations

import numpy as np


def cluster_ols(y, X, cl_idx, n_cl):
    XtXinv = np.linalg.inv(X.T @ X)
    beta = XtXinv @ (X.T @ y)
    e = y - X @ beta
    S = np.zeros((n_cl, X.shape[1]))
    np.add.at(S, cl_idx, X * e[:, None])
    V = XtXinv @ (S.T @ S) @ XtXinv
    return beta, V, e


def cr1(V, G, N, K):
    """Stata's small-sample correction of the cluster-robust covariance
    (CR1): V * G/(G-1) * (N-1)/(N-K).  Wild-bootstrap p-values are not
    affected (the factor scales the observed and bootstrap t alike)."""
    return V * (G / (G - 1)) * ((N - 1) / (N - K))


def encode(clusters):
    u, idx = np.unique(np.asarray(clusters), return_inverse=True)
    return idx, len(u)


def draw_weights(n_cl, n_boot=9999, seed=42):
    rng = np.random.default_rng(seed)
    return np.where(rng.random((n_boot, n_cl)) < 0.5, -1.0, 1.0)


def wcb_tstats(y, X, clusters, j, weights):
    """Observed t and bootstrap t* (under H0: beta_j=0) for column j."""
    cl_idx, n_cl = encode(clusters)
    beta, V, _ = cluster_ols(y, X, cl_idx, n_cl)
    t_obs = beta[j] / np.sqrt(V[j, j])
    Xr = np.delete(X, j, axis=1)
    if Xr.shape[1]:
        br = np.linalg.lstsq(Xr, y, rcond=None)[0]
        yhat = Xr @ br
    else:
        yhat = np.zeros_like(y)
    er = y - yhat
    XtXinv = np.linalg.inv(X.T @ X)
    A = XtXinv @ X.T                                   # k x n
    k = X.shape[1]
    tstar = np.empty(weights.shape[0])
    for s in range(0, weights.shape[0], 500):
        W = weights[s:s + 500][:, cl_idx]              # b x n
        Ystar = yhat[None, :] + W * er[None, :]        # b x n
        B = Ystar @ A.T                                # b x k
        E = Ystar - B @ X.T                            # b x n
        # cluster scores: for each draw, S_g = sum_{i in g} x_i e_i
        Sg = np.zeros((W.shape[0], n_cl, k))
        G = np.zeros((len(cl_idx), n_cl)); G[np.arange(len(cl_idx)), cl_idx] = 1.0
        for c in range(k):
            Sg[:, :, c] = (E * X[:, c][None, :]) @ G
        # V_jj = row j of XtXinv applied: v = XtXinv[j] ; var = sum_g (Sg v)^2
        v = XtXinv[j]
        q = Sg @ v                                      # b x n_cl
        varj = np.sum(q ** 2, axis=1)
        tstar[s:s + W.shape[0]] = B[:, j] / np.sqrt(varj)
    return float(t_obs), tstar


def wcb(y, X, clusters, j, n_boot=9999, seed=42, weights=None):
    if weights is None:
        _, n_cl = encode(clusters)
        weights = draw_weights(n_cl, n_boot, seed)
    t, ts = wcb_tstats(y, X, clusters, j, weights)
    ok = np.isfinite(ts)
    p = (1 + np.sum(np.abs(ts[ok]) >= abs(t))) / (1 + ok.sum())
    return t, float(p)


def romano_wolf(t_obs, t_boot):
    """Step-down RW adjusted p-values.  t_obs: (m,), t_boot: (B, m)."""
    t_obs = np.abs(np.asarray(t_obs, float))
    tb = np.abs(np.asarray(t_boot, float))
    m = len(t_obs)
    order = np.argsort(-t_obs)
    padj = np.empty(m)
    prev = 0.0
    for r, j in enumerate(order):
        rest = order[r:]
        mx = np.nanmax(tb[:, rest], axis=1)
        p = (1 + np.sum(mx >= t_obs[j])) / (1 + len(mx))
        prev = max(prev, p)
        padj[j] = prev
    return padj


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    q = np.empty(m)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        j = o[r]
        prev = min(prev, p[j] * m / (r + 1))
        q[j] = prev
    return q
