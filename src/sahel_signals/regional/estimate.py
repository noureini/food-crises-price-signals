"""Two-way FE estimation with admin1-clustered SEs and vectorised WCB."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.stats as st

from sahel_signals.household.inference import _demean
from sahel_signals.regional import inference as I


def fit(df, y, regs, wcb=(), fe="ent_fe", tim="ym", cl="ent_cl", B=9999, seed=42,
        keep=None, weights=None, prev=None, one_sided=None):
    """OLS on two-way demeaned data.  Returns dict with b, se, p (analytic,
    t_{G-1}), wcb p, within and overall R2, marginal effects.
    ``prev``: column with the untransformed prevalence of the outcome (for
    marginal effects at the mean)."""
    keepcols = [y] + list(keep if keep is not None else regs)
    d = df.dropna(subset=keepcols).copy()
    dm = _demean(d, [y] + list(regs), fe, tim)
    yy = dm[y]; X = np.column_stack([dm[c] for c in regs])
    cidx, G = I.encode(d[cl].to_numpy())
    b, V, e = I.cluster_ols(yy, X, cidx, G)
    # small-sample factor as in Stata (CR1): G/(G-1) * (N-1)/(N-K), K = number
    # of slope regressors (fixed effects absorbed by demeaning)
    N, K = X.shape
    V = I.cr1(V, G, N, K)
    se = np.sqrt(np.diag(V))
    r2w = 1 - np.sum(e ** 2) / np.sum(yy ** 2)
    ytot = d[y].to_numpy(float)
    r2o = 1 - np.sum(e ** 2) / np.sum((ytot - ytot.mean()) ** 2)
    out = {"n": len(d), "n_fe": d[fe].nunique(), "n_cl": G, "r2w": r2w, "r2o": r2o,
           "b": dict(zip(regs, b)), "se": dict(zip(regs, se)),
           "p": {r: float(2 * st.t.sf(abs(b[i] / se[i]), G - 1)) for i, r in enumerate(regs)},
           "V": V, "regs": list(regs), "wcb": {}, "tstar": {}}
    if weights is None and wcb:
        weights = I.draw_weights(G, B, seed)
    for r in wcb:
        j = regs.index(r)
        t, ts = I.wcb_tstats(yy, X, d[cl].to_numpy(), j, weights)
        ok = np.isfinite(ts)
        out["wcb"][r] = float((1 + np.sum(np.abs(ts[ok]) >= abs(t))) / (1 + ok.sum()))
        out["tstar"][r] = (t, ts)
        if one_sided and r in one_sided:
            sgn = one_sided[r]  # -1 => H1: beta<0
            out.setdefault("wcb1", {})[r] = float((1 + np.sum(sgn * ts[ok] >= sgn * t)) / (1 + ok.sum()))
    if prev is not None:
        pbar = float(np.nanmean(d[prev]))
        out["pbar"] = pbar
        out["me_sd"] = {r: float(out["b"][r] * np.nanstd(d[r], ddof=1) * pbar * (1 - pbar)) for r in regs}
        out["me_wsd"] = {r: float(out["b"][r] * np.std(dm[r], ddof=1) * pbar * (1 - pbar)) for r in regs}
        out["sd"] = {r: float(np.nanstd(d[r], ddof=1)) for r in regs}
    out["wsd"] = {r: float(np.std(dm[r], ddof=1)) for r in regs}   # within (two-way demeaned) SD
    out["sample_index"] = d.index
    return out


def wald(res, names, R=None, r=None):
    idx = [res["regs"].index(n) for n in names]
    bb = np.array([res["b"][n] for n in names]); V = res["V"][np.ix_(idx, idx)]
    if R is None:
        R = np.eye(len(names)); r = np.zeros(len(names))
    d = R @ bb - r
    chi2 = float(d @ np.linalg.solve(R @ V @ R.T, d))
    return chi2, float(st.chi2.sf(chi2, R.shape[0]))


def stars(p):
    return "^{***}" if p < .001 else "^{**}" if p < .01 else "^{*}" if p < .05 else ""
