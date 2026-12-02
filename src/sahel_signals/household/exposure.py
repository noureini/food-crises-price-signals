"""Helpers shared by the household-coping regressions.

Admin2 ambiguity-exposure measures (rolling-SD coefficient of variation and
PELT break counts of market returns, ``compute_admin2_ambiguity_exposure``)
used in the exposure-heterogeneity designs at admin2 and region level.
"""

from __future__ import annotations


import numpy as np


import pandas as pd


try:
    import ruptures as rpt
    _HAS_RPT = True
except ImportError:
    rpt = None
    _HAS_RPT = False


from sahel_signals.household import outcomes as _S56


load_hfid_outcomes = _S56.load_hfid_outcomes


load_ch_share35 = _S56.load_ch_share35


join_outcomes = _S56.join_outcomes


_logit = _S56._logit


ROLLING_WINDOW = 24  # months, matches Fig 1 rolling-stats diagnostic


MIN_ROLLING = 12


BAI_PERRON_MIN_SIZE = 12


def _market_cv_rolling_sd(g: pd.DataFrame) -> float:
    """CV of the 24-month rolling SD of monthly log-returns.  High CV
    means the own-market volatility itself varied heavily across the
    pre-test window -- households in this market have seen multiple
    different volatility regimes."""
    g = g.sort_values("Date")
    r = g["return_price"].astype(float)
    rolling_sd = r.rolling(ROLLING_WINDOW, min_periods=MIN_ROLLING).std(
        ddof=1)
    rolling_sd = rolling_sd.dropna()
    if len(rolling_sd) < 6:
        return np.nan
    mu = float(rolling_sd.mean())
    sd = float(rolling_sd.std(ddof=1))
    if mu <= 0 or not np.isfinite(sd):
        return np.nan
    return sd / mu


def _market_pelt_break_count(g: pd.DataFrame) -> float:
    """Number of Pelt changepoints on the pre-test squared-return
    signal for this market, with a BIC-flavoured penalty so the
    algorithm auto-selects the number of breaks rather than fixing
    it.  Returns NaN if the market has too few observations."""
    if not _HAS_RPT:
        return np.nan
    g = g.sort_values("Date")
    r2 = (g["return_price"].astype(float) ** 2).dropna().to_numpy()
    n = len(r2)
    if n < 3 * BAI_PERRON_MIN_SIZE:
        return np.nan
    # BIC-flavoured penalty: log(n) * var(signal)
    penalty = float(np.log(n) * np.var(r2))
    try:
        algo = rpt.Pelt(model="l2",
                           min_size=BAI_PERRON_MIN_SIZE,
                           jump=1).fit(r2)
        bkps = algo.predict(pen=penalty)
        # ruptures appends the final index as a "pseudo-change" -- drop it
        bkps = [b for b in bkps if b < n]
        return float(len(bkps))
    except Exception:
        return np.nan


def compute_admin2_ambiguity_exposure(
        pretest_panel: pd.DataFrame,
        market_admin: pd.DataFrame) -> pd.DataFrame:
    """Returns a DataFrame indexed by (Country, admin2_norm) with two
    columns: AE_cv (volatility-of-volatility) and AE_bp (Pelt break
    count), both averaged across the admin2's markets on the pre-test
    window only."""
    rows = []
    for (country, market), g in pretest_panel.groupby(["Country", "market"]):
        rows.append({
            "Country": country,
            "market": market,
            "AE_cv_market": _market_cv_rolling_sd(g),
            "AE_bp_market": _market_pelt_break_count(g),
        })
    per_market = pd.DataFrame(rows)
    merged = per_market.merge(
        market_admin[["Country", "market", "admin2", "admin2_norm"]]
                   .drop_duplicates(["Country", "market"]),
        on=["Country", "market"], how="left",
    )
    adm = (merged.groupby(["Country", "admin2_norm"])
                .agg(AE_cv=("AE_cv_market", "mean"),
                       AE_bp=("AE_bp_market", "mean"),
                       n_markets=("market", "nunique"))
                .reset_index())
    # Standardise each exposure measure (z-score) so interaction
    # coefficients are per-SD of exposure.
    for col in ("AE_cv", "AE_bp"):
        s = adm[col]
        mu, sd = float(s.mean()), float(s.std(ddof=1))
        if sd > 0:
            adm[col + "_z"] = (s - mu) / sd
        else:
            adm[col + "_z"] = 0.0
    return adm


PREDICTORS = ["U_a", "H_a", "D_a", "kappa_a"]
