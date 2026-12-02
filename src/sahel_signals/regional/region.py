"""Region (admin1)-month panels for the household-coping regressions.

Why a region panel
------------------
The rCSI prevalence in HFID is produced at the region (admin1) level: it is
identical for every admin2 unit of a region in a given month (checked: the
within-region standard deviation is exactly 0 in every region-month).  The
outcome therefore varies only across regions and months, and the estimation
unit is the region-month.

How region signals are built (same rule and same code as admin2)
----------------------------------------------------------------
The paper never averages signals.  At admin2 it pools the one-month-ahead
predictive densities of the monitored markets into one equal-weight mixture
and computes U, H, D and kappa from that mixture
(scripts/analysis/07_density_signals.py, ``admin2_pooled_signals``; H and D
by the paper's Monte Carlo, ``sahel_signals.mc_signals``).  The region signals are produced by
that same function, with the region in place of the admin2:

    f_r,t(x) = (1/|M_r|) * sum_{m in M_r} f_m,t(x)

Path A is the paper's market-level rolling-anchor exceedance probability
(scripts/analysis/14, ``p_exceed_roll``) averaged over the region's markets,
as script 14 does for admin2 (``aggregate_to_admin2``).

Comparison rules (same panel, other aggregations):
  * ``wavg_admin2``: mean of the admin2 signals weighted by their number of
    markets, so that every market counts once.
  * ``agm``: adjusted group means (Croon & van Veldhoven 2007) of the paper's
    market-level signals, the micro-macro estimator for a group-level outcome
    with lower-level predictors.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.data.load_hfid import load_hfid, _normalize_admin_name
from sahel_signals.regional.variants import s07

SIG = ["U_a", "H_a", "D_a", "kappa_a"]
EPS = 1e-3
# Spelling differences between the market panel and HFID region names.
ADMIN1_ALIAS = {("Mali", "TOMBOUCTOU"): "TIMBUKTU",
                ("Niger", "TILLABERI"): "TILLABERY"}


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------
# Market-level mixtures and signals: the paper's function, cached
# ----------------------------------------------------------------------
def market_signals(cfg, refresh: bool = False) -> pd.DataFrame:
    out = Path(cfg.root) / "outputs/intermediate/market_signals_full.parquet"
    if out.exists() and not refresh:
        ms = pd.read_parquet(out)
    else:
        S = s07()
        ms, _ = S.market_level_signals(cfg, S.load_splits(cfg), S.load_mdn(cfg, h=1))
        out.parent.mkdir(parents=True, exist_ok=True)
        ms.to_parquet(out, index=False)
    ms["Date"] = pd.to_datetime(ms["Date"])
    ms.attrs["K"] = int(sum(c.startswith("alpha_") for c in ms.columns))
    return ms


# ----------------------------------------------------------------------
# Market -> region map (HFID region names)
# ----------------------------------------------------------------------
def market_units(cfg) -> pd.DataFrame:
    """(Country, market, Date) -> admin2, region.  The admin2 of each
    market-month is the paper's own map (``load_market_admin2`` in
    scripts/analysis/07); the region is the market's admin1, in HFID spelling."""
    ma = s07().load_market_admin2(cfg)[["Country", "market", "Date", "admin2"]]
    ma = ma.dropna(subset=["admin2"]).drop_duplicates(["Country", "market", "Date"]).copy()
    ma["Date"] = pd.to_datetime(ma["Date"])
    frames = [pd.read_parquet(getattr(cfg.paths.processed, k)) for k in ("train", "validation", "test")]
    ext = Path(cfg.root) / "data/processed/test_extended.parquet"
    if ext.exists():
        frames.append(pd.read_parquet(ext))
    d = pd.concat(frames, ignore_index=True)
    a1 = d[["Country", "market", "admin1"]].dropna().drop_duplicates(["Country", "market"]).copy()
    a1["region"] = [ADMIN1_ALIAS.get((c, a), a) for c, a in
                    zip(a1["Country"], a1["admin1"].astype(str).apply(_normalize_admin_name))]
    return ma.merge(a1[["Country", "market", "region"]], on=["Country", "market"], how="inner")


def _path_a_region(cfg) -> pd.DataFrame:
    p = pd.read_parquet(Path(cfg.root) / "outputs/tables/path_a_market_roll.parquet")
    p["Date"] = pd.to_datetime(p["Date"])
    p = p.merge(market_units(cfg)[["Country", "market", "Date", "region"]],
                on=["Country", "market", "Date"], how="inner")
    return (p.groupby(["Country", "region", "Date"])["p_exceed_roll"].mean()
              .rename("path_a").reset_index())


# ----------------------------------------------------------------------
# Region signals
# ----------------------------------------------------------------------
def region_signals(cfg, ms: pd.DataFrame | None = None) -> pd.DataFrame:
    """Region-month signals from the paper's ``admin2_pooled_signals`` with the
    market -> region map in place of market -> admin2."""
    if ms is None:
        ms = market_signals(cfg)
    mu = market_units(cfg)
    reg_map = mu[["Country", "market", "Date"]].assign(admin2=mu["region"])
    r = s07().admin2_pooled_signals(ms, reg_map, K=ms.attrs["K"])
    r = r.rename(columns={"admin2_norm": "region"}).drop(columns=["admin2"])
    r["Date"] = pd.to_datetime(r["Date"])
    r = r.merge(_path_a_region(cfg), on=["Country", "region", "Date"], how="left")
    r["rule"] = "pooled"
    return r


def wavg_admin2(cfg) -> pd.DataFrame:
    """Mean of the admin2 signals weighted by each admin2's number of markets
    (every market counts once, as in the pooling rule).  For U and Path A,
    which are linear in the density, this equals the pooled region value; for
    H, D and kappa it differs by the non-linearity of the functional."""
    root = Path(cfg.root)
    a2 = pd.read_csv(root / "outputs/tables/food_price_signals_admin2_by_month.csv", parse_dates=["Date"])
    pa = pd.read_parquet(root / "outputs/tables/path_a_admin2_panel.parquet")[
        ["Country", "admin2_norm", "Date", "mean_p_exceed_roll"]]
    pa["Date"] = pd.to_datetime(pa["Date"])
    a2 = a2.merge(pa, on=["Country", "admin2_norm", "Date"], how="left")
    m = market_units(cfg)
    m["admin2_norm"] = m["admin2"].apply(_normalize_admin_name)
    m = m[["Country", "admin2_norm", "region"]].drop_duplicates(["Country", "admin2_norm"])
    a2 = a2.merge(m, on=["Country", "admin2_norm"], how="inner")
    a2 = a2.rename(columns={"mean_p_exceed_roll": "path_a"})

    def wmean(g):
        w = g["n_markets"].to_numpy(float)
        out = {}
        for c in SIG + ["path_a"]:
            x = g[c].to_numpy(float); ok = np.isfinite(x)
            out[c] = float(np.sum(w[ok] * x[ok]) / w[ok].sum()) if ok.any() else np.nan
        out["n_markets"] = int(w.sum())
        return pd.Series(out)

    g = a2.groupby(["Country", "region", "Date", "split"]).apply(wmean).reset_index()
    g["rule"] = "wavg_admin2"
    return g


def adjusted_group_means(cfg, ms: pd.DataFrame | None = None, pooled: pd.DataFrame | None = None):
    """Croon & van Veldhoven (2007) adjusted group means of the paper's
    market-level signals (U, H, D, kappa).

    Market signal x_{m,r,t} = xi_{r,t} + e_{m,r,t}.  With region and month
    fixed effects in the outcome model, what matters is the region-month
    deviation from the month mean.  Let Sigma_W be the pooled within
    region-month covariance of market signals and Sigma_B the covariance of
    the latent region-month component (after removing month means).  The
    best linear predictor of xi given the observed mean of n_rt markets is

        xi_hat = mu_t + Sigma_B (Sigma_B + Sigma_W / n_rt)^{-1} (xbar_rt - mu_t)

    which shrinks regions monitored by few markets towards the month mean.
    Returns (table, Sigma_W, Sigma_B).
    """
    if ms is None:
        ms = market_signals(cfg)
    cols = ["U", "H", "D", "kappa"]
    d = ms.merge(market_units(cfg), on=["Country", "market", "Date"], how="inner").dropna(subset=cols)
    keys = ["Country", "region", "Date", "split"]
    g = d.groupby(keys)
    xbar = g[cols].mean()
    n = g.size().rename("n")
    dev = d[cols].to_numpy(float) - xbar.loc[pd.MultiIndex.from_frame(d[keys])].to_numpy(float)
    Sw = dev.T @ dev / max(int((n - 1).clip(lower=0).sum()), 1)
    xb = xbar.reset_index().merge(n.reset_index(), on=keys)
    mu_t = xb.groupby("Date")[cols].transform("mean").to_numpy(float)
    z = xb[cols].to_numpy(float) - mu_t
    Sb = np.cov(z.T, ddof=1) - Sw * np.mean(1.0 / xb["n"].to_numpy(float))
    ev, V = np.linalg.eigh(Sb); Sb = (V * np.clip(ev, 1e-12, None)) @ V.T
    adj = np.array([Sb @ np.linalg.solve(Sb + Sw / nn, z[i])
                    for i, nn in enumerate(xb["n"].to_numpy(float))])
    out = xb[keys + ["n"]].rename(columns={"n": "n_markets"}).copy()
    for j, c in enumerate(cols):
        out[c + "_a"] = mu_t[:, j] + adj[:, j]
    out["rule"] = "agm"
    out = out.merge(_path_a_region(cfg), on=["Country", "region", "Date"], how="left")
    return out, Sw, Sb


# ----------------------------------------------------------------------
# Outcomes and estimation panel
# ----------------------------------------------------------------------
def region_outcomes(cfg) -> pd.DataFrame:
    h = load_hfid(Path(cfg.root) / "data/raw/hfid/HFID_hv1.csv")
    h["ym"] = h["year_month_dt"].dt.to_period("M")
    cols = {"rcsi_rt mean": "rcsi_mean", "rcsi_rt max": "rcsi_max", "rcsi_rt min": "rcsi_min",
            "fcs_rt mean": "fcs_mean"}
    return (h.rename(columns=cols).groupby(["Country", "admin1_norm", "ym"])[list(cols.values())]
              .first().reset_index().rename(columns={"admin1_norm": "region"}))


def build(cfg, sig: pd.DataFrame, lead_max: int = 5, splits=("test", "extended")) -> pd.DataFrame:
    """Region-month estimation panel: signals dated t (the one-month-ahead
    forecast made with information to t-1), outcomes at t+k in calendar
    months, logit outcomes y_{stat}_{k}.  The paper's horizon is h = k + 1."""
    s = sig[sig["split"].isin(splits)].copy()
    s["Date"] = pd.to_datetime(s["Date"])
    s["ym"] = s["Date"].dt.to_period("M")
    o = region_outcomes(cfg)
    for k in range(lead_max + 1):
        ok = o.copy(); ok["ym"] = ok["ym"] - k
        ok = ok.rename(columns={c: f"{c}_lead_{k}" for c in ("rcsi_mean", "rcsi_max", "rcsi_min", "fcs_mean")})
        s = s.merge(ok, on=["Country", "region", "ym"], how="left")
        for st in ("mean", "max", "min"):
            s[f"y_{st}_{k}"] = logit(s[f"rcsi_{st}_lead_{k}"])
    s["ent_fe"] = s["Country"] + "::" + s["region"]
    s["ent_cl"] = s["ent_fe"]
    s["ym"] = s["ym"].astype(str)
    s["cal_month"] = s["Date"].dt.month
    return s.reset_index(drop=True)
