"""Admin2- and admin1-month estimation panels for the household regressions.

``build(cfg, sig)`` takes ANY admin2-month signal table (the paper's MDN,
a K=1 MDN, an ARIMAX density, a neighbour variant ...) with columns
Country, admin2_norm, Date, split, U_a, H_a, D_a, kappa_a and returns the
rCSI estimation panel used throughout the paper (out-of-sample window),
with Path A, FEWS NET IPC, Cadre Harmonise, exposures and market traits.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.data.load_hfid import load_hfid, _normalize_admin_name
from sahel_signals.household import outcomes as O
from sahel_signals.household.exposure import compute_admin2_ambiguity_exposure

SIG = ["U_a", "H_a", "D_a", "kappa_a"]
EPS = 1e-3


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def zs(s):
    s = pd.Series(s, dtype=float)
    return (s - s.mean()) / s.std(ddof=1)


def paper_signals(cfg):
    s = pd.read_csv(Path(cfg.root) / "outputs/tables/food_price_signals_admin2_by_month.csv")
    s["Date"] = pd.to_datetime(s["Date"])
    return s


def _pretest(cfg):
    p = pd.concat([pd.read_parquet(cfg.paths.processed.train),
                   pd.read_parquet(cfg.paths.processed.validation)], ignore_index=True)
    p["Date"] = pd.to_datetime(p["Date"])
    return p


def _market_admin(cfg):
    frames = []
    for k in ["train", "validation", "test"]:
        frames.append(pd.read_parquet(getattr(cfg.paths.processed, k)))
    ext = Path(cfg.root) / "data/processed/test_extended.parquet"
    if ext.exists():
        frames.append(pd.read_parquet(ext))
    d = pd.concat(frames, ignore_index=True)
    m = d[["Country", "market", "admin1", "admin2"]].drop_duplicates(["Country", "market"]).copy()
    m["admin2_norm"] = m["admin2"].apply(_normalize_admin_name)
    return m


def traits(cfg):
    """Admin2 means of static market traits (placebo interactions)."""
    gis = pd.read_parquet(Path(cfg.root) / "data/interim/market_gis_features.parquet")
    ma = _market_admin(cfg)
    gis = gis.rename(columns={"country_label": "Country"})
    g = gis.merge(ma, on=["Country", "market"], how="inner")
    cols = ["dist_to_capital_km", "dist_to_border_km", "pop_density_25km", "elevation_m"]
    t = g.groupby(["Country", "admin2_norm"])[cols].mean().reset_index()
    for c in cols:
        t[c + "_z"] = zs(t[c]).to_numpy()
    return t, cols


def build(cfg, sig: pd.DataFrame | None = None, lead_max: int = 5) -> pd.DataFrame:
    root = Path(cfg.root)
    if sig is None:
        sig = paper_signals(cfg)
    sig = sig.copy(); sig["Date"] = pd.to_datetime(sig["Date"])
    hf = O.load_hfid_outcomes(cfg)
    ch = O.load_ch_share35(cfg)
    m = O.join_outcomes(sig, hf, ch, lead_max=lead_max)
    m = m[m["split"].isin(["test", "extended"])].copy()
    h = load_hfid(root / "data/raw/hfid/HFID_hv1.csv")
    a1 = h[["Country", "admin2_norm", "admin1_norm"]].dropna().drop_duplicates(["Country", "admin2_norm"])
    m = m.merge(a1, on=["Country", "admin2_norm"], how="left").dropna(subset=["admin1_norm"])
    # Path A (paper's rolling-anchor exceedance), admin2
    pa = root / "outputs/tables/path_a_admin2_panel.parquet"
    if pa.exists():
        p = pd.read_parquet(pa)[["Country", "admin2_norm", "Date", "mean_p_exceed_roll"]]
        p["year_month"] = pd.to_datetime(p["Date"]).dt.to_period("M").astype(str)
        m = m.merge(p.drop(columns="Date"), on=["Country", "admin2_norm", "year_month"], how="left")
    # IPC (FEWS NET), operational ffill as in the paper
    m = m.sort_values(["Country", "admin2_norm", "Date"])
    m["ipc_fews_ffill"] = m.groupby(["Country", "admin2_norm"])["ipc_phase_fews"].ffill()
    # exposures (paper definitions)
    pre = _pretest(cfg)
    ma = _market_admin(cfg)
    ae = compute_admin2_ambiguity_exposure(pre, ma)
    ae["AE_vol_z"] = zs(ae["AE_cv"]).to_numpy()
    m = m.merge(ae[["Country", "admin2_norm", "AE_vol_z", "AE_cv"]], on=["Country", "admin2_norm"], how="left")
    t, _ = traits(cfg)
    m = m.merge(t, on=["Country", "admin2_norm"], how="left")
    m["ent_fe"] = m["Country"] + "::" + m["admin2_norm"]
    m["ent_cl"] = m["Country"] + "::" + m["admin1_norm"]
    m["ym"] = pd.to_datetime(m["Date"]).dt.to_period("M").astype(str)
    for stat in ["mean", "max", "min"]:
        for k in range(lead_max + 1):
            m[f"y_{stat}_{k}"] = logit(m[f"rcsi_{stat}_lead_{k}"])
    return m.reset_index(drop=True)


def to_admin1(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Unweighted mean of admin2 rows within admin1-month (paper's S11 rule).
    The outcome is admin1-invariant, so its mean is the admin1 value."""
    keep = ["Country", "admin1_norm", "ym", "Date"]
    g = df.groupby(keep)[cols].mean().reset_index()
    g["ent_fe"] = g["Country"] + "::" + g["admin1_norm"]
    g["ent_cl"] = g["ent_fe"]
    return g
