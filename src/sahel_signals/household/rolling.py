"""Helpers shared by the household-coping regressions.

Market price panel and trailing rolling moments of returns (mean, SD,
skewness, kurtosis, 95th percentile), used by the rolling-statistics
comparison (Table S12) and the regime analyses.
"""

from __future__ import annotations


from pathlib import Path


import pandas as pd


from sahel_signals.data.load_hfid import _normalize_admin_name


ROLLING_STATS = ["r_mean", "r_std", "r_skew", "r_kurt", "r_q95"]


def load_panel(cfg) -> pd.DataFrame:
    """Load train + val + test + extended with Country, market, admin2,
    Date, return_price, split."""
    root = Path(cfg.root)
    frames = []
    for name, path in [
        ("train",      cfg.paths.processed.train),
        ("validation", cfg.paths.processed.validation),
        ("test",       cfg.paths.processed.test),
        ("extended",   root / "data/processed/test_extended.parquet"),
    ]:
        if not Path(path).exists():
            continue
        df = pd.read_parquet(path)
        if "Date" not in df.columns:
            df["Date"] = pd.to_datetime(dict(year=df["Year"],
                                                month=df["Month"], day=1))
        df["split"] = name
        cols = ["Country", "market", "admin2", "Date", "Year", "Month",
                 "return_price", "split"]
        # admin2 may be missing on extended; we'll patch from test map
        have = [c for c in cols if c in df.columns]
        frames.append(df[have].copy())
    panel = pd.concat(frames, ignore_index=True)
    panel["Date"] = pd.to_datetime(panel["Date"])

    # Patch admin2 in extended rows from test mapping
    if "admin2" in panel.columns:
        amap = (panel[panel["admin2"].notna()]
                   [["Country", "market", "admin2"]]
                   .drop_duplicates())
        panel_no_admin2 = panel["admin2"].isna()
        if panel_no_admin2.any():
            panel = panel.merge(amap, on=["Country", "market"],
                                   how="left", suffixes=("_orig", ""))
            panel["admin2"] = panel["admin2"].fillna(
                panel.get("admin2_orig", pd.Series(index=panel.index)))
            panel = panel.drop(columns=[c for c in panel.columns
                                             if c.endswith("_orig")])
    panel = (panel
                .drop_duplicates(subset=["Country", "market", "Date"],
                                    keep="last")
                .sort_values(["Country", "market", "Date"])
                .reset_index(drop=True))
    panel = panel.dropna(subset=["admin2"])
    panel["admin2_norm"] = panel["admin2"].apply(_normalize_admin_name)
    return panel


def compute_rolling_stats(panel: pd.DataFrame,
                             window: int = 12) -> pd.DataFrame:
    """Per-market rolling-window statistics, shift-1 (strictly prior
    data).  Returns the panel with 5 new columns (ROLLING_STATS)."""
    panel = panel.sort_values(["Country", "market", "Date"]).reset_index(drop=True)

    def _roll(g, fn):
        r = g.shift(1).rolling(window, min_periods=window)
        if fn == "mean": return r.mean()
        if fn == "std":  return r.std(ddof=1)
        if fn == "skew": return r.skew()
        if fn == "kurt": return r.kurt()     # excess kurtosis (pandas)
        if fn == "q95":  return r.quantile(0.95)
        raise ValueError(fn)

    grp = panel.groupby(["Country", "market"], sort=False)["return_price"]
    panel["r_mean"] = grp.transform(lambda s: _roll(s, "mean"))
    panel["r_std"]  = grp.transform(lambda s: _roll(s, "std"))
    panel["r_skew"] = grp.transform(lambda s: _roll(s, "skew"))
    panel["r_kurt"] = grp.transform(lambda s: _roll(s, "kurt"))
    panel["r_q95"]  = grp.transform(lambda s: _roll(s, "q95"))
    return panel
