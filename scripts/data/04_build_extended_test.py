"""
Data step 4 -- extended test window (2023-01 to 2025-06)

Applies the same feature pipeline to the 2023-2025 price panel to build the
extended out-of-sample set.

Inputs (read):
    data/interim/conflict_features.parquet
    data/interim/gee_features.parquet
    data/interim/gee_features_extended.parquet
    data/interim/gee_static_buffer_features.parquet
    data/interim/macro_features.parquet
    data/interim/market_calendar_features.parquet
    data/interim/market_gis_features.parquet
    data/interim/price_panel_extended.parquet
    data/interim/price_panel_merged.parquet
    data/interim/substitute_prices.parquet
    data/interim/substitute_prices_admin1.parquet

Outputs (written):
    data/processed/test_extended.parquet

Run:
    uv run python scripts/data/04_build_extended_test.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
End-to-end build of the 2023-01 → 2025-06 extended test set.

Reads:
    data/interim/price_panel_extended.parquet
    data/interim/conflict_features.parquet
    data/interim/gee_features_extended.parquet        (if present)
    data/interim/gee_static_buffer_features.parquet
    data/interim/market_calendar_features.parquet
    data/interim/market_gis_features.parquet
    data/interim/macro_features.parquet
    data/interim/substitute_prices.parquet
    data/interim/substitute_prices_admin1.parquet

Writes:
    data/processed/test_extended.parquet

Pre-requisites (run in order):
    1.  uv run python -m sahel_signals.data.fetch_nasa_power_extended
    2.  uv run python -m sahel_signals.data.build_panel_extended
    3.  GEE_PANEL_END=2025-06-30 GEE_OUT_SUFFIX=_extended \\
            uv run python -m sahel_signals.data.build_gee_features
    4.  uv run python scripts/data/04_build_extended_test.py

Steps 1-3 can run in any order; step 4 assembles them.
"""

from __future__ import annotations

import logging


from pathlib import Path

import pandas as pd

from sahel_signals.config import load_config, setup_logging

from sahel_signals.data.engineer_features import (
    compute_real_prices, compute_log_returns, compute_cumulative_returns,
    compute_monthly_diffs, create_lags, create_conflict_lags,
    create_dummies, merge_external_features, compute_gee_zscore_diffs,
    lag_exogenous_features,
)

from sahel_signals.data.fetch_hapi_conflict import enrich_panel_with_hapi_conflict

logger = logging.getLogger(__name__)

def main() -> None:
    setup_logging()
    cfg = load_config()
    root = Path(cfg.root)

    panel_path = root / "data" / "interim" / "price_panel_extended.parquet"
    if not panel_path.exists():
        raise FileNotFoundError(
            f"{panel_path} not found. Run build_panel_extended first.")

    # Load both the frozen (2003-2022) and extended (2023-2025) panels.
    # We concatenate them for feature engineering so the lag chain has
    # the prior-months seed it needs (Jan 2023's lag1 comes from Dec
    # 2022, etc.); after engineering we filter to the 2023-01+ rows
    # and write those as the extended-test split.
    frozen = pd.read_parquet(
        root / "data" / "interim" / "price_panel_merged.parquet"
    )
    # frozen includes the pre-assembled ACLED event-type columns; drop them since the
    # HAPI merge below will add its own
    for col in ("event_type", "conflict_cat_fatalities"):
        if col in frozen.columns:
            frozen = frozen.drop(columns=[col])
    extended = pd.read_parquet(panel_path)
    logger.info("Frozen panel: %s; Extended panel: %s",
                 frozen.shape, extended.shape)

    # Align columns (extended may lack some that frozen has; keep
    # intersection + fill any frozen-only columns with NaN in extended)
    shared = [c for c in frozen.columns if c in extended.columns]
    panel  = pd.concat([frozen[shared], extended[shared]],
                        ignore_index=True)
    panel  = panel.drop_duplicates(subset=["Country", "market",
                                             "Year", "Month"],
                                     keep="last").reset_index(drop=True)
    panel  = panel.sort_values(["Country", "market", "Year", "Month"])\
                   .reset_index(drop=True)
    logger.info("Combined panel for engineering: %s (rows 2023+ only "
                 "will be emitted as extended test)", panel.shape)

    # Recompute neighbour prices for ROWS IN THE 2023+ EXTENSION
    # window only, leaving the frozen-panel 2003-2022 values intact.
    # We build a ffill lookup on a complete (market x year x month)
    # grid spanning 2003-04 -> 2025-06, so that even attrit markets
    # (their WFP series stopped at Dec 2022) have a valid lookup:
    # the grid expansion injects empty rows and ffill propagates
    # each market's last observed price forward through the window.
    # The assumption "a neighbour's stale last-observed price is a
    # better proxy than NaN" is the standard convention when WFP
    # monitoring ends at a market (Gilbert, Christiaensen & Kaminski
    # 2017 use the same device).
    import numpy as np
    from sahel_signals.data.build_panel_extended import _infer_nearest_neighbours

    neigh = _infer_nearest_neighbours(panel)

    # Complete grid across all markets and months
    all_markets = panel["market"].unique()
    all_months  = (panel[["Year", "Month"]].drop_duplicates()
                                             .sort_values(["Year", "Month"])
                                             .reset_index(drop=True))
    grid = (pd.MultiIndex.from_product(
                [all_markets, range(len(all_months))],
                names=["market", "_i"])
              .to_frame(index=False))
    grid = grid.merge(all_months.reset_index().rename(columns={"index": "_i"}),
                        on="_i").drop(columns=["_i"])
    # Attach observed price; ffill within each market
    prices_long = panel[["market", "Year", "Month", "price"]].copy()
    full = grid.merge(prices_long, on=["market", "Year", "Month"], how="left")
    full = full.sort_values(["market", "Year", "Month"]).reset_index(drop=True)
    full["price_ffill"] = full.groupby("market")["price"].ffill()
    lookup = full.set_index(["market", "Year", "Month"])["price_ffill"]

    # Only rewrite neighbour-price columns for extension rows (Year>=2023)
    ext_mask = panel["Year"] >= 2023
    for k in (1, 2, 3):
        col = f"price_nearest_market_{k}"
        new_vals = panel[ext_mask].apply(
            lambda r: lookup.get(
                (neigh.get(r["market"], [None, None, None])[k-1],
                 r["Year"], r["Month"]),
                np.nan),
            axis=1,
        )
        panel.loc[ext_mask, col] = new_vals
    n_missing_ext = {c: int(panel.loc[ext_mask, c].isna().sum())
                     for c in ("price_nearest_market_1",
                              "price_nearest_market_2",
                              "price_nearest_market_3")}
    logger.info("Neighbour-price missing (extension rows only): %s "
                 "(of %d extension rows)",
                 n_missing_ext, int(ext_mask.sum()))

    # Merge HAPI conflict features (same step as scripts/01_build_panel)
    conflict_path = root / "data" / "interim" / "conflict_features.parquet"
    panel = enrich_panel_with_hapi_conflict(panel, conflict_path)
    logger.info("After HAPI merge: %s", panel.shape)

    # The 2023-2025 rows need the extended GEE file: concatenate it with the
    # main GEE file in memory and pass it to merge_external_features.
    ext_gee = root / "data" / "interim" / "gee_features_extended.parquet"
    main_gee = root / "data" / "interim" / "gee_features.parquet"
    gee = pd.read_parquet(main_gee)
    if ext_gee.exists():
        gee = pd.concat([gee, pd.read_parquet(ext_gee)], ignore_index=True)
        gee = (gee.drop_duplicates(subset=["market", "Year", "Month"], keep="last")
                  .reset_index(drop=True))
        logger.info("Merged GEE main + extended: %d rows", len(gee))
    else:
        logger.warning("gee_features_extended.parquet not found; the extended rows "
                       "will have NaN GEE features.")

    # Re-use the same feature-engineering pipeline used for the
    # frozen panel, so schema is guaranteed identical.
    df = compute_real_prices(panel)
    df = compute_log_returns(df)
    df = compute_cumulative_returns(df, horizons=[3, 6])
    df = compute_monthly_diffs(df)
    df = create_lags(df)
    df = create_conflict_lags(df, n_lags=2)
    df = create_dummies(df, reference_country="Mali")
    df = merge_external_features(df, cfg, target_cereal="millet", gee=gee)
    # GEE z-score first differences (ndvi_anomaly_z_diff, fldas_*_z_diff,
    # previous_season_ndvi_anomaly_z_diff) -- the orchestrator
    # `engineer_features` normally does this after merging external
    # features; reproduce it here because data step 04 drives the
    # pipeline manually.
    df = compute_gee_zscore_diffs(df)
    # One-step-ahead forecast design: create lag1_* copies of the
    # 8 exogenous contemporaneous-month features so the extended
    # test panel matches the main engineer_features() output.
    df = lag_exogenous_features(df)

    # Filter to the 2023-01 → 2025-06 extension window BEFORE
    # dropping NaN, so frozen-panel edge rows (early 2003 pre-lag,
    # late 2022 post-horizon) don't inflate the drop count.
    df = df[(df["Year"] >= 2023) &
             ~((df["Year"] == 2025) & (df["Month"] > 6))].copy()
    logger.info("After filtering to 2023-01 -> 2025-06: %d rows",
                 len(df))

    # Keep only model features + target + metadata; drop rows with
    # NaN in any feature or target.
    features = [c for c in cfg.all_features if c in df.columns]
    target   = cfg.horizon_targets[1]
    # Also keep raw HAPI fatality channels (not features, but used
    # by the descriptive-statistics generator to report the
    # cross-split intensity shift).
    extras = [c for c in ("political_violence_fatalities",
                            "civilian_targeting_fatalities",
                            "demonstration_events")
              if c in df.columns]
    keep_cols = (["Country", "market", "Year", "Month", "Date",
                   "price", "usdprice"]
                  + features
                  + extras
                  + [t for t in cfg.horizon_targets.values()
                     if t in df.columns])
    df = df[keep_cols].copy()
    before = len(df)
    df = df.dropna(subset=features + [target])
    logger.info("Dropped %d rows with NaN in features/target; %d left",
                before - len(df), len(df))

    out = root / "data" / "processed" / "test_extended.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"\nExtended test set -> {out}")
    print(f"  shape: {df.shape}")
    print(f"  markets: {df['market'].nunique()}")
    if "Year" in df.columns:
        print(f"  period: {df['Year'].min()}-{df['Month'].min():02d} "
              f"-> {df['Year'].max()}-{df['Month'].max():02d}")

if __name__ == "__main__":
    main()
