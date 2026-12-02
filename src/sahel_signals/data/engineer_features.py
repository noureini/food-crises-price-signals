"""
Feature engineering for the MDN price volatility model.

Transforms the merged panel dataset into ML-ready features:
    - CPI deflation → real prices
    - Log returns for own and nearest-market prices
    - Monthly differences for temperature, precipitation, fatalities
    - Lag creation (1 and 2 periods)
    - Dummy encoding for country and event type
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_real_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Deflate nominal prices by CPI to obtain real prices."""
    df = df.copy()
    df["real_price"] = df["price"] / df["CPI"]
    for i in range(1, 4):
        df[f"real_price_nearest_market_{i}"] = df[f"price_nearest_market_{i}"] / df["CPI"]
    return df


def compute_log_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute log returns for own price and nearest-market prices."""
    df = df.copy()
    group_cols = ["Country", "market"]

    df["return_price"] = df.groupby(group_cols)["real_price"].transform(
        lambda x: np.log(x / x.shift(1))
    )
    for i in range(1, 4):
        col = f"real_price_nearest_market_{i}"
        df[f"return_price_nearest_market_{i}"] = df.groupby(group_cols)[col].transform(
            lambda x: np.log(x / x.shift(1))
        )
    return df


def compute_monthly_diffs(df: pd.DataFrame) -> pd.DataFrame:
    """Compute month-over-month difference of monthly precipitation.

    Temperature is not differenced (its change signal is redundant with
    the NDVI anomaly of the GEE block).  Conflict first-differencing is
    handled by ``create_conflict_lags`` using log1p-transformed HAPI
    channels; see that function's docstring for the economic rationale.
    """
    df = df.copy()
    group_cols = ["Country", "market"]
    df["Precipitation_diff"] = df.groupby(group_cols)["Precipitation"].diff()
    return df


def create_conflict_lags(df: pd.DataFrame, n_lags: int = 2) -> pd.DataFrame:
    """Create 1- and 2-month lags of the **first-differenced** HAPI
    conflict channels.

    Rationale — stationarity.  The raw (and log1p-transformed) fatality
    series in Burkina/Mali/Niger have a strong upward trend between
    2003 and 2022 driven by the jihadist insurgency; KPSS rejects
    stationarity on the lagged log1p levels.  First-differencing
    (Δ log1p(fatalities)) removes the trend while preserving the
    month-over-month change signal, which is what the conflict–food-
    price literature actually identifies as the price-relevant forcing
    (Brück et al. 2019 *JPR*; Koren et al. 2020 *PNAS*).

    Rationale — endogeneity.  Demonstrations are never used
    contemporaneously (Bellemare 2015 *AJAE*: protests are often
    caused by high prices, not the reverse).  Here we use lags of
    the first-difference, so the most recent information the model
    sees is the change from t-2 to t-1 — two-period buffer from the
    observation we are predicting.

    Implementation note.  log1p() handles zero-fatality months
    naturally; a transition from "no violence" (log1p=0) to a positive
    value produces a positive Δ, and vice versa — economically
    interpretable.
    """
    df = df.copy()
    group_cols = ["Country", "market"]
    base_cols = [
        "log1p_political_violence_fatalities",
        "log1p_civilian_targeting_fatalities",
        "log1p_demonstration_events",
    ]
    for col in base_cols:
        if col not in df.columns:
            continue
        dcol = f"d{col}"  # Δ log1p(·)_t = log1p(·)_t − log1p(·)_{t-1}
        df[dcol] = df.groupby(group_cols)[col].diff()
        for lag in range(1, n_lags + 1):
            df[f"lag{lag}_{dcol}"] = df.groupby(group_cols)[dcol].shift(lag)
    return df


def create_lags(df: pd.DataFrame, n_lags: int = 2) -> pd.DataFrame:
    """Create lagged values of return columns."""
    df = df.copy()
    group_cols = ["Country", "market"]
    return_columns = [
        "return_price",
        "return_price_nearest_market_1",
        "return_price_nearest_market_2",
        "return_price_nearest_market_3",
    ]
    for col in return_columns:
        for lag in range(1, n_lags + 1):
            df[f"lag{lag}_{col}"] = df.groupby(group_cols)[col].shift(lag)
    return df


def create_dummies(
    df: pd.DataFrame,
    reference_country: str = "Mali",
    **_kwargs,
) -> pd.DataFrame:
    """Create country dummies.

    Conflict enters through HAPI's three-channel split (political_violence,
    civilian_targeting, demonstration), represented as continuous log1p
    fatality / event features, so no event-type dummies are generated.
    """
    df = df.copy()
    country_dummies = pd.get_dummies(df["Country"], prefix="Country", dtype=float)
    ref_col = f"Country_{reference_country}"
    if ref_col in country_dummies.columns:
        country_dummies = country_dummies.drop(columns=[ref_col])
    df = pd.concat([df, country_dummies], axis=1)
    return df


def compute_cumulative_returns(
    df: pd.DataFrame, horizons: list[int] = (3, 6)
) -> pd.DataFrame:
    """
    Compute cumulative log returns over h-month horizons.

    For horizon h, the target is:
        return_price_{h}m = ln(real_price_{t+h} / real_price_t)

    This uses a NEGATIVE shift (looking forward) since we want to predict
    future cumulative returns from current features.
    """
    df = df.copy()
    group_cols = ["Country", "market"]

    for h in horizons:
        if h == 1:
            continue  # h=1 is the standard return_price (already computed)
        col_name = f"return_price_{h}m"
        df[col_name] = df.groupby(group_cols)["real_price"].transform(
            lambda x: np.log(x.shift(-h) / x)
        )
        logger.info("Created %s (horizon=%d months)", col_name, h)

    return df


def _norm_admin1(s):
    """Uppercase-ASCII admin1 name for cross-source joining (matches
    the same normalisation used by fetch_hapi_conflict)."""
    if not isinstance(s, str):
        return ""
    import unicodedata
    return (unicodedata.normalize("NFKD", s.strip().upper())
                         .encode("ASCII", "ignore").decode("ASCII"))


def compute_gee_zscore_diffs(df: pd.DataFrame) -> pd.DataFrame:
    """First-difference GEE z-score level features (within each market)
    and add them as ``<col>_diff`` columns.

    Levels of soil moisture / NDVI z-scores are non-stationary across
    the train/test boundary (2020-22 was wetter than the 2003-19
    baseline -> +0.5 to +1.2 SD shifts).  First differences are
    regime-shift-robust by construction (Box-Jenkins; Hamilton 1994),
    preserve the change signal that's relevant for monthly forecasting,
    and match the treatment we already apply to prices (returns) and
    conflict (dlog1p first differences).

    Idempotent: columns already present are overwritten with the
    freshly-computed diff; base columns absent from ``df`` are skipped.
    Called both by ``engineer_features`` (full pipeline) and by scripts
    that drive the pipeline step-by-step, e.g.
    ``scripts/data/04_build_extended_test.py``.
    """
    GEE_LEVEL_FEATURES = [
        "fldas_soil_moisture_rootzone_z",
        "fldas_soil_moisture_surface_z",
        "ndvi_anomaly_z",
        "previous_season_ndvi_anomaly_z",
    ]
    df = df.sort_values(["Country", "market", "Year", "Month"])
    n_done = 0
    for col in GEE_LEVEL_FEATURES:
        if col not in df.columns:
            continue
        diff_col = f"{col}_diff"
        df[diff_col] = (
            df.groupby(["Country", "market"])[col]
              .transform(lambda s: s - s.shift(1))
        )
        # First observation per market -> NaN; fill with 0 (no change).
        df[diff_col] = df[diff_col].fillna(0.0)
        n_done += 1
    logger.info(
        "First-differenced %d GEE level features (suffix _diff). "
        "Levels remain available; config decides which to feed the model.",
        n_done,
    )
    return df


def merge_external_features(
    df: pd.DataFrame,
    cfg,
    target_cereal: str = "millet",
    gee: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Merge all externally-built feature parquets onto the engineered panel.

    ``gee`` optionally supplies the remote-sensing table directly (used for the
    2023-2025 extension, which concatenates the main and extended GEE files);
    by default it is read from data/interim/gee_features.parquet.

    Sources merged (all optional — missing files are skipped with a warning):
      * data/interim/market_gis_features.parquet      — per-market static
      * data/interim/market_calendar_features.parquet — per-(Year,Month)
      * data/interim/macro_features.parquet           — per-(Country,Year,Month)
      * data/interim/substitute_prices.parquet        — per-(Country,Y,M)  national cereal returns
      * data/interim/substitute_prices_admin1.parquet — per-(Country,admin1,Y,M) admin1 cereal returns
      * data/interim/gee_features.parquet             — per-(market,Year,Month)

    Target-cereal handling
    ----------------------
    The substitute-price parquets contain lagged returns for millet and
    sorghum.  When training with target = ``millet``, the millet-own
    returns are redundant with the own-market lag features; we DROP the
    target's own cereal-return columns from the enriched panel and keep
    the other cereal as the substitute feature.  Setting
    target_cereal="sorghum" swaps the roles for a cross-cereal run.
    """
    from pathlib import Path

    logger.info("Merging external features onto panel (%d rows); target=%s",
                len(df), target_cereal)

    # Keys that must exist on df for the joins below
    if "Year" not in df.columns or "Month" not in df.columns:
        df["period"] = pd.to_datetime(df["period"], errors="coerce")
        df["Year"] = df["period"].dt.year
        df["Month"] = df["period"].dt.month

    # Normalised admin1 for IDP joins (idempotent if column absent)
    if "admin1" in df.columns:
        df["admin1_norm"] = df["admin1"].apply(_norm_admin1)

    paths = cfg.paths.interim
    root = cfg.root

    def _try_read(path_like) -> pd.DataFrame | None:
        p = Path(str(path_like))
        if not p.exists():
            logger.warning("Skipping missing feature file: %s", p)
            return None
        return pd.read_parquet(p)

    # 1. Static GIS  (per-market)
    gis = _try_read(paths.market_gis)
    if gis is not None:
        gis_cols = [c for c in gis.columns
                    if c not in {"country_label", "latitude", "longitude"}]
        df = df.merge(gis[gis_cols], on="market", how="left")

    # 2. Calendar  (per-(Year, Month))
    cal = _try_read(paths.market_calendar)
    if cal is not None:
        df = df.merge(cal, on=["Year", "Month"], how="left")

    # 3. Macro  (per-(Country, Year, Month)) — keep RETURN columns, drop levels
    macro = _try_read(root / "data" / "interim" / "macro_features.parquet")
    if macro is not None:
        # Prefer log-return transforms for the level series (stationarity)
        drop_levels = ["fao_cereal_index", "oil_brent_usd"]
        macro = macro.drop(columns=[c for c in drop_levels if c in macro.columns])
        df = df.merge(macro, on=["Country", "Year", "Month"], how="left")

    # 4. Substitute prices  (national — per-(Country, Year, Month))
    subs = _try_read(root / "data" / "interim" / "substitute_prices.parquet")
    if subs is not None:
        # Drop the TARGET cereal's own return columns (redundant with
        # own-market lag features) and keep the OTHER two.
        own_cols = [c for c in subs.columns
                    if c.startswith(f"national_{target_cereal}_return_")]
        if own_cols:
            logger.info("  substitutes: dropping own-cereal columns %s "
                        "(target=%s)", own_cols, target_cereal)
            subs = subs.drop(columns=own_cols)
        df = df.merge(subs, on=["Country", "Year", "Month"], how="left")

    # 5. Substitute prices  (admin1 — per-(Country, admin1, Year, Month))
    subs_a1 = _try_read(root / "data" / "interim" / "substitute_prices_admin1.parquet")
    if subs_a1 is not None and "admin1" in df.columns:
        own_cols = [c for c in subs_a1.columns
                    if c.startswith(f"admin1_{target_cereal}_return_")]
        if own_cols:
            subs_a1 = subs_a1.drop(columns=own_cols)
        # Join on raw admin1 (not normalised), since WFP files use the
        # same spellings on both sides
        df = df.merge(subs_a1, on=["Country", "admin1", "Year", "Month"], how="left")

    # 6. GEE remote-sensing  (per-(market, Year, Month))
    if gee is None:
        gee = _try_read(root / "data" / "interim" / "gee_features.parquet")
    if gee is not None:
        df = df.merge(gee, on=["market", "Year", "Month"], how="left")

    # 7b. GEE static buffer-averaged (per-market) — replaces point-based
    #     rainfall climatology and elevation from build_market_gis.py.
    #     The GEE buffer values are cropland-weighted over a 50 km radius
    #     (production catchment), matching the market-as-exchange logic.
    gee_static = _try_read(
        root / "data" / "interim" / "gee_static_buffer_features.parquet"
    )
    if gee_static is not None:
        # If both point- and buffer-based rainfall are present, prefer
        # the buffer (drop the point-based columns so the buffer ones
        # win in cfg.all_features resolution).  Log the swap so it's
        # visible in the pipeline run.
        if "chirps_rain_climatology_mean_50km" in gee_static.columns:
            if "rainfall_annual_mean" in df.columns:
                logger.info("  replacing point-based rainfall climatology "
                            "with 50 km cropland-weighted CHIRPS version")
                df = df.drop(columns=["rainfall_annual_mean",
                                       "rainfall_cv"],
                              errors="ignore")
        if "elevation_buffer_mean_m" in gee_static.columns:
            if "elevation_m" in df.columns:
                logger.info("  replacing point-based elevation with "
                            "50 km buffer mean")
                df = df.drop(columns=["elevation_m"], errors="ignore")
        df = df.merge(gee_static, on="market", how="left")

    # ── Static-feature imputation (per-market gaps) ──────────────────
    # Six of 57 markets have their 50-km cropland buffer extending into
    # CHIRPS-missing regions, so ``chirps_rain_climatology_mean_50km``
    # and ``..._cv_50km`` come back NaN for those markets across every
    # month.  Dropping them would remove ~10% of the panel.  We impute
    # with the country-level median across markets that do have data
    # — a defensible prior ("use the country's typical climatology for
    # markets in similar climate zones") that preserves homogeneity
    # across markets.
    #
    # No missingness flag is added, deliberately.  A flag here would be
    # perfectly correlated with a specific 6-market subset and act as a
    # market-identity indicator, which undermines the panel-
    # generalisation claim of the model (which markets happened to
    # have CHIRPS coverage should not influence predictions on a new
    # market at test time).
    STATIC_IMPUTE_COLS = [
        "chirps_rain_climatology_mean_50km",
        "chirps_rain_climatology_cv_50km",
    ]
    for col in STATIC_IMPUTE_COLS:
        if col not in df.columns:
            continue
        missing_mask = df[col].isna()
        if missing_mask.any():
            country_med = df.groupby("Country")[col].transform("median")
            df[col] = df[col].fillna(country_med)
            n_markets = df.loc[missing_mask, "market"].nunique()
            logger.info("  imputed %s with country-median for %d markets "
                        "(%d rows)", col, n_markets, int(missing_mask.sum()))

    # ── Time-series / external-feature zero-fill policy ─────────────
    # For log-return / growth features, NaN = "no observation this
    # month" — zero-fill (interpreted as "no change") is the standard
    # semantic default and preserves ~15-20% of rows that would
    # otherwise drop.  For GEE anomaly z-scores, NaN at panel edges
    # (pre-climatology baseline) is zero-filled as "baseline / no
    # anomaly" — the same interpretation the z-score already encodes.
    ZERO_FILL_PREFIXES = (
        "national_millet_return", "national_sorghum_return",
        "admin1_millet_return", "admin1_sorghum_return",
    )
    # Missingness indicators: none currently needed.  FLDAS replaces
    # SMAP precisely to avoid a structural-break / missingness flag.

    ZERO_FILL_EXACT = {
        "cpi_mom_inflation",         # missing CPI month → treat as no drift
        "fao_cereal_index_return",   # same
        "oil_brent_return",          # same
        # GEE anomaly z-scores — NaN at panel edges (before climatology
        # baseline available) → treat as "baseline / no anomaly"
        "chirps_rainfall_z", "ndvi_anomaly_z",
        "fldas_soil_moisture_surface_z",
        "fldas_soil_moisture_rootzone_z",
        "previous_season_ndvi_anomaly_z",
    }
    for col in df.columns:
        if col in ZERO_FILL_EXACT or col.startswith(ZERO_FILL_PREFIXES):
            n_filled = df[col].isna().sum()
            if n_filled:
                df[col] = df[col].fillna(0.0)
                logger.info("  zero-filled %d NaN in %s", n_filled, col)

    logger.info("After external merges + fill: %d rows × %d cols", *df.shape)
    return df


def lag_exogenous_features(df: pd.DataFrame) -> pd.DataFrame:
    """Produce one-month-lagged copies of every exogenous feature
    that would otherwise use month-t information, so the h=1 MDN is a
    genuine one-step-ahead forecaster (all features
    F_{t-1}-measurable).

    Feature audit underlying this shift
    -----------------------------------
    The price-lag block (lag1/2_return_price, lag1/2_sorghum_return,
    lag1/2 conflict) is already F_{t-1}-measurable by construction.
    The 8 exogenous features below, however, are computed at their
    contemporaneous month-t value:

        - Precipitation_diff                         (month-t diff)
        - fao_cereal_index_return                    (month-t return)
        - oil_brent_return                           (month-t return)
        - cpi_mom_inflation                          (month-t inflation)
        - chirps_rainfall_z                          (month-t z-score)
        - ndvi_anomaly_z_diff                        (month-t diff)
        - fldas_soil_moisture_surface_z_diff         (month-t diff)
        - fldas_soil_moisture_rootzone_z_diff        (month-t diff)

    Using month-t exogenous information to predict r_t is look-ahead
    from the perspective of a forecast issued at end of t-1.  This
    helper writes lag1_* copies (shifted within each (Country, market)
    by 1 month) so the MDN can be trained on a strictly
    F_{t-1}-measurable feature set.  The contemporaneous columns are
    kept alongside for diagnostic / SI use.

    NaN handling
    ------------
    The first observation per (Country, market) has NaN in every
    lag1 column (no prior month).  Zero-fill matches the semantics
    used for the contemporaneous columns in merge_external_features:
    "no observation" -> "no anomaly / no change".  Rows still fail
    the downstream dropna check only if the underlying contemporaneous
    column is all-NaN on this panel (builder not yet run).
    """
    df = df.copy()
    group_cols = ["Country", "market"]

    LAG_THESE = [
        "Precipitation_diff",
        "fao_cereal_index_return",
        "oil_brent_return",
        "cpi_mom_inflation",
        "chirps_rainfall_z",
        "ndvi_anomaly_z_diff",
        "fldas_soil_moisture_surface_z_diff",
        "fldas_soil_moisture_rootzone_z_diff",
    ]
    n_created = 0
    for col in LAG_THESE:
        if col not in df.columns:
            logger.info("  lag1 skip (column absent): %s", col)
            continue
        lag_col = f"lag1_{col}"
        # Chronological ordering inside each market group before shift
        df = df.sort_values(group_cols + ["Year", "Month"])
        df[lag_col] = df.groupby(group_cols)[col].shift(1)
        # Zero-fill the first-observation-per-market NaN, consistent
        # with the zero-fill semantics applied to the contemporaneous
        # columns in merge_external_features().
        df[lag_col] = df[lag_col].fillna(0.0)
        n_created += 1
    logger.info(
        "Created %d lag1_<exogenous> feature columns "
        "(F_{t-1}-measurable one-step-ahead forecast design).", n_created,
    )
    return df


def engineer_features(
    df: pd.DataFrame,
    reference_country: str = "Mali",
    target_cereal: str = "millet",
    merge_external: bool = True,
) -> pd.DataFrame:
    """
    Full feature engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Merged panel from ``load_prepared_dataset`` followed by
        ``enrich_panel_with_hapi_conflict``.  Must contain the base
        price / climate / CPI / HAPI-conflict columns.
    reference_country : str
        Country to omit from the country dummies (kept as reference).
    target_cereal : {"millet", "sorghum"}
        Own-cereal substitute-price columns are dropped to avoid
        target leakage when running a cross-cereal experiment.
    merge_external : bool
        If True (default), left-joins all externally-built feature
        parquets (GIS, calendar, macro, substitutes, GEE remote
        sensing, GEE static buffers).

    Returns
    -------
    pd.DataFrame
        DataFrame with all engineered features; rows missing any
        feature or target are dropped.
    """
    logger.info("Starting feature engineering on %d rows", len(df))

    df = compute_real_prices(df)
    df = compute_log_returns(df)
    df = compute_cumulative_returns(df, horizons=[3, 6])
    df = compute_monthly_diffs(df)
    df = create_lags(df)
    df = create_conflict_lags(df, n_lags=2)
    df = create_dummies(df, reference_country)

    # Merge externally-built feature parquets if they exist.  All
    # merges are left-joins; missing sources leave NaN columns, which
    # the downstream dropna step will remove along with the existing
    # lag-based NaN rows.
    from sahel_signals.config import load_config
    cfg = load_config()

    if merge_external:
        df = merge_external_features(df, cfg, target_cereal=target_cereal)

    # First-difference the GEE z-score level features.  Extracted into
    # a reusable helper below so scripts that call the individual
    # pipeline steps manually (e.g. scripts/data/04_build_extended_test.py)
    # can apply the same transformation.
    df = compute_gee_zscore_diffs(df)

    # One-step-ahead forecast design: shift the 8 exogenous features
    # (precipitation, macro, CHIRPS/NDVI/FLDAS z-scores + diffs) back
    # by one month so every feature on row t is F_{t-1}-measurable.
    # The contemporaneous columns remain in df for SI and
    # diagnostics; features.yaml selects the lag1_* versions.
    df = lag_exogenous_features(df)

    # Drop rows with NaN in target or in required features.  Two
    # guards to avoid zeroing-out the panel:
    #   1. features not yet materialised on df are skipped
    #   2. features that are ENTIRELY NaN on this panel (= builder not
    #      yet run) are skipped, so they don't poison the dropna check
    #      while the builder is pending.
    drop_cols = [cfg.target] + cfg.all_features
    drop_cols = [c for c in drop_cols if c in df.columns]
    still_keep = []
    skipped_empty = []
    for c in drop_cols:
        if df[c].notna().any():
            still_keep.append(c)
        else:
            skipped_empty.append(c)
    if skipped_empty:
        logger.warning(
            "Features all-NaN on panel (likely builders not yet run) — "
            "skipped from NaN check: %s", skipped_empty,
        )

    n_before = len(df)
    df = df.dropna(subset=still_keep).copy()
    logger.info("Dropped %d rows with NaN in target/features, %d remaining",
                n_before - len(df), len(df))

    return df
