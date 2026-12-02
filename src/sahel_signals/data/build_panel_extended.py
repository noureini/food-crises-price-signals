"""
Build the extended panel 2023-01 through 2025-06, mirroring the schema
of data/interim/price_panel_merged.parquet so the existing feature-
engineering pipeline works unchanged.

Inputs
------
* data/raw/wfp_updated/wfp_food_prices_{bfa,mli,ner}.csv  — fresh WFP
  pulls covering 2023-01 onwards.
* data/raw/climate/nasa_power_monthly_extended.csv        — T2M +
  PRECTOTCORR_SUM for the 57 panel markets (from
  fetch_nasa_power_extended).
* data/interim/price_panel_merged.parquet                 — the
  2003-2022 panel, used ONLY to carry market metadata
  (Country, admin1, admin2, latitude, longitude) and the three nearest-
  neighbour identities, so the extended rows are consistent with the
  training pipeline.
* data/interim/macro_features.parquet                     — includes
  country-monthly CPI (the ``cpi_level_<country>`` columns) through
  mid-2025.

Output
------
* data/interim/price_panel_extended.parquet — same schema as
  price_panel_merged.parquet:
  Country, market, admin1, admin2, latitude, longitude, Year, Month,
  price, usdprice, price_nearest_market_{1,2,3}, YearMonth, Date,
  Temperature, Precipitation, CPI
  (The ACLED columns ``event_type``/``conflict_cat_fatalities``
  are not included; enrich_panel_with_hapi_conflict merges in the HAPI
  features downstream, matching scripts/data/01_build_panel.py.)

Attrition is reported but not handled here: markets with zero WFP
observations in the 2023-01 → 2025-06 window simply do not appear in
the extended panel.  The attrition table is written to
data/interim/market_attrition_extended.csv.

Usage
-----
uv run python -m sahel_signals.data.build_panel_extended
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.config import load_config, setup_logging
from sahel_signals.data.load_raw import MARKET_NAME_CORRECTIONS, EXCLUDED_MARKETS

logger = logging.getLogger(__name__)

EXT_START = "2023-01-01"
EXT_END   = "2025-06-30"

_COUNTRY_CODES = {"Burkina": "bfa", "Mali": "mli", "Niger": "ner"}


# ─────────────────────────────────────────────────────────────────────
# Price loading
# ─────────────────────────────────────────────────────────────────────

def _load_wfp_millet(cc_code: str, country: str, raw_dir: Path) -> pd.DataFrame:
    """Load one country's fresh WFP CSV; filter to retail millet."""
    path = raw_dir / f"wfp_food_prices_{cc_code}.csv"
    df = pd.read_csv(path, low_memory=False)
    # Drop the HXL tag row (second row in HDX CSV exports)
    if df.iloc[0].astype(str).str.contains("#", na=False).any():
        df = df.iloc[1:].reset_index(drop=True)
    df["date"]  = pd.to_datetime(df["date"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    if "usdprice" in df.columns:
        df["usdprice"] = pd.to_numeric(df["usdprice"], errors="coerce")
    if "latitude" in df.columns:
        df["latitude"]  = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["date", "market", "commodity", "price"])
    # Apply the same market-name corrections as the 2003-2022 panel loader
    # (e.g. HDX spells "Ouagadougo (Sankaryare)" missing the final 'u',
    # whereas the 2003-2022 panel uses "Ouagadougou (Sankaryare)").
    df["market"] = df["market"].replace(MARKET_NAME_CORRECTIONS).str.strip()
    df = df[~df["market"].isin(EXCLUDED_MARKETS)]
    df = df[df["commodity"].str.lower().str.contains("millet", na=False)]
    if "pricetype" in df.columns:
        pref = df[df["pricetype"].str.lower() == "retail"]
        df = pref if not pref.empty else df
    df["Country"] = country
    return df


def _aggregate_monthly_prices(
    raw: pd.DataFrame, market_meta: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate daily/weekly WFP observations to a month-market grid.

    Uses the median within a month if several observations exist,
    matching the behaviour that the 2003-2022 panel implicitly
    used (the panel Excel has one row per market-month).  Keeps only
    markets that appear in ``market_meta``; others are ignored.
    """
    raw = raw.copy()
    raw["Year"]  = raw["date"].dt.year
    raw["Month"] = raw["date"].dt.month
    # Trim to the extended window
    mask = (raw["date"] >= EXT_START) & (raw["date"] <= EXT_END)
    raw = raw.loc[mask]
    agg = (raw.groupby(["Country", "market", "Year", "Month"])
              .agg(price=("price", "median"),
                   usdprice=("usdprice", "median"))
              .reset_index())
    # Left-join market metadata (admin1, admin2, lat, lon)
    meta_cols = ["Country", "market", "admin1", "admin2",
                  "latitude", "longitude"]
    meta = market_meta[meta_cols].drop_duplicates()
    agg = agg.merge(meta, on=["Country", "market"], how="inner")
    return agg


# ─────────────────────────────────────────────────────────────────────
# Nearest-neighbour market prices
# ─────────────────────────────────────────────────────────────────────

def _build_neighbour_prices(
    monthly: pd.DataFrame, neighbour_ids: dict[str, list[str]],
) -> pd.DataFrame:
    """For each market, attach the 3 nearest-neighbour prices (same
    month) as ``price_nearest_market_{1,2,3}``.

    Neighbour prices are **forward-filled within each neighbour's own
    time series** before the lookup.  This matches the 2003-2022 panel's
    convention (where ``price_nearest_market_{1,2,3}`` is 100 %
    populated) and reflects the standard WFP-data assumption that a
    missing monthly survey implies "no fresh data" rather than "price
    changed" — the neighbour's most recent observed price is the
    informationally honest proxy.
    """
    out = monthly.copy()

    # Forward-fill each market's own price series so neighbour lookups
    # have a valid value for every month the neighbour is tracked.
    ffilled = (monthly.sort_values(["market", "Year", "Month"])
                       .groupby("market", group_keys=False)
                       .apply(lambda g: g.assign(
                           price_ffill=g["price"].ffill())))
    ffill_lookup = ffilled.set_index(
        ["market", "Year", "Month"])["price_ffill"]

    for k in (1, 2, 3):
        col = f"price_nearest_market_{k}"
        out[col] = out.apply(
            lambda r: ffill_lookup.get(
                (neighbour_ids.get(r["market"], [None, None, None])[k-1],
                 r["Year"], r["Month"]),
                np.nan),
            axis=1,
        )
    return out


def _infer_nearest_neighbours(
    panel_merged: pd.DataFrame, root: Path | None = None,
) -> dict[str, list[str]]:
    """Neighbour identities for the 2023-2025 extension: the neighbours the
    2003-2022 panel actually used.

    The 2003-2022 panel stores neighbour prices, not identities.  The identities
    are recovered by matching each stored ``price_nearest_market_k`` series to
    the markets' price series (``sahel_signals.data.neighbours_used``; ties
    between markets with identical prices broken by the order of the Fig. S1
    table) and read from ``data/reference/market_neighbours_used.csv``, so the
    2023-2025 inputs are built from the same markets as the inputs the model
    was trained on.
    """
    from sahel_signals.data.neighbours_used import load_neighbours_used
    root = Path(root) if root is not None else Path(load_config().root)
    neigh = load_neighbours_used(root)
    missing = sorted(set(panel_merged["market"].unique()) - set(neigh))
    if missing:
        raise ValueError(f"markets without recovered neighbours: {missing}")
    bad = {m: v for m, v in neigh.items() if len(v) != 3}
    if bad:
        raise ValueError(f"neighbour table does not give 3 neighbours for: {bad}")
    return neigh


# ─────────────────────────────────────────────────────────────────────
# Climate and CPI merges
# ─────────────────────────────────────────────────────────────────────

def _attach_climate(
    panel: pd.DataFrame, climate_csv: Path,
) -> pd.DataFrame:
    clim = pd.read_csv(climate_csv)
    clim = clim.rename(columns={"year": "Year", "month": "Month"})
    # NASA POWER column names as used in the existing pipeline
    rename = {}
    if "T2M" in clim.columns:
        rename["T2M"] = "Temperature"
    if "PRECTOTCORR_SUM" in clim.columns:
        rename["PRECTOTCORR_SUM"] = "Precipitation"
    clim = clim.rename(columns=rename)
    keep = ["market", "Year", "Month", "Temperature", "Precipitation"]
    clim = clim[[c for c in keep if c in clim.columns]]
    return panel.merge(clim, on=["market", "Year", "Month"], how="left")


_MONTH_NAMES = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}


def _attach_cpi(panel: pd.DataFrame, fao_csv: Path) -> pd.DataFrame:
    """Attach the country-level monthly CPI level (2015=100, FAOSTAT
    General Indices) to the extended panel, matching the schema of the
    2003-2022 panel's ``CPI`` column.

    Parameters
    ----------
    fao_csv : Path
        Path to ``ConsumerPriceIndices_E_All_Data_NOFLAG.csv`` (bulk
        FAOSTAT CPI download).
    """
    raw = pd.read_csv(fao_csv, encoding="latin-1", low_memory=False)
    country_names = {"Burkina": "Burkina Faso", "Mali": "Mali", "Niger": "Niger"}
    sub = raw[(raw["Area"].isin(country_names.values())) &
              (raw["Item"].str.contains("General Indices", na=False)) &
              (raw["Months"].isin(_MONTH_NAMES))].copy()
    if sub.empty:
        raise RuntimeError(
            f"Could not locate monthly General-Index rows in {fao_csv}")

    year_cols = [c for c in sub.columns
                  if c.startswith("Y") and c[1:].isdigit()]
    long = sub.melt(id_vars=["Area", "Months"], value_vars=year_cols,
                     var_name="Year", value_name="CPI")
    long = long.dropna(subset=["CPI"])
    long["Year"]    = long["Year"].str.lstrip("Y").astype(int)
    long["Month"]   = long["Months"].map(_MONTH_NAMES)
    long["Country"] = long["Area"].replace(
        {v: k for k, v in country_names.items()})
    long = long[["Country", "Year", "Month", "CPI"]]
    return panel.merge(long, on=["Country", "Year", "Month"], how="left")


# ─────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────

def build_extended_panel(cfg=None) -> pd.DataFrame:
    if cfg is None:
        cfg = load_config()
    root = Path(cfg.root)

    # 1. Load fresh WFP CSVs for the three countries
    raw_dir = root / "data" / "raw" / "wfp_updated"
    frames = [_load_wfp_millet(cc, country, raw_dir)
              for country, cc in _COUNTRY_CODES.items()]
    raw_all = pd.concat(frames, ignore_index=True)
    logger.info("Loaded %d raw millet rows (all 3 countries, 2023+)",
                len(raw_all))

    # 2. Market metadata from the 2003-2022 panel (so admin1 / lat / lon
    #    identities are the same in both periods)
    panel_merged = pd.read_parquet(
        root / "data" / "interim" / "price_panel_merged.parquet")

    # 3. Aggregate to monthly grid, restrict to the 57 panel markets
    monthly = _aggregate_monthly_prices(raw_all, panel_merged)
    logger.info("Extended monthly grid: %d rows, %d markets",
                len(monthly), monthly["market"].nunique())

    # 4. Attach nearest-neighbour prices
    neigh = _infer_nearest_neighbours(panel_merged, root)
    monthly = _build_neighbour_prices(monthly, neigh)

    # 5. Attach climate (NASA POWER 2023-2025)
    climate_csv = (root / "data" / "raw" / "climate"
                         / "nasa_power_monthly_extended.csv")
    if climate_csv.exists():
        monthly = _attach_climate(monthly, climate_csv)
    else:
        logger.warning("NASA POWER extended CSV not found at %s — "
                        "Temperature/Precipitation will be NaN. "
                        "Run: uv run python -m sahel_signals.data.fetch_nasa_power_extended",
                        climate_csv)

    # 6. Attach CPI levels (2015=100) from the FAOSTAT bulk CSV
    fao_csv = (root / "data" / "raw" / "fao"
                     / "ConsumerPriceIndices_E_All_Data_NOFLAG.csv")
    if fao_csv.exists():
        monthly = _attach_cpi(monthly, fao_csv)
    else:
        logger.warning("FAOSTAT bulk CPI CSV missing at %s; CPI not attached",
                        fao_csv)

    # 7. Standard helper columns matching the 2003-2022 panel schema
    monthly["YearMonth"] = (monthly["Year"].astype(str) + "-"
                              + monthly["Month"].astype(str).str.zfill(2))
    monthly["Date"] = pd.to_datetime(monthly["YearMonth"] + "-01")
    monthly = monthly.sort_values(
        ["Country", "market", "Year", "Month"]).reset_index(drop=True)

    # 8. Save
    out = root / "data" / "interim" / "price_panel_extended.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_parquet(out, index=False)
    logger.info("Wrote %d rows to %s", len(monthly), out)

    # 9. Attrition report
    panel_mkts = set(panel_merged["market"].unique())
    ext_mkts   = set(monthly["market"].unique())
    dropped    = sorted(panel_mkts - ext_mkts)
    kept       = sorted(panel_mkts & ext_mkts)
    attrition_log = [{"market": m, "in_extended": (m in ext_mkts)}
                     for m in sorted(panel_mkts)]
    pd.DataFrame(attrition_log).to_csv(
        out.parent / "market_attrition_extended.csv", index=False)
    logger.info("Extended panel coverage: %d kept / %d attrit (of %d)",
                len(kept), len(dropped), len(panel_mkts))
    return monthly


def main() -> None:
    setup_logging()
    df = build_extended_panel()
    print(f"\nExtended panel shape: {df.shape}")
    print(f"  markets: {df['market'].nunique()}")
    print(f"  period: {df['Year'].min()}-{df['Month'].min():02d} "
          f"-> {df['Year'].max()}-{df['Month'].max():02d}")


if __name__ == "__main__":
    main()
