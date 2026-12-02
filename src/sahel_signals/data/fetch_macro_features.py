"""
Fetch macro / macroeconomic time-varying features that enter the MDN
as continuous real-time proxies for demand-side and cost-side shocks.

Three features produced, each monthly, for the full 2003-2030 window:

1. fao_cereal_index                 FAO Cereal Price Index (global,
                                    monthly).  Proxy for global cereal
                                    market pressure (Ukraine war, etc.).

2. oil_brent_usd                   World Bank Pink Sheet Brent crude
                                    oil ($/bbl, monthly).  Proxy for
                                    imported-fuel cost → domestic diesel
                                    → transport-cost channel.

3. cpi_mom_inflation               Month-over-month log change in
                                    national CPI.  Proxy for local
                                    macro stress / inflationary pass-
                                    through.  Per-country.

Data sources
------------
FAO FPI:     https://www.fao.org/worldfoodsituation/foodpricesindex/en/
WB Pink Sht: https://www.worldbank.org/en/research/commodity-markets
FAOSTAT CPI: already downloaded at data/raw/fao/Consumer price Index_month_year.xlsx

Cache policy
------------
First run fetches from source and caches to data/raw/macro/*.csv.
Subsequent runs read the cache unless --no-skip is passed.  Makes the
pipeline reproducible and offline-friendly.

Run
---
uv run python -m sahel_signals.data.fetch_macro_features
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from sahel_signals.config import load_config, setup_logging

logger = logging.getLogger(__name__)


# FAO File Price Index — the canonical URL keeps being rotated by FAO
# with every monthly update.  We try a few plausible locations before
# giving up and asking the user to download manually.
_FAO_FPI_URLS = (
    "https://www.fao.org/images/worldfoodsituationlibraries/"
    "default-document-library/food_price_indices_data.xlsx",
    "https://www.fao.org/docs/slc/public/FAO-FPI/CSV_Version/food_price_indices_data.csv",
    "https://www.fao.org/fileadmin/templates/worldfood/"
    "Reports_and_docs/Food_price_indices_data.xlsx",
)
# WB Pink Sheet (commodity markets historical data)
_WB_PINK_URL = (
    "https://thedocs.worldbank.org/en/doc/"
    "5d903e848db1d1b83e0ec8f744e55570-0350012021/related/"
    "CMO-Historical-Data-Monthly.xlsx"
)


# ─────────────────────────────────────────────────────────────────────
# Feature 1: FAO Cereal Price Index (global)
# ─────────────────────────────────────────────────────────────────────

def fetch_fao_cereal_index(cache_path: Path, *, use_cache: bool = True) -> pd.DataFrame:
    """
    Monthly FAO Cereal Price Index, 1990 — present.

    Returns DataFrame with columns: Year, Month, fao_cereal_index.
    """
    if use_cache and cache_path.exists():
        logger.info("Loading cached FAO FPI from %s", cache_path)
        return pd.read_csv(cache_path)

    # 1. Prefer locally-placed XLSX / CSV.  The FAO rotates download
    #    URLs monthly, so manual download + local placement is the most
    #    reliable path.  Look in both data/raw/ and data/raw/fao/.
    raw_dir = cache_path.parent.parent.parent / "raw"
    candidates = []
    for d in (raw_dir, raw_dir / "fao"):
        if d.exists():
            candidates.extend(sorted(d.glob("ffpi*.xlsx")))
            candidates.extend(sorted(d.glob("ffpi*.xls")))
            candidates.extend(sorted(d.glob("food_price_indices*.xlsx")))
            candidates.extend(sorted(d.glob("fao_cereal_index.csv")))
    r_content = None
    chosen = None
    for p in candidates:
        logger.info("Using locally-placed FAO file: %s", p)
        chosen = p
        if p.suffix.lower() in (".xlsx", ".xls"):
            r_content = p.read_bytes()
            break
        elif p.suffix == ".csv":
            df = pd.read_csv(p)
            if all(c in df.columns for c in ["Year", "Month", "fao_cereal_index"]):
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(cache_path, index=False)
                return df

    # 2. If no local file, try the rotating URLs
    if r_content is None:
        for url in _FAO_FPI_URLS:
            logger.info("Fetching FAO FPI from %s", url)
            try:
                resp = requests.get(url, timeout=60)
                resp.raise_for_status()
                r_content = resp.content
                chosen = url
                break
            except Exception as e:
                logger.info("  try failed: %s", e)

    if r_content is None:
        logger.warning(
            "No FAO FPI source found (no local file in data/raw, all URLs "
            "stale).  Download manually from "
            "https://www.fao.org/worldfoodsituation/foodpricesindex/en/ "
            "and save to data/raw/ffpi-data.xlsx.  Returning empty frame."
        )
        return pd.DataFrame(columns=["Year", "Month", "fao_cereal_index"])

    # Shim: the parsing code below expects `r.content`
    class _R:
        content = r_content
    r = _R()

    # FAO publishes Excel with header rows; the data sheet is
    # "Indices Prix Alim Mensuel" or "Monthly Real".  Robust approach:
    # parse all sheets, pick the one containing 'Cereals' column.
    xl = pd.ExcelFile(io.BytesIO(r.content))
    for sh in xl.sheet_names:
        df = xl.parse(sh, header=None)
        # Heuristic: find header row containing 'Cereals' string
        hdr_row = None
        for i, row in df.iterrows():
            if row.astype(str).str.contains("Cereal", case=False).any():
                hdr_row = i
                break
        if hdr_row is None:
            continue
        df = xl.parse(sh, header=hdr_row)
        # Find the cereals column
        cer_col = next((c for c in df.columns
                        if "cereal" in str(c).lower()), None)
        date_col = next((c for c in df.columns
                         if "date" in str(c).lower()), None)
        if cer_col is None or date_col is None:
            continue
        df = df[[date_col, cer_col]].dropna()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])
        df["Year"] = df[date_col].dt.year
        df["Month"] = df[date_col].dt.month
        df["fao_cereal_index"] = pd.to_numeric(df[cer_col], errors="coerce")
        out = (df[["Year", "Month", "fao_cereal_index"]]
               .dropna().drop_duplicates(["Year", "Month"])
               .sort_values(["Year", "Month"]).reset_index(drop=True))

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache_path, index=False)
        logger.info("  → %d monthly rows saved to %s", len(out), cache_path)
        return out

    logger.warning("Could not parse FAO FPI Excel — returning empty frame")
    return pd.DataFrame(columns=["Year", "Month", "fao_cereal_index"])


# ─────────────────────────────────────────────────────────────────────
# Feature 2: World Bank Pink Sheet — Brent oil (diesel proxy)
# ─────────────────────────────────────────────────────────────────────

def fetch_brent_oil(cache_path: Path, *, use_cache: bool = True) -> pd.DataFrame:
    """
    Monthly Brent crude oil price ($/bbl), WB Pink Sheet.

    Returns DataFrame with columns: Year, Month, oil_brent_usd.

    Rationale: Sahel countries import ~80-100% of their diesel; domestic
    retail prices track international crude with a short lag and a
    country-level margin.  Brent monthly captures the shock component
    without requiring per-country retail-price data (which is patchy).
    """
    if use_cache and cache_path.exists():
        logger.info("Loading cached WB oil from %s", cache_path)
        return pd.read_csv(cache_path)

    # 1. Prefer locally-placed CMO Historical Data Monthly xlsx
    raw_dir = cache_path.parent.parent.parent / "raw"
    local_candidates = list(raw_dir.glob("CMO-Historical*.xlsx")) + \
                       list(raw_dir.glob("cmo-historical*.xlsx"))
    r_content = None
    if local_candidates:
        p = local_candidates[0]
        logger.info("Using locally-placed WB CMO file: %s", p)
        r_content = p.read_bytes()

    # 2. Otherwise try the online URL
    if r_content is None:
        logger.info("Fetching WB Pink Sheet from %s", _WB_PINK_URL)
        try:
            resp = requests.get(_WB_PINK_URL, timeout=60)
            resp.raise_for_status()
            r_content = resp.content
        except Exception as e:
            logger.warning("WB oil fetch failed: %s", e)
            return pd.DataFrame(columns=["Year", "Month", "oil_brent_usd"])

    # Shim so rest of the parser sees .content
    class _R:
        content = r_content
    r = _R()

    # Pink Sheet has sheet "Monthly Prices" with a 6-row header
    xl = pd.ExcelFile(io.BytesIO(r.content))
    sheet = next((s for s in xl.sheet_names
                  if "Monthly Prices" in s or "monthly" in s.lower()),
                 xl.sheet_names[0])
    df = xl.parse(sheet, header=4)   # header usually on row 5 (0-indexed=4)
    # First column is date like "1960M01"; find a column containing "Brent"
    brent_col = next((c for c in df.columns
                      if "brent" in str(c).lower()
                      or "crude" in str(c).lower()
                      and "avg" not in str(c).lower()), None)
    # If parsing fails, fall back to first column matching "Crude oil, Brent"
    if brent_col is None:
        for c in df.columns:
            if "brent" in str(c).lower():
                brent_col = c; break
    if brent_col is None:
        logger.warning("Could not find Brent column; available: %s",
                       list(df.columns)[:10])
        return pd.DataFrame(columns=["Year", "Month", "oil_brent_usd"])

    date_col = df.columns[0]
    df = df[[date_col, brent_col]].dropna()

    # Parse "1960M01" style dates
    def _p(s):
        try:
            s = str(s).strip()
            if "M" in s:
                y, m = s.split("M")
                return int(y), int(m)
            d = pd.to_datetime(s, errors="coerce")
            return d.year, d.month
        except Exception:
            return None, None

    ym = df[date_col].apply(_p)
    df["Year"]  = ym.apply(lambda x: x[0])
    df["Month"] = ym.apply(lambda x: x[1])
    df["oil_brent_usd"] = pd.to_numeric(df[brent_col], errors="coerce")
    out = (df[["Year", "Month", "oil_brent_usd"]]
           .dropna().drop_duplicates(["Year", "Month"])
           .sort_values(["Year", "Month"]).reset_index(drop=True))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache_path, index=False)
    logger.info("  → %d monthly rows saved to %s", len(out), cache_path)
    return out


# ─────────────────────────────────────────────────────────────────────
# Feature 3: CPI month-over-month inflation (per country)
# ─────────────────────────────────────────────────────────────────────

def _parse_faostat_bulk_cpi_levels(csv_path: Path) -> pd.DataFrame:
    """
    Parse FAOSTAT ConsumerPriceIndices_E_All_Data.csv bulk file.
    Returns LEVELS (not inflation); ``compute_cpi_inflation`` computes
    the log-differences.

    Returns: DataFrame with Country, Year, Month, cpi_level.
    """
    df = pd.read_csv(csv_path, encoding="latin-1")

    country_map = {
        "Burkina Faso": "Burkina",
        "Mali":         "Mali",
        "Niger":        "Niger",
    }
    df = df[df["Area"].isin(country_map)].copy()
    df["Country"] = df["Area"].map(country_map)
    df = df[df["Item"] == "Consumer Prices, General Indices (2015 = 100)"]
    df = df[df["Element"] == "Value"]
    MONTHS = {
        "January": 1, "February": 2, "March": 3, "April": 4,
        "May": 5, "June": 6, "July": 7, "August": 8,
        "September": 9, "October": 10, "November": 11, "December": 12,
    }
    df = df[df["Months"].isin(MONTHS)].copy()
    df["Month"] = df["Months"].map(MONTHS)

    year_cols = [c for c in df.columns if c.startswith("Y") and c[1:].isdigit()]
    long = df.melt(
        id_vars=["Country", "Month"],
        value_vars=year_cols,
        var_name="year_col", value_name="cpi_level",
    )
    long["Year"] = long["year_col"].str[1:].astype(int)
    long["cpi_level"] = pd.to_numeric(long["cpi_level"], errors="coerce")
    long = long.dropna(subset=["cpi_level"])
    long = long[long["cpi_level"] > 0].copy()
    long["cpi_level"] = long["cpi_level"].astype("float64")
    logger.info("  bulk CPI levels: %d rows, %d-%02d → %d-%02d",
                len(long),
                long.Year.min(),
                long[long.Year == long.Year.min()].Month.min(),
                long.Year.max(),
                long[long.Year == long.Year.max()].Month.max())
    return long[["Country", "Year", "Month", "cpi_level"]]


def compute_cpi_inflation(cfg) -> pd.DataFrame:
    """
    Compute monthly CPI log-change (MoM inflation) per country.

    CPI source — FAOSTAT bulk release
    ---------------------------------
    Uses the FAOSTAT ConsumerPriceIndices bulk file
    (``ConsumerPriceIndices_E_All_Data.csv``, General Indices,
    2015 = 100).  FAOSTAT periodically revises its historical series to
    apply updated national-statistics-office methodologies; a single
    bulk release gives one internally consistent series across the
    whole 2000-2025 span, which is used for all periods.

    Falls back to the FAOSTAT xlsx export (``cfg.paths.raw.cpi``) only
    if the bulk file is missing.

    Returns DataFrame: Country, Year, Month, cpi_mom_inflation.
    """
    xlsx_path = Path(cfg.paths.raw.cpi)
    bulk_csv = xlsx_path.parent / "ConsumerPriceIndices_E_All_Data.csv"

    if bulk_csv.exists():
        logger.info("Loading FAOSTAT bulk CPI from %s", bulk_csv)
        levels = _parse_faostat_bulk_cpi_levels(bulk_csv)
    elif xlsx_path.exists():
        logger.info("Bulk CPI not found; falling back to the FAOSTAT xlsx export")
        levels = _parse_cpi_xlsx(xlsx_path)
    else:
        logger.error("No CPI source found")
        return pd.DataFrame(columns=["Country", "Year", "Month",
                                      "cpi_mom_inflation"])

    # Compute MoM log-change, per country
    levels = levels.sort_values(
        ["Country", "Year", "Month"]
    ).reset_index(drop=True)
    levels["cpi_mom_inflation"] = (
        levels.groupby("Country")["cpi_level"]
              .transform(lambda s: np.log(s.astype(float)).diff())
    )
    out = levels[["Country", "Year", "Month",
                   "cpi_mom_inflation"]].dropna()
    logger.info("  final CPI coverage: %d rows, %d-%02d → %d-%02d",
                len(out),
                int(out.Year.min()),
                int(out[out.Year == out.Year.min()].Month.min()),
                int(out.Year.max()),
                int(out[out.Year == out.Year.max()].Month.max()))
    return out


def _parse_cpi_xlsx(cpi_path: Path) -> pd.DataFrame:
    """Parse the long-format FAOSTAT CPI xlsx export.  Returns levels."""
    logger.info("Loading CPI Excel from %s", cpi_path)
    df = pd.read_excel(cpi_path)

    # FAOSTAT CPI columns vary by vintage; try to detect
    country_col = next((c for c in df.columns
                        if str(c).lower() in
                        ("area", "country", "countryname", "area code (iso3)")),
                       None)
    year_col = next((c for c in df.columns
                     if str(c).lower() == "year"), None)
    month_col = next((c for c in df.columns
                      if str(c).lower() in ("months", "month")), None)
    value_col = next((c for c in df.columns
                      if str(c).lower() == "value"), None)
    if None in (country_col, year_col, value_col):
        logger.warning("Unexpected CPI file schema. Columns: %s",
                       list(df.columns))
        return pd.DataFrame(columns=["Country", "Year", "Month",
                                      "cpi_mom_inflation"])

    # Map FAOSTAT country names to our labels
    country_map = {
        "Burkina Faso": "Burkina",
        "Mali":         "Mali",
        "Niger":        "Niger",
    }
    df = df[df[country_col].isin(country_map)].copy()
    df["Country"] = df[country_col].map(country_map)
    df["Year"] = pd.to_numeric(df[year_col], errors="coerce").astype("Int64")

    # Parse "Months" field — FAOSTAT encodes as "January", "February" ...
    if month_col is not None:
        MONTH = {m: i for i, m in enumerate(
            ["January", "February", "March", "April", "May", "June",
             "July", "August", "September", "October", "November", "December"],
            start=1,
        )}
        df["Month"] = df[month_col].map(MONTH)
    else:
        df["Month"] = 6  # yearly → midyear placeholder

    df = df.dropna(subset=["Country", "Year", "Month", value_col])
    df["cpi_level"] = pd.to_numeric(df[value_col], errors="coerce")
    # Drop non-positive levels — log(0) and log(negative) are invalid
    df = df[df["cpi_level"] > 0].copy()
    df["cpi_level"] = df["cpi_level"].astype("float64")
    df["Month"] = df["Month"].astype("Int64")
    # Return LEVELS; compute_cpi_inflation computes the log-differences.
    logger.info("  xlsx CPI levels: %d rows, %d-%02d → %d-%02d",
                len(df),
                int(df.Year.min()),
                int(df[df.Year == df.Year.min()].Month.min()),
                int(df.Year.max()),
                int(df[df.Year == df.Year.max()].Month.max()))
    return df[["Country", "Year", "Month", "cpi_level"]].dropna()


# ─────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────

def build_all(cfg=None, *, use_cache: bool = True) -> pd.DataFrame:
    """
    Build the full monthly macro panel.  One row per (Country, Year,
    Month).  For features that are globally constant (FAO FPI, Brent),
    the value is repeated across countries.
    """
    if cfg is None:
        cfg = load_config()

    cache_dir = Path(cfg.root) / "data" / "raw" / "macro"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fao = fetch_fao_cereal_index(cache_dir / "fao_cereal_index.csv",
                                 use_cache=use_cache)
    oil = fetch_brent_oil(cache_dir / "brent_oil_wb.csv",
                          use_cache=use_cache)
    cpi = compute_cpi_inflation(cfg)

    # Global features merged onto country-level skeleton
    yrs  = range(2003, 2031)
    mths = range(1, 13)
    skel = pd.DataFrame([(c, y, m)
                         for c in ["Burkina", "Mali", "Niger"]
                         for y in yrs for m in mths],
                         columns=["Country", "Year", "Month"])
    out = (skel
           .merge(fao, on=["Year", "Month"], how="left")
           .merge(oil, on=["Year", "Month"], how="left")
           .merge(cpi, on=["Country", "Year", "Month"], how="left"))

    # ── Stationarity transforms ─────────────────────────────────────
    # Index and oil levels are non-stationary (strong trends across
    # 2003-2022 — especially 2022 shock).  Convert to MoM log-returns
    # so they live in the same dimensional space as the other
    # price-like features (own returns, CPI inflation, substitute
    # grain returns).  Keep both level and return columns so downstream
    # diagnostics can inspect either; `scripts/data/02_engineer_features.py`
    # drops the levels before MDN training.
    out = out.sort_values(["Country", "Year", "Month"]).reset_index(drop=True)
    # Force float cast and positivity check before log-transforming
    for col in ("fao_cereal_index", "oil_brent_usd"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out.loc[out[col] <= 0, col] = np.nan
    out["fao_cereal_index_return"] = (
        out.groupby("Country")["fao_cereal_index"]
           .transform(lambda s: np.log(s.astype(float)).diff())
    )
    out["oil_brent_return"] = (
        out.groupby("Country")["oil_brent_usd"]
           .transform(lambda s: np.log(s.astype(float)).diff())
    )

    # Save
    save_path = Path(cfg.root) / "data" / "interim" / "macro_features.parquet"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(save_path, index=False)
    logger.info("Saved %d-row macro-features parquet to %s",
                len(out), save_path)

    print("\n" + "=" * 64)
    print("Macro features — time-varying panel")
    print("=" * 64)
    print(f"  Rows: {len(out)} "
          f"(3 countries × {len(yrs)} years × 12 months = {3*len(yrs)*12})")
    for c in ["fao_cereal_index", "fao_cereal_index_return",
              "oil_brent_usd", "oil_brent_return",
              "cpi_mom_inflation"]:
        if c not in out.columns:
            continue
        n_ok = out[c].notna().sum()
        pct = 100.0 * n_ok / len(out)
        print(f"  {c:<28s}: {n_ok}/{len(out)} populated ({pct:4.1f}%)  "
              f"mean={out[c].mean():.3f}")
    print(f"\n  → {save_path}")
    print("  (Levels kept for diagnostics; use *_return columns in MDN "
          "training — see scripts/data/02_engineer_features.py.)")
    return out


def main():
    setup_logging()
    build_all()


if __name__ == "__main__":
    main()
