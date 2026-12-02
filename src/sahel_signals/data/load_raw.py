"""
Load the pre-assembled 2003-2022 panel Excel.

``load_prepared_dataset`` loads the 2023-08 panel file that provides the
stable columns — WFP millet prices, NASA POWER temperature/precipitation,
FAOSTAT CPI — already aligned at market-month granularity for
2003-04 -> 2022-12.

Conflict features come from HAPI, not from the ACLED columns of this
file: scripts/data/01_build_panel.py drops those columns and merges in the
HAPI-based three-channel conflict block via
``sahel_signals.data.fetch_hapi_conflict.enrich_panel_with_hapi_conflict``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

MARKET_NAME_CORRECTIONS = {
    "Ouagadougo (Sankaryare)": "Ouagadougou (Sankaryare)",
    "S√©gou Centre": "Ségou Centre",
    "S√©gou Ch√¢teau": "Ségou Château",
    "Sikasso M√©dine": "Sikasso Médine",
    "Faladi√©": "Faladié",
}

EXCLUDED_MARKETS = ["Dosso Commune"]


def load_prepared_dataset(path: Path) -> pd.DataFrame:
    """
    Load the pre-assembled panel Excel (2023-08 file).

    Used as the source of the stable columns (prices, NASA POWER
    temperature/precipitation, FAOSTAT CPI, market metadata) that cover
    2003-04 -> 2022-12.  Downstream, scripts/data/01_build_panel.py drops the
    two ACLED conflict columns (``event_type`` and
    ``conflict_cat_fatalities``) and replaces them with the HAPI
    three-channel conflict block.

    Parameters
    ----------
    path : Path
        Path to ``data_set_for_price_prediction_with_ml_13082023.xlsx``.

    Returns
    -------
    pd.DataFrame
        Columns: Country, market, admin1, admin2, latitude, longitude,
        Year, Month, price, usdprice, price_nearest_market_{1,2,3},
        YearMonth, Date, Temperature, Precipitation, CPI, plus the two
        ACLED conflict columns that the panel build drops.
    """
    logger.info("Loading prepared dataset from %s", path)
    df = pd.read_excel(path)

    # Correct known market name issues
    df["market"] = df["market"].replace(MARKET_NAME_CORRECTIONS).str.strip()

    # Exclude markets with insufficient weather data
    n_before = len(df)
    df = df[~df["market"].isin(EXCLUDED_MARKETS)].copy()
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        logger.info("Dropped %d rows for excluded markets: %s", n_dropped, EXCLUDED_MARKETS)

    logger.info("Loaded %d rows, %d markets, %d countries",
                len(df), df["market"].nunique(), df["Country"].nunique())
    return df


