"""
Fetch monthly climate data from the NASA POWER API.

Retrieves near-surface air temperature (T2M) and corrected total
precipitation (PRECTOTCORR_SUM) for each market location.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

NASA_POWER_URL = (
    "https://power.larc.nasa.gov/api/temporal/monthly/point"
    "?parameters=T2M,PRECTOTCORR_SUM"
    "&community=SB"
    "&longitude={lon}&latitude={lat}"
    "&format=JSON&start={start}&end={end}"
)


def fetch_market_climate(
    lat: float, lon: float, market: str,
    start_year: int = 2003, end_year: int = 2021,
) -> pd.DataFrame:
    """Fetch monthly T2M and precipitation for a single market."""
    url = NASA_POWER_URL.format(lon=lon, lat=lat, start=start_year, end=end_year)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    params = data["properties"]["parameter"]

    t2m = pd.DataFrame(list(params["T2M"].items()), columns=["yearmonth", "T2M"])
    prec = pd.DataFrame(
        list(params["PRECTOTCORR_SUM"].items()), columns=["yearmonth", "PRECTOTCORR_SUM"]
    )

    merged = t2m.merge(prec, on="yearmonth")
    merged["year"] = merged["yearmonth"].str[:4].astype(int)
    merged["month"] = merged["yearmonth"].str[4:].astype(int)

    # Filter out annual summary rows (month = 13)
    merged = merged[merged["month"] <= 12].copy()

    merged["latitude"] = lat
    merged["longitude"] = lon
    merged["market"] = market
    return merged[["latitude", "longitude", "year", "month", "T2M", "PRECTOTCORR_SUM", "market"]]


def fetch_all_markets(
    markets_df: pd.DataFrame,
    output_path: Path,
    start_year: int = 2003,
    end_year: int = 2021,
    skip_if_exists: bool = True,
) -> pd.DataFrame:
    """
    Fetch climate data for all markets and save to CSV.

    Parameters
    ----------
    markets_df : pd.DataFrame
        Must contain columns: market, latitude, longitude.
    output_path : Path
        Where to save the resulting CSV.
    start_year, end_year : int
        NASA POWER API year range.
    skip_if_exists : bool
        If True and output_path exists, load from disk instead.

    Returns
    -------
    pd.DataFrame
    """
    if skip_if_exists and output_path.exists():
        logger.info("Climate data already exists at %s, loading from disk", output_path)
        return pd.read_csv(output_path)

    unique_markets = markets_df[["market", "latitude", "longitude"]].drop_duplicates()
    logger.info("Fetching climate data for %d markets", len(unique_markets))

    frames = []
    for _, row in unique_markets.iterrows():
        logger.info("  Fetching %s (%.4f, %.4f)", row["market"], row["latitude"], row["longitude"])
        df = fetch_market_climate(
            row["latitude"], row["longitude"], row["market"],
            start_year, end_year,
        )
        frames.append(df)
        time.sleep(0.5)  # rate-limit courtesy

    result = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    logger.info("Saved climate data (%d rows) to %s", len(result), output_path)
    return result
