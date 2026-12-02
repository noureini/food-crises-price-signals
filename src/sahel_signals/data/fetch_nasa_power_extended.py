"""
Fetch NASA POWER monthly T2M + PRECTOTCORR_SUM for the 57 panel markets
for 2023-01 through 2025-06, producing the climate columns needed to
extend the analytical panel into the out-of-sample validation window.

Source: NASA POWER API (https://power.larc.nasa.gov/) — public, no auth.

Output: data/raw/climate/nasa_power_monthly_extended.csv, same schema
as data/raw/climate/nasa_power_monthly.csv so it can be concatenated
with the 2003-2022 file.
"""

from __future__ import annotations

import logging

from sahel_signals.config import load_config, setup_logging
from sahel_signals.data.fetch_climate import fetch_all_markets
from sahel_signals.data.build_market_gis import load_market_registry

logger = logging.getLogger(__name__)

START_YEAR = 2023
END_YEAR   = 2025


def main() -> None:
    setup_logging()
    cfg = load_config()

    markets = load_market_registry(cfg, commodity_filter="Millet")
    logger.info("Fetching NASA POWER %d-%d for %d markets",
                START_YEAR, END_YEAR, len(markets))

    out = cfg.root / "data" / "raw" / "climate" / "nasa_power_monthly_extended.csv"
    fetch_all_markets(
        markets, out,
        start_year=START_YEAR, end_year=END_YEAR,
        skip_if_exists=False,
    )
    print(f"NASA POWER extended -> {out}")


if __name__ == "__main__":
    main()
