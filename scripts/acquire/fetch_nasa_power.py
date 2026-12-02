"""Fetch monthly climate data from NASA POWER for all millet-market locations.

Market list is derived from the raw WFP Food Prices CSVs (same source
as build_market_gis.py), filtered to commodity == 'Millet' so the
climate fetch covers exactly the same markets as the rest of the
pipeline.  Use --no-filter to fetch for all commodities' markets.
"""

import argparse


from sahel_signals.config import load_config, setup_logging

from sahel_signals.data.fetch_climate import fetch_all_markets

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-skip", action="store_true",
                        help="Re-download even if file exists")
    parser.add_argument("--no-filter", action="store_true",
                        help="Fetch for all markets, not just Millet-trading ones")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config()

    # Use the same market registry as build_market_gis.py so the two
    # pipelines stay consistent (58 millet markets by default).
    from sahel_signals.data.build_market_gis import load_market_registry
    commodity = None if args.no_filter else "Millet"
    markets = load_market_registry(cfg, commodity_filter=commodity)
    print(f"Fetching NASA POWER for {len(markets)} markets "
          f"(filter: {commodity or 'none'})")

    # Extended climate window: 2000-2022 covers both the 2000-2019
    # climatology used for static rainfall features AND the test window
    # (2020-2022) for monthly anomaly features.
    output_path = cfg.root / "data" / "raw" / "climate" / "nasa_power_monthly.csv"
    fetch_all_markets(
        markets, output_path,
        start_year=2000, end_year=2022,
        skip_if_exists=not args.no_skip,
    )

if __name__ == "__main__":
    main()
