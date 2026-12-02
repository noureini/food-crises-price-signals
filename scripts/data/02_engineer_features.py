"""
Data step 2 -- feature engineering

Real prices, log-returns, lags, monthly differences and country dummies,
then merges the derived inputs in data/interim (GIS, calendar, macro,
substitute prices, conflict, remote sensing).

Inputs (read):
    data/interim/gee_features.parquet
    data/interim/gee_static_buffer_features.parquet
    data/interim/macro_features.parquet
    data/interim/market_calendar_features.parquet
    data/interim/market_gis_features.parquet
    data/interim/price_panel_merged.parquet
    data/interim/substitute_prices.parquet
    data/interim/substitute_prices_admin1.parquet

Outputs (written):
    data/interim/features_engineered.parquet

Run:
    uv run python scripts/data/02_engineer_features.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Engineer features from the merged panel, then enrich with all
externally-built feature parquets (GIS / calendar / macro / substitute
prices / HAPI / GEE).

Target-cereal flag
------------------
``--target-cereal millet|sorghum|rice``  (default: ``millet``)

When set, the substitute-price columns for the target's own cereal are
dropped (they are redundant with the own-market lag features); the
other two cereals' return lags remain as cross-commodity substitutes.


Outputs
-------
    data/interim/features_engineered.parquet
"""

from __future__ import annotations

import argparse


import pandas as pd

from sahel_signals.config import load_config, setup_logging

from sahel_signals.data.engineer_features import engineer_features

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-cereal", default="millet",
        choices=["millet", "sorghum", "rice"],
        help="Target commodity; drops own-cereal substitute features.",
    )
    parser.add_argument(
        "--no-external", action="store_true",
        help="Skip merging external feature parquets (base features only).",
    )
    args = parser.parse_args()

    setup_logging()
    cfg = load_config()

    df = pd.read_parquet(cfg.paths.interim.panel)
    print(f"Base panel: {df.shape[0]} rows x {df.shape[1]} cols")

    df = engineer_features(
        df,
        reference_country=cfg.reference_country,
        target_cereal=args.target_cereal,
        merge_external=not args.no_external,
    )

    output_path = cfg.paths.interim.features
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    print()
    print("=" * 64)
    print(f"Engineered features -> {output_path}")
    print("=" * 64)
    print(f"  Final shape: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"  Target cereal: {args.target_cereal}")

    print(f"\n  Feature coverage ({len(cfg.all_features)} features configured):")
    for f in cfg.all_features:
        if f in df.columns:
            n_ok = df[f].notna().sum()
            status = "OK  "
        else:
            status = "MISS"
            n_ok = 0
        print(f"    {status} {f:<40s}  {n_ok:>6,}/{len(df):,}")

if __name__ == "__main__":
    main()
