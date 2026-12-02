"""
Data step 1 -- market-month price panel

Loads the pre-assembled 2003-2022 panel (WFP prices, nearest-market prices,
NASA POWER climate, FAOSTAT CPI), applies market-name corrections, and
replaces the ACLED event-type conflict columns of that file with the HDX HAPI
conflict features.

Inputs (read):
    data/interim/conflict_features.parquet
    data/raw/data_set_for_price_prediction_with_ml_13082023.xlsx

Outputs (written):
    data/interim/price_panel_merged.parquet

Run:
    uv run python scripts/data/01_build_panel.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Build the merged panel dataset from raw sources.

Loads the pre-assembled dataset (which combines WFP prices, ACLED conflict,
NASA POWER climate, and FAO CPI), applies market name corrections, swaps in
the HAPI conflict features, and saves as Parquet for downstream processing.
"""


from sahel_signals.config import load_config, setup_logging

from sahel_signals.data.fetch_hapi_conflict import (
    build_conflict_features,
    enrich_panel_with_hapi_conflict,
)

from sahel_signals.data.load_raw import load_prepared_dataset

def main():
    setup_logging()
    cfg = load_config()

    prepared_path = cfg.root / "data" / "raw" / "data_set_for_price_prediction_with_ml_13082023.xlsx"
    df = load_prepared_dataset(prepared_path)

    # Ensure HAPI conflict features exist; build if missing
    conflict_path = cfg.root / "data" / "interim" / "conflict_features.parquet"
    if not conflict_path.exists():
        raw_dir = cfg.root / "data" / "raw" / "acled_updated"
        build_conflict_features(raw_dir, conflict_path)

    # Replace the pre-assembled ACLED event-type columns with HAPI three-channel features
    df = enrich_panel_with_hapi_conflict(df, conflict_path)

    output_path = cfg.paths.interim.panel
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    print(f"Panel saved to {output_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Markets: {df['market'].nunique()}")
    print(f"  Countries: {df['Country'].unique().tolist()}")
    print(f"  Date range: {df['Year'].min():.0f}-{df['Year'].max():.0f}")
    hapi_cols = [c for c in df.columns
                  if c.endswith(('_fatalities', '_events')) or c.startswith('log1p_')]
    print(f"  HAPI conflict cols: {hapi_cols}")

if __name__ == "__main__":
    main()
