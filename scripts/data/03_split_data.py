"""
Data step 3 -- chronological train / validation / test split

Splits the 2003-2022 feature panel chronologically by year-month (70 / 15 /
15).

Inputs (read):
    data/interim/features_engineered.parquet

Outputs (written):
    data/processed/test.parquet
    data/processed/train.parquet
    data/processed/validation.parquet

Run:
    uv run python scripts/data/03_split_data.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Split engineered features into train / validation / test sets.

Uses chronological splitting by unique year-month (70 / 15 / 15).
"""


import pandas as pd

from sahel_signals.config import load_config, setup_logging

from sahel_signals.data.split import split_data_chronologically

def main():
    setup_logging()
    cfg = load_config()

    df = pd.read_parquet(cfg.paths.interim.features)

    fracs = cfg.split_fractions
    train_df, valid_df, test_df = split_data_chronologically(
        df,
        train_frac=fracs["train_fraction"],
        valid_frac=fracs["validation_fraction"],
    )

    for name, split_df in [("train", train_df), ("validation", valid_df), ("test", test_df)]:
        path = getattr(cfg.paths.processed, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        split_df.to_parquet(path, index=False)
        print(f"  {name}: {split_df.shape[0]} rows -> {path}")

    print(f"\nTarget: {cfg.target}")
    print(f"Features ({len(cfg.all_features)}):")
    for f in cfg.all_features:
        print(f"  - {f}")

if __name__ == "__main__":
    main()
