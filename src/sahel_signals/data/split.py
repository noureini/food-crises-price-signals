"""
Chronological train / validation / test split.

Splits by unique year-month to preserve temporal structure and avoid
look-ahead bias.  The first 70% of months go to training, the next 15%
to validation, and the remaining 15% to testing.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def split_data_chronologically(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    valid_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a panel dataset chronologically by unique year-month.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``Year`` and ``Month`` columns.
    train_frac : float
        Fraction of unique months assigned to training.
    valid_frac : float
        Fraction of unique months assigned to validation.

    Returns
    -------
    train_df, valid_df, test_df : tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
    """
    unique_months = (
        df[["Year", "Month"]]
        .drop_duplicates()
        .sort_values(by=["Year", "Month"])
        .reset_index(drop=True)
    )
    total_months = len(unique_months)

    train_end_idx = int(train_frac * total_months)
    valid_end_idx = train_end_idx + int(valid_frac * total_months)

    train_end_year, train_end_month = unique_months.iloc[train_end_idx].values
    valid_end_year, valid_end_month = unique_months.iloc[valid_end_idx].values

    def _ym_key(row):
        return row["Year"] * 100 + row["Month"]

    train_cutoff = train_end_year * 100 + train_end_month
    valid_cutoff = valid_end_year * 100 + valid_end_month

    ym = _ym_key(df)
    train_df = df[ym <= train_cutoff].copy()
    valid_df = df[(ym > train_cutoff) & (ym <= valid_cutoff)].copy()
    test_df = df[ym > valid_cutoff].copy()

    logger.info(
        "Split: train=%d (%.1f%%), valid=%d (%.1f%%), test=%d (%.1f%%)",
        len(train_df), 100 * len(train_df) / len(df),
        len(valid_df), 100 * len(valid_df) / len(df),
        len(test_df), 100 * len(test_df) / len(df),
    )
    return train_df, valid_df, test_df
