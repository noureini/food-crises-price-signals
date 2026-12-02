"""Tests for chronological data splitting."""


import pandas as pd

from sahel_signals.data.split import split_data_chronologically


def test_split_no_overlap():
    """Train, validation, and test sets should not share any year-month."""
    df = pd.DataFrame({
        "Year": [2020] * 12 + [2021] * 12 + [2022] * 12,
        "Month": list(range(1, 13)) * 3,
        "value": range(36),
    })

    train, valid, test = split_data_chronologically(df, 0.7, 0.15)

    train_ym = set(zip(train["Year"], train["Month"]))
    valid_ym = set(zip(valid["Year"], valid["Month"]))
    test_ym = set(zip(test["Year"], test["Month"]))

    assert len(train_ym & valid_ym) == 0, "Train and validation overlap"
    assert len(train_ym & test_ym) == 0, "Train and test overlap"
    assert len(valid_ym & test_ym) == 0, "Validation and test overlap"


def test_split_all_rows_covered():
    df = pd.DataFrame({
        "Year": [2020] * 12 + [2021] * 12,
        "Month": list(range(1, 13)) * 2,
        "value": range(24),
    })
    train, valid, test = split_data_chronologically(df, 0.7, 0.15)
    assert len(train) + len(valid) + len(test) == len(df)
