"""Tests for feature engineering pipeline."""


import numpy as np
import pandas as pd

from sahel_signals.data.engineer_features import (
    compute_real_prices,
    compute_log_returns,
    compute_monthly_diffs,
    create_lags,
    create_dummies,
)


def _make_sample_df(n_markets=2, n_months=10):
    """Create a minimal sample DataFrame for testing."""
    rows = []
    for m in range(n_markets):
        for t in range(n_months):
            rows.append({
                "Country": "Niger" if m == 0 else "Mali",
                "market": f"market_{m}",
                "Year": 2020,
                "Month": t + 1,
                "price": 100 + np.random.randn() * 10,
                "price_nearest_market_1": 100 + np.random.randn() * 10,
                "price_nearest_market_2": 100 + np.random.randn() * 10,
                "price_nearest_market_3": 100 + np.random.randn() * 10,
                "CPI": 1.0,
                "Temperature": 30 + np.random.randn(),
                "Precipitation": 50 + np.random.randn() * 20,
                "conflict_cat_fatalities": np.random.choice([0, 0, 0, 5, 10]),
                "event_type": np.random.choice(["Battles", "Protests", None]),
            })
    return pd.DataFrame(rows)


def test_compute_real_prices():
    df = _make_sample_df()
    result = compute_real_prices(df)
    assert "real_price" in result.columns
    assert "real_price_nearest_market_1" in result.columns


def test_compute_log_returns():
    df = _make_sample_df()
    df = compute_real_prices(df)
    result = compute_log_returns(df)
    assert "return_price" in result.columns
    assert "return_price_nearest_market_1" in result.columns


def test_create_lags():
    df = _make_sample_df()
    df = compute_real_prices(df)
    df = compute_log_returns(df)
    result = create_lags(df, n_lags=2)
    assert "lag1_return_price" in result.columns
    assert "lag2_return_price" in result.columns
    assert "lag1_return_price_nearest_market_3" in result.columns


def test_create_dummies():
    df = _make_sample_df()
    result = create_dummies(df, reference_country="Mali")
    assert "Country_Niger" in result.columns
    assert "Country_Mali" not in result.columns


def test_monthly_diffs():
    df = _make_sample_df()
    result = compute_monthly_diffs(df)
    assert "Precipitation_diff" in result.columns
