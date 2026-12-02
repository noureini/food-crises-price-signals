"""
Common interface for benchmark forecasters.

Every model in the benchmarking table (MDN, ARIMAX, XGBoost-classifier,
IFPA) exposes the same four methods, so the benchmark script
(scripts/analysis/06_fig2_density_benchmark.py) can loop over them without
special-casing.

Two orthogonal capabilities are declared by class flags:
    is_probabilistic : bool
        True if the model returns a conditional density. Enables CRPS,
        NLL, MCB, coverage evaluation.
    alarm_only : bool
        True if the model only produces an alarm probability, not a
        predictive density (e.g., a classifier directly on {y > tau}).

Both can be True (classifier produces P(y>tau) without a density).
Both can be False only for a trivial baseline (constant prediction).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np
import pandas as pd


@dataclass
class PredictiveDensity:
    """Parametric predictive density evaluated at test points.

    For Gaussian-predictive-density models (e.g., ARIMAX-Gaussian):
        mu shape (n,)      predictive mean per test point
        sigma shape (n,)   predictive std per test point
        kind = "gaussian"

    For Gaussian-mixture models (e.g., MDN):
        alpha shape (n, K) mixture weights per test point
        mu shape (n, K)    component means
        sigma shape (n, K) component stds
        kind = "mixture_gaussian"
    """

    kind: str
    mu: np.ndarray
    sigma: np.ndarray
    alpha: Optional[np.ndarray] = None


class BaseForecaster(Protocol):
    """Protocol every benchmark competitor must implement."""

    is_probabilistic: bool
    alarm_only: bool
    name: str

    def fit(self, train_df: pd.DataFrame, *, horizon: int,
             target_col: str) -> "BaseForecaster":
        """Fit the model on the training panel for the given horizon."""
        ...

    def predict_mean(self, test_df: pd.DataFrame) -> np.ndarray:
        """Point forecast per test row.  NaN where not defined."""
        ...

    def predict_density(self, test_df: pd.DataFrame) -> Optional[PredictiveDensity]:
        """Predictive density per test row; None if alarm_only."""
        ...

    def predict_exceedance(self, test_df: pd.DataFrame,
                            tau_per_row: np.ndarray) -> np.ndarray:
        """Alarm probability P(y > tau_per_row[i] | X_i) per test row.

        tau_per_row : np.ndarray shape (n_test,)
            Market-and-horizon-specific threshold for each test row;
            allows each row to be evaluated against its own tau_{i,h}.
        """
        ...
