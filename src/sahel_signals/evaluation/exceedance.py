"""
Exceedance probability computation and bootstrap threshold estimation.

Implements the 95th-percentile threshold via moving-block bootstrap and
computes exceedance probabilities from the predicted mixture distribution.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from arch.bootstrap import MovingBlockBootstrap

# TensorFlow / TFP are imported lazily inside the functions that
# actually need them.  This lets the bootstrap_market_thresholds
# utility be imported in environments (e.g. CPU-only benchmarking
# scripts) without a TF install.
logger = logging.getLogger(__name__)


def bootstrap_market_thresholds(
    train_df: pd.DataFrame,
    return_col: str = "return_price",
    market_col: str = "market",
    country_col: str = "country_label",
    quantile: float = 0.95,
    n_bootstrap: int = 1000,
    block_size: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Compute market-level thresholds via moving-block bootstrap.

    For each market, draws ``n_bootstrap`` block-bootstrap samples and
    computes the requested quantile.  Returns the mean, lower (2.5th),
    and upper (97.5th) percentiles of the bootstrap distribution.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training data (or train+validation) with return and market columns.
    quantile : float
        Quantile for the threshold (default 0.95).

    Returns
    -------
    pd.DataFrame
        Columns: market, country, mean_threshold, lower_threshold, upper_threshold.
    """
    results = []
    groups = train_df.groupby([country_col, market_col])
    logger.info("Computing bootstrap thresholds for %d markets", len(groups))

    for (country, market), group in groups:
        if len(group) < block_size:
            logger.warning("Skipping %s/%s: only %d observations", country, market, len(group))
            continue

        values = group[return_col].values
        mbb = MovingBlockBootstrap(block_size, values, seed=seed)

        quants = []
        for (pos_data, _) in mbb.bootstrap(n_bootstrap):
            sample = pos_data[0]
            quants.append(np.percentile(sample, quantile * 100))
        quants = np.array(quants)

        results.append({
            "market": market,
            "country": country,
            "mean_threshold": quants.mean(),
            "lower_threshold": np.percentile(quants, 2.5),
            "upper_threshold": np.percentile(quants, 97.5),
        })

    return pd.DataFrame(results)


def compute_exceedance_probabilities(
    alpha: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """
    Compute P(Y > threshold) from the Laplace-mixture predictive.

    The ``sigma`` parameter is the Laplace scale ``b`` (as trained by
    the QRT loss over Laplace components in src/sahel_signals/models/mdn.py).
    """
    import tensorflow as tf
    import tensorflow_probability as tfp
    tfd = tfp.distributions
    dist = tfd.MixtureSameFamily(
        tfd.Categorical(probs=tf.cast(alpha, tf.float32)),
        tfd.Laplace(loc=tf.cast(mu, tf.float32),
                    scale=tf.cast(sigma, tf.float32)),
    )
    cdf_vals = dist.cdf(tf.constant(thresholds.astype(np.float32))).numpy()
    return 1.0 - cdf_vals


def compute_expected_shortfall_mixture(
    alpha: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """
    Expected Shortfall of a Laplace mixture above a threshold.

    Returns ``E[Y - tau | Y > tau]`` for each row, computed in closed form
    from the Laplace-mixture parameters.  Used for sizing anticipatory
    cash transfers proportional to expected severity given that a
    crisis occurs.

    Math (single Laplace(mu_j, b_j), standardised c_j = (tau - mu_j)/b_j)
    --------------------------------------------------------------------
    Let Z = (Y - mu_j)/b_j follow standard Laplace.  Then

        E[(Z - c) 1{Z > c}] =
            (1/2) * exp(-c)         if c >= 0,
            (1/2) * exp( c) - c     if c  < 0.

        P(Z > c) = 1 - F(c) =
            (1/2) * exp(-c)                  if c >= 0,
            1 - (1/2) * exp( c)              if c  < 0.

    Un-standardise: E[(Y - tau) 1{Y > tau}] = b_j * E[(Z - c_j) 1{Z > c_j}].

    Mixture:
        E[(Y - tau) 1{Y > tau}] = sum_j alpha_j * b_j * (term above)
        P(Y > tau)             = sum_j alpha_j * P(Z_j > c_j)
        ES                     = numerator / denominator.
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)   # Laplace scale b
    tau = np.asarray(thresholds, dtype=np.float64).reshape(-1, 1)

    b_safe = np.maximum(sigma, 1e-12)
    c = (tau - mu) / b_safe                        # standardised threshold

    # Component E[(Z - c) 1{Z > c}] — piecewise
    exp_neg_c = np.exp(-np.abs(c))                 # stable: exp(-|c|)
    # If c >= 0: (1/2) * exp(-c);  if c < 0: (1/2) * exp(c) - c
    component_E = np.where(
        c >= 0,
        0.5 * exp_neg_c,          # 0.5 * exp(-c)
        0.5 * exp_neg_c - c,      # 0.5 * exp(c) + (-c);  |c|=-c when c<0
    )
    # Component P(Z > c)
    component_P = np.where(
        c >= 0,
        0.5 * exp_neg_c,
        1.0 - 0.5 * exp_neg_c,
    )

    # Un-standardise via b_j scaling
    numerator = (alpha * b_safe * component_E).sum(axis=1)   # E[(Y-tau)+]
    denom = (alpha * component_P).sum(axis=1)                # P(Y > tau)
    es = np.where(denom > 1e-12, numerator / denom, 0.0)
    return es
