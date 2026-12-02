"""
Probability Integral Transform (PIT) diagnostics and EMD accuracy.

Evaluates the quality of predicted probability density functions by
checking that PIT values follow a Uniform(0,1) distribution.

NOTE on distribution family:
    The MDN is trained with Laplace mixture components (see
    src/sahel_signals/models/mdn.py).  The PIT and NLL computations below use
    ``tfd.Laplace`` accordingly; the ``sigma`` parameter is the
    Laplace scale ``b`` (Var = 2*b^2, not sigma^2 as for Gaussian).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from scipy.stats import wasserstein_distance

tfd = tfp.distributions


def compute_pit_values(
    alpha: np.ndarray, mu: np.ndarray, sigma: np.ndarray, y_true: np.ndarray,
) -> np.ndarray:
    """
    Compute PIT values from Laplace-mixture parameters.

    Parameters
    ----------
    alpha, mu, sigma : np.ndarray, shape (n, K)
        Mixture weights, Laplace locations, and Laplace scales (b).
    y_true : np.ndarray, shape (n,)

    Returns
    -------
    np.ndarray, shape (n,)
        PIT values clipped to (epsilon, 1-epsilon).
    """
    dist = tfd.MixtureSameFamily(
        tfd.Categorical(probs=tf.cast(alpha, tf.float32)),
        tfd.Laplace(loc=tf.cast(mu, tf.float32),
                    scale=tf.cast(sigma, tf.float32)),
    )
    pit = dist.cdf(tf.constant(y_true.reshape(-1), dtype=tf.float32)).numpy()
    return np.clip(pit, 1e-6, 1 - 1e-6)


def emd_accuracy(pit_values: np.ndarray, n_bins: int = 100) -> dict:
    """
    Earth Mover's Distance accuracy following Wick et al. (2021).
    Distribution-agnostic — operates on PIT values regardless of source.
    """
    uniform_samples = np.linspace(0, 1, len(pit_values))
    emd = wasserstein_distance(np.sort(pit_values), uniform_samples)
    accuracy = 1 - 2 * emd
    return {"emd": float(emd), "accuracy": float(accuracy)}


def compute_nll(
    alpha: np.ndarray, mu: np.ndarray, sigma: np.ndarray, y_true: np.ndarray,
) -> float:
    """Negative log-likelihood under the Laplace mixture predictive."""
    dist = tfd.MixtureSameFamily(
        tfd.Categorical(probs=tf.cast(alpha, tf.float32)),
        tfd.Laplace(loc=tf.cast(mu, tf.float32),
                    scale=tf.cast(sigma, tf.float32)),
    )
    nll = -tf.reduce_mean(dist.log_prob(tf.constant(y_true.reshape(-1), tf.float32)))
    return float(nll.numpy())


def compute_mse(predicted_mean: np.ndarray, y_true: np.ndarray) -> float:
    """Mean squared error between predicted mean and observed."""
    return float(np.mean((predicted_mean - y_true) ** 2))


def mixture_variance_laplace(
    alpha: np.ndarray, mu: np.ndarray, scale: np.ndarray,
) -> np.ndarray:
    """
    Variance of a Laplace mixture, row-wise.

    For a Laplace component k with (mu_k, b_k):
        Var(Y_k) = 2 * b_k^2
        E[Y_k^2] = mu_k^2 + 2*b_k^2

    For a mixture with weights alpha_k:
        Var(Y) = sum_k alpha_k * (2 b_k^2 + mu_k^2) - (sum_k alpha_k mu_k)^2
    """
    mean_mix = np.sum(alpha * mu, axis=1)
    second_moment = np.sum(alpha * (2.0 * scale ** 2 + mu ** 2), axis=1)
    return second_moment - mean_mix ** 2


def mixture_mean_laplace(
    alpha: np.ndarray, mu: np.ndarray,
) -> np.ndarray:
    """Mixture mean: sum_k alpha_k * mu_k.  Same as Gaussian (location = mean)."""
    return np.sum(alpha * mu, axis=1)


def mixture_cdf_laplace(
    alpha: np.ndarray, mu: np.ndarray, scale: np.ndarray,
    y: np.ndarray | float,
) -> np.ndarray:
    """
    CDF of a Laplace mixture evaluated at y.

    Laplace CDF at component k:
        F_k(y) = 0.5 + 0.5 * sign(y - mu_k) * (1 - exp(-|y - mu_k|/b_k))

    Mixture CDF: F(y) = sum_k alpha_k * F_k(y).

    Parameters
    ----------
    alpha, mu, scale : np.ndarray, shape (n, K)
    y : np.ndarray of shape (n,) or scalar
        If array, evaluated elementwise per row.
    """
    y = np.atleast_1d(np.asarray(y, dtype=float))
    if y.ndim == 1:
        y = y[:, None]  # (n, 1) for broadcasting against (n, K)
    z = (y - mu) / np.maximum(scale, 1e-12)
    # F_k(y): for z >= 0, = 1 - 0.5 * exp(-z);  for z < 0, = 0.5 * exp(z)
    F_k = np.where(z >= 0, 1.0 - 0.5 * np.exp(-z), 0.5 * np.exp(z))
    return np.sum(alpha * F_k, axis=1)


def mixture_survival_laplace(
    alpha: np.ndarray, mu: np.ndarray, scale: np.ndarray,
    y: np.ndarray | float,
) -> np.ndarray:
    """Survival function: 1 - F(y).  Used for exceedance probabilities."""
    return 1.0 - mixture_cdf_laplace(alpha, mu, scale, y)
