"""
Unified density-quality evaluation across Gaussian and Laplace-mixture
predictive densities.

For each forecaster we compute:
  - NLL  (negative log-likelihood)        :  lower is better
  - CRPS (continuous ranked prob. score)  :  lower is better
  - MSE  (of the predictive mean)         :  lower is better
  - PIT  values                           :  should be Uniform(0,1)
  - Coverage at alpha quantiles           :  (1 - alpha) nominal
  - Mean width of the (1-alpha) PI        :  smaller better if calibrated

Input: dataclass `PredictiveDensity` from sahel_signals.models._base_forecaster.
    kind = "gaussian"        -> mu, sigma (shape (n,))
    kind = "mixture_laplace" -> alpha, mu, sigma (shape (n, K))
                                (MDN output; sigma = Laplace scale b)

References
----------
Gneiting, T. & Raftery, A.E. (2007). Strictly Proper Scoring Rules,
  Prediction, and Estimation. JASA 102(477), Sec. 4.
Gneiting, T., Balabdaoui, F. & Raftery, A.E. (2007). Probabilistic
  forecasts, calibration and sharpness. JRSS-B 69(2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from sahel_signals.models._base_forecaster import PredictiveDensity


EPS = 1e-8


# ---------------------------------------------------------------------
# Gaussian density metrics (closed form)
# ---------------------------------------------------------------------

def _gaussian_nll(mu, sigma, y):
    sigma = np.clip(sigma, EPS, None)
    z = (y - mu) / sigma
    return np.log(sigma) + 0.5 * z ** 2 + 0.5 * np.log(2.0 * np.pi)


def _gaussian_crps(mu, sigma, y):
    """Closed-form CRPS for N(mu, sigma).  Gneiting-Raftery 2007 Eq. 20."""
    sigma = np.clip(sigma, EPS, None)
    z = (y - mu) / sigma
    pdf = norm.pdf(z)
    cdf = norm.cdf(z)
    return sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi))


def _gaussian_pit(mu, sigma, y):
    sigma = np.clip(sigma, EPS, None)
    return norm.cdf((y - mu) / sigma)


def _gaussian_quantile(mu, sigma, p):
    return mu + sigma * norm.ppf(p)


# ---------------------------------------------------------------------
# Laplace-mixture density metrics
# ---------------------------------------------------------------------

def _laplace_mixture_pdf(y, alpha, mu, b):
    """f_mix(y) for Laplace mixture; shapes (n,), (n,K), (n,K), (n,K)."""
    y = np.asarray(y).reshape(-1, 1)    # (n, 1)
    b = np.clip(b, EPS, None)
    # Laplace pdf(y; mu_k, b_k) = (1/(2 b_k)) * exp(-|y - mu_k|/b_k)
    log_pdf_k = -np.log(2.0 * b) - np.abs(y - mu) / b
    # mixture pdf
    f_mix = np.sum(alpha * np.exp(log_pdf_k), axis=1)
    return np.clip(f_mix, EPS, None)


def _laplace_mixture_nll(alpha, mu, b, y):
    return -np.log(_laplace_mixture_pdf(y, alpha, mu, b))


def _laplace_cdf(y, mu, b):
    """Laplace(mu, b) CDF elementwise."""
    b = np.clip(b, EPS, None)
    z = (y - mu) / b
    return 0.5 + 0.5 * np.sign(z) * (1.0 - np.exp(-np.abs(z)))


def _laplace_mixture_cdf(y, alpha, mu, b):
    """Mixture CDF F_mix(y) at y."""
    y = np.asarray(y).reshape(-1, 1)
    return np.sum(alpha * _laplace_cdf(y, mu, b), axis=1)


def _laplace_mixture_pit(alpha, mu, b, y):
    return _laplace_mixture_cdf(y, alpha, mu, b)


def _laplace_mixture_quantile(alpha, mu, b, p: float,
                                n_grid: int = 4001) -> np.ndarray:
    """Vectorised numerical inverse CDF for a Laplace mixture at
    quantile level p, row-wise.  Returns shape (n,).

    Grid-search on a range covering the mixture's effective support.
    Sufficient for the small p values (0.05..0.95) we need for coverage
    diagnostics; not intended for extreme-tail precision.
    """
    n, K = mu.shape
    # Build a per-row grid covering each row's mixture support
    # (roughly mu_max +/- 10 * b_max)
    mu_min = mu.min(axis=1) - 10.0 * b.max(axis=1)
    mu_max = mu.max(axis=1) + 10.0 * b.max(axis=1)
    # Use a shared relative grid, scaled per row
    grid_std = np.linspace(0.0, 1.0, n_grid)           # (n_grid,)
    grid = mu_min[:, None] + (mu_max - mu_min)[:, None] * grid_std
    # Evaluate mixture CDF at each grid point per row
    # cdf shape (n, n_grid)
    #   -> expand, compute Laplace CDF per component per grid point
    cdf = np.zeros_like(grid)
    for k in range(K):
        mu_k = mu[:, k, None]
        b_k  = np.clip(b[:, k, None], EPS, None)
        z = (grid - mu_k) / b_k
        cdf += alpha[:, k, None] * (
            0.5 + 0.5 * np.sign(z) * (1.0 - np.exp(-np.abs(z)))
        )
    # For each row, find smallest grid point where cdf >= p
    idx = np.argmax(cdf >= p, axis=1)
    # If p is never reached (cdf < p everywhere), take the last grid point
    maxed_out = (cdf[np.arange(n), idx] < p)
    idx = np.where(maxed_out, n_grid - 1, idx)
    return grid[np.arange(n), idx]


def _laplace_mixture_crps_mc(alpha, mu, b, y,
                                n_samples: int = 1000,
                                seed: int = 1) -> np.ndarray:
    """MC estimate of CRPS for Laplace mixture:
        CRPS(F, y) = E|X - y| - 0.5 * E|X - X'|
    where X, X' are iid draws from F (Gneiting-Raftery 2007 Eq. 17).
    """
    rng = np.random.default_rng(seed)
    n, K = alpha.shape
    # Sample components
    cum = np.cumsum(alpha, axis=1)
    u1 = rng.random((n, n_samples))
    u2 = rng.random((n, n_samples))
    k1 = np.empty((n, n_samples), dtype=np.int64)
    k2 = np.empty((n, n_samples), dtype=np.int64)
    for i in range(n):
        k1[i] = np.clip(np.searchsorted(cum[i], u1[i], side="right"),
                         0, K - 1)
        k2[i] = np.clip(np.searchsorted(cum[i], u2[i], side="right"),
                         0, K - 1)
    row_idx = np.arange(n)[:, None]
    mu1 = mu[row_idx, k1]; b1 = b[row_idx, k1]
    mu2 = mu[row_idx, k2]; b2 = b[row_idx, k2]
    X = rng.laplace(loc=mu1, scale=np.clip(b1, EPS, None))
    Xp = rng.laplace(loc=mu2, scale=np.clip(b2, EPS, None))
    y_col = np.asarray(y).reshape(-1, 1)
    term1 = np.mean(np.abs(X - y_col), axis=1)
    term2 = 0.5 * np.mean(np.abs(X - Xp), axis=1)
    return term1 - term2


# ---------------------------------------------------------------------
# Unified evaluator
# ---------------------------------------------------------------------

@dataclass
class DensityEvaluation:
    model_name: str
    n: int
    NLL: float
    CRPS: float
    MSE: float
    PIT: np.ndarray
    coverage: dict           # {alpha: observed coverage}
    mean_width: dict         # {alpha: mean width of central PI}


def evaluate_density(
    pred: PredictiveDensity,
    y_true: np.ndarray,
    model_name: str,
    alphas: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95),
    n_crps_samples: int = 600,
    seed: int = 1,
) -> DensityEvaluation:
    """Compute NLL, CRPS, MSE, PIT, coverage, mean PI width for a
    predictive density, given realised y_true.
    """
    y = np.asarray(y_true, dtype=float)
    n = len(y)

    if pred.kind == "gaussian":
        mu = pred.mu.astype(float)
        sigma = np.clip(pred.sigma.astype(float), EPS, None)
        nll = float(np.mean(_gaussian_nll(mu, sigma, y)))
        crps = float(np.mean(_gaussian_crps(mu, sigma, y)))
        pit = _gaussian_pit(mu, sigma, y)
        mean_pred = mu
        coverage = {}
        mean_width = {}
        for a in alphas:
            lo_p = (1.0 - a) / 2.0
            hi_p = 1.0 - lo_p
            lo = _gaussian_quantile(mu, sigma, lo_p)
            hi = _gaussian_quantile(mu, sigma, hi_p)
            coverage[a] = float(np.mean((y >= lo) & (y <= hi)))
            mean_width[a] = float(np.mean(hi - lo))

    elif pred.kind in ("mixture_laplace", "mixture_gaussian"):
        # Our MDN uses Laplace components (sigma = Laplace scale b)
        alpha = pred.alpha.astype(float)
        mu = pred.mu.astype(float)
        b = np.clip(pred.sigma.astype(float), EPS, None)
        nll = float(np.mean(_laplace_mixture_nll(alpha, mu, b, y)))
        crps_vals = _laplace_mixture_crps_mc(
            alpha, mu, b, y, n_samples=n_crps_samples, seed=seed,
        )
        crps = float(np.mean(crps_vals))
        pit = _laplace_mixture_pit(alpha, mu, b, y)
        mean_pred = np.sum(alpha * mu, axis=1)
        coverage = {}
        mean_width = {}
        for a in alphas:
            lo_p = (1.0 - a) / 2.0
            hi_p = 1.0 - lo_p
            lo = _laplace_mixture_quantile(alpha, mu, b, lo_p)
            hi = _laplace_mixture_quantile(alpha, mu, b, hi_p)
            coverage[a] = float(np.mean((y >= lo) & (y <= hi)))
            mean_width[a] = float(np.mean(hi - lo))
    else:
        raise ValueError(f"Unknown density kind: {pred.kind}")

    mse = float(np.mean((mean_pred - y) ** 2))
    return DensityEvaluation(
        model_name=model_name, n=n,
        NLL=nll, CRPS=crps, MSE=mse, PIT=pit,
        coverage=coverage, mean_width=mean_width,
    )
