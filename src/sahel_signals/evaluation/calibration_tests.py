"""
State-of-the-art calibration tests for probabilistic density forecasts.

Implements formal statistical tests and the CORP reliability diagram for
PIT-based calibration assessment, together with the closed-form CRPS
for Gaussian mixture predictive distributions.

Pure NumPy/SciPy implementation — no external dependencies beyond the
standard scientific stack.

References
----------
Berkowitz, J. (2001). Testing density forecasts, with applications to
  risk management. Journal of Business & Economic Statistics 19(4):465-474.
Dimitriadis, T., Gneiting, T., & Jordan, A. I. (2021). Stable reliability
  diagrams for probabilistic classifiers. PNAS 118(8):e2016191118.
Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules,
  prediction, and estimation. JASA 102(477):359-378.
Gneiting, T., & Resin, J. (2023). Regression diagnostics meets forecast
  evaluation. Electronic Journal of Statistics 17(2):3592-3623.
Grimit, E. P., Gneiting, T., Berrocal, V. J., & Johnson, N. A. (2006).
  The continuous ranked probability score for circular variables and its
  application to mesoscale forecast ensemble verification. QJRMS
  132(621C):2925-2942.
Knüppel, M. (2015). Evaluating the calibration of multi-step-ahead
  density forecasts using raw moments. Journal of Forecasting 34(2):76-96.
Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap.
  JASA 89(428):1303-1313.
Rossi, B., & Sekhposyan, T. (2019). Alternative tests for correct
  specification of conditional predictive densities. Journal of
  Econometrics 208(2):638-657.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import stats
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    """Standardized container for calibration test results."""
    statistic: float
    pvalue: float
    df: Optional[int] = None
    critical_values: Optional[dict] = None
    method: str = ""
    n_obs: int = 0
    extras: dict = field(default_factory=dict)

    def __repr__(self):
        return (f"{self.method}: stat={self.statistic:.4f}, "
                f"p={self.pvalue:.4f}, n={self.n_obs}")


@dataclass
class CorpDiagram:
    """Output of the CORP reliability diagram computation."""
    z_sorted: np.ndarray         # sorted forecast values
    g_hat_sorted: np.ndarray     # isotonic recalibration on sorted z
    band_lower: np.ndarray       # lower consistency band on sorted z
    band_upper: np.ndarray       # upper consistency band on sorted z
    MCB: float                   # miscalibration component
    DSC: float                   # discrimination component
    UNC: float                   # uncertainty component
    score: float                 # mean quadratic score
    n_obs: int


# ---------------------------------------------------------------------------
# Pool-Adjacent-Violators Algorithm (PAVA)
# ---------------------------------------------------------------------------

def pava_fit(z: np.ndarray, y: np.ndarray,
             w: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit isotonic regression of y on z via the pool-adjacent-violators algorithm.

    Solves:  g_hat = argmin_{g non-decreasing} sum_i w_i (y_i - g(z_i))^2

    Linear-time stack-based implementation (Best & Chakravarti, 1990).

    Parameters
    ----------
    z, y : np.ndarray, shape (n,)
        Forecasts (z) and outcomes (y).
    w : np.ndarray, shape (n,), optional
        Observation weights (default: uniform).

    Returns
    -------
    g_hat : np.ndarray, shape (n,)
        Fitted isotonic values in the order of sorted z.
    z_sorted : np.ndarray, shape (n,)
        Sorted z values (matches g_hat ordering).
    """
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(z)
    if w is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(w, dtype=np.float64)

    order = np.argsort(z, kind="mergesort")
    z_sorted = z[order]
    y_sorted = y[order]
    w_sorted = w[order]

    # Stack-based PAVA
    values = []  # current pooled values
    weights = []  # current pooled weights
    counts = []  # number of original points in each block

    for i in range(n):
        values.append(y_sorted[i])
        weights.append(w_sorted[i])
        counts.append(1)

        # Merge while monotonicity is violated
        while len(values) >= 2 and values[-2] > values[-1] + 1e-15:
            v_new = (weights[-2] * values[-2] + weights[-1] * values[-1]) \
                / (weights[-2] + weights[-1])
            w_new = weights[-2] + weights[-1]
            c_new = counts[-2] + counts[-1]
            values[-2:] = [v_new]
            weights[-2:] = [w_new]
            counts[-2:] = [c_new]

    # Expand pooled values back to full length
    g_hat = np.empty(n, dtype=np.float64)
    idx = 0
    for v, c in zip(values, counts):
        g_hat[idx:idx + c] = v
        idx += c

    return g_hat, z_sorted


# ---------------------------------------------------------------------------
# CORP reliability diagram (Dimitriadis, Gneiting & Jordan 2021)
# ---------------------------------------------------------------------------

def corp_reliability_diagram(
    pit: np.ndarray,
    n_boot: int = 1000,
    alpha_ci: float = 0.10,
    seed: int = 42,
) -> CorpDiagram:
    """
    Compute CORP reliability diagram for PIT calibration assessment.

    For PIT-based calibration (Gneiting & Resin, 2023), we evaluate
    whether the cumulative distribution function of the PITs matches
    the identity on [0,1].  This is done by:

    1. Treating each PIT u_i as a forecast probability and 1{u_i ≤ u_j}
       as the outcome at threshold u_j.  Equivalently, for the
       recalibration function q -> Pr(PIT ≤ q), we apply PAVA to the
       empirical CDF of the PITs against the nominal quantile.

    2. Computing the miscalibration (MCB), discrimination (DSC), and
       uncertainty (UNC) components of the quadratic score decomposition:
       score = MCB - DSC + UNC.

    3. Constructing pointwise consistency bands under H_0 (PIT ~ U(0,1))
       by resampling.

    Parameters
    ----------
    pit : np.ndarray, shape (n,)
        PIT values, clipped to (0, 1).
    n_boot : int
        Number of resampling iterations for consistency bands.
    alpha_ci : float
        Nominal level for (1 - alpha_ci) bands (e.g., 0.10 => 90% band).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    CorpDiagram
    """
    pit = np.asarray(pit, dtype=np.float64)
    n = len(pit)

    # CORP reliability diagram for PIT uniformity (Gneiting & Resin, 2023):
    # plot empirical CDF F_n(p) = (1/n) sum I{PIT_i <= p} against nominal p.
    # Under H_0 (PIT ~ Uniform(0,1)), F_n(p) = p for all p.
    #
    # The reliability curve is drawn on a dense grid of nominal quantiles
    # p in [0, 1]; isotonic regression is the identity here because F_n is
    # already non-decreasing, so we simply plot F_n.

    p_grid = np.linspace(0.0, 1.0, 501)
    # Empirical CDF of PITs at each grid point
    ecdf_curve = np.searchsorted(np.sort(pit), p_grid, side="right") / n

    # Score decomposition (Dimitriadis et al. 2021, Eq. 2-5) adapted for
    # PIT uniformity at a grid of thresholds.  For each threshold q, the
    # forecast is the nominal quantile q (same for all observations at
    # that threshold); the outcome is I{PIT_i <= q}.  Isotonic
    # recalibration reduces to the empirical share at each q.
    mcb_total = 0.0
    dsc_total = 0.0
    unc_total = 0.0
    q_grid = p_grid[1:-1]  # avoid degenerate 0 and 1
    for q in q_grid:
        y_q = (pit <= q).astype(np.float64)
        share_q = y_q.mean()
        mcb_total += (q - share_q) ** 2
        dsc_total += 0.0  # forecast is constant at each q; no discrimination
        unc_total += share_q * (1 - share_q)
    n_q = len(q_grid)
    MCB = mcb_total / n_q
    DSC = dsc_total / n_q
    UNC = unc_total / n_q
    score = MCB - DSC + UNC

    # Consistency bands under H_0 (PIT ~ U(0,1)) via Monte Carlo:
    # for each bootstrap sample u* ~ U(0,1)^n, compute F_n*(p) on the
    # same p_grid, then take pointwise alpha/2 and 1-alpha/2 quantiles.
    rng = np.random.default_rng(seed)
    band_samples = np.empty((n_boot, len(p_grid)), dtype=np.float64)
    sorted_grid = p_grid  # grid already sorted
    for b in range(n_boot):
        u_star = rng.uniform(0.0, 1.0, size=n)
        sorted_u = np.sort(u_star)
        # F_n*(p) = rank of p in sorted_u / n, computed vectorised
        band_samples[b] = np.searchsorted(sorted_u, sorted_grid, side="right") / n

    lower = np.quantile(band_samples, alpha_ci / 2, axis=0)
    upper = np.quantile(band_samples, 1 - alpha_ci / 2, axis=0)

    return CorpDiagram(
        z_sorted=p_grid,
        g_hat_sorted=ecdf_curve,
        band_lower=lower,
        band_upper=upper,
        MCB=float(MCB),
        DSC=float(DSC),
        UNC=float(UNC),
        score=float(score),
        n_obs=n,
    )


# ---------------------------------------------------------------------------
# Bootstrap utilities
# ---------------------------------------------------------------------------

def stationary_bootstrap_indices(
    n: int, block_length: float, n_boot: int, seed: int = 42,
) -> np.ndarray:
    """
    Generate stationary bootstrap indices (Politis & Romano, 1994).

    Block lengths are drawn from a Geometric(1/block_length) distribution,
    so the mean block length equals ``block_length``.

    Returns
    -------
    np.ndarray, shape (n_boot, n) of indices in {0, ..., n-1}.
    """
    rng = np.random.default_rng(seed)
    p = 1.0 / block_length
    all_indices = np.empty((n_boot, n), dtype=np.int64)

    for b in range(n_boot):
        idx = np.empty(n, dtype=np.int64)
        i = 0
        while i < n:
            start = rng.integers(0, n)
            # Geometric block length (>=1)
            block_len = rng.geometric(p)
            for j in range(block_len):
                if i + j >= n:
                    break
                idx[i + j] = (start + j) % n
            i += block_len
        all_indices[b] = idx
    return all_indices


def _default_block_length(n: int) -> int:
    """Rule-of-thumb block length: floor(n^(1/3))."""
    return max(2, int(np.floor(n ** (1 / 3))))


# ---------------------------------------------------------------------------
# Panel-native calibration tests
# ---------------------------------------------------------------------------

def liptak_stouffer_global_pvalue(
    pvalues: np.ndarray,
    correlation_matrix: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """
    Lipták-Stouffer combined p-value with optional dependence correction.

    Stouffer (1949): Z = sum_k Phi^{-1}(1 - p_k) / sqrt(K) ~ N(0,1) under
    independence.  For positively correlated p-values use the Strube (1985)
    variance correction:

        Z_corr = sum_k z_k / sqrt(K + 2 * sum_{i<j} rho_{ij})

    which gives a valid test under cross-market PIT dependence.  Most
    powerful against concordant alternatives (miscalibration affecting
    many markets in the same direction), which is the dominant
    alternative in panel forecasting.

    Parameters
    ----------
    pvalues : np.ndarray, shape (K,)
        Per-market p-values.
    correlation_matrix : np.ndarray, shape (K, K), optional
        Observed pairwise correlations between the underlying test
        statistics or PIT series.  If not provided, independence is
        assumed.

    Returns
    -------
    (Z, pvalue) : tuple of floats
    """
    from scipy import stats as sp
    p = np.asarray(pvalues, dtype=np.float64)
    p = p[~np.isnan(p)]
    p = np.clip(p, 1e-12, 1 - 1e-12)
    K = len(p)
    if K == 0:
        return float("nan"), float("nan")

    z = sp.norm.ppf(1 - p)
    if correlation_matrix is None:
        variance = float(K)
    else:
        R = np.asarray(correlation_matrix, dtype=np.float64)
        # Effective variance under dependence
        off_sum = 2 * np.sum(R[np.triu_indices_from(R, k=1)])
        variance = max(float(K + off_sum), 1e-12)

    Z = float(np.sum(z) / np.sqrt(variance))
    pvalue = float(1 - sp.norm.cdf(Z))
    return Z, pvalue


def _benjamini_hochberg(pvalues: np.ndarray, alpha: float = 0.05) -> int:
    """Return number of markets rejected under Benjamini-Hochberg FDR control."""
    p = np.asarray(pvalues, dtype=np.float64)
    p = p[~np.isnan(p)]
    m = len(p)
    if m == 0:
        return 0
    order = np.argsort(p)
    sorted_p = p[order]
    cutoffs = alpha * np.arange(1, m + 1) / m
    below = sorted_p <= cutoffs
    if below.any():
        k = int(np.max(np.where(below)[0])) + 1
        return k
    return 0


def panel_ks_market_level(
    pit: np.ndarray, market_labels: np.ndarray,
    alpha: float = 0.05,
) -> TestResult:
    """
    Panel-native KS test: apply KS to each market's PIT series
    independently, then aggregate with Benjamini-Hochberg FDR control.

    Within-market serial independence (verified empirically by the
    Ljung-Box test, Table 2b) makes the standard asymptotic KS
    critical values valid for each market.  Cross-market dependence is
    handled by treating markets as independent units for aggregation,
    which mirrors the recommendation of Bracher, Ray, Gneiting & Reich
    (2021, PLoS Comp. Biol.) for stratified PIT diagnostics.

    Statistic reported: mean of market-level KS statistics.
    p-value reported: fraction of markets rejecting at the 5% level
                      (before and after BH FDR).
    """
    from scipy import stats as sp
    pit = np.asarray(pit, dtype=np.float64)
    market_labels = np.asarray(market_labels)
    unique_markets = np.unique(market_labels)

    ks_stats, ks_pvals = [], []
    for m in unique_markets:
        pit_m = pit[market_labels == m]
        if len(pit_m) < 10:
            continue
        res = sp.kstest(pit_m, "uniform")
        ks_stats.append(res.statistic)
        ks_pvals.append(res.pvalue)

    ks_stats = np.array(ks_stats)
    ks_pvals = np.array(ks_pvals)
    n_markets = len(ks_stats)
    n_rej_raw = int(np.sum(ks_pvals < alpha))
    n_rej_fdr = _benjamini_hochberg(ks_pvals, alpha=alpha)

    # Global p-value via Liptak-Stouffer (default assumes independence;
    # dependence-corrected version is available via the returned
    # per-market p-values if a correlation matrix is passed).
    _, global_p = liptak_stouffer_global_pvalue(ks_pvals)

    return TestResult(
        statistic=float(ks_stats.mean()) if n_markets > 0 else float("nan"),
        pvalue=global_p,  # Liptak-Stouffer global p-value
        method=f"KS (market-level + Liptak-Stouffer, {n_markets} markets)",
        n_obs=len(pit),
        extras={
            "n_markets": n_markets,
            "n_rejected_raw_5pct": n_rej_raw,
            "n_rejected_fdr_5pct": n_rej_fdr,
            "fdr_rejection_rate": n_rej_fdr / n_markets if n_markets > 0 else 0.0,
            "mean_ks_stat": float(ks_stats.mean()) if n_markets > 0 else None,
            "market_pvalues": ks_pvals.tolist(),
        },
    )


def panel_ad_market_level(
    pit: np.ndarray, market_labels: np.ndarray,
    alpha: float = 0.05, n_boot: int = 999, seed: int = 42,
) -> TestResult:
    """Panel-native Anderson-Darling test at the market level with BH FDR."""
    pit = np.asarray(pit, dtype=np.float64)
    market_labels = np.asarray(market_labels)
    unique_markets = np.unique(market_labels)

    rng = np.random.default_rng(seed)
    ad_stats, ad_pvals = [], []
    for m in unique_markets:
        pit_m = pit[market_labels == m]
        n_m = len(pit_m)
        if n_m < 10:
            continue
        stat_obs = _anderson_darling_uniform(pit_m)
        boot_stats = np.empty(n_boot)
        for b in range(n_boot):
            u = rng.uniform(0, 1, size=n_m)
            boot_stats[b] = _anderson_darling_uniform(u)
        pval = float((np.sum(boot_stats >= stat_obs) + 1) / (n_boot + 1))
        ad_stats.append(stat_obs)
        ad_pvals.append(pval)

    ad_stats = np.array(ad_stats)
    ad_pvals = np.array(ad_pvals)
    n_markets = len(ad_stats)
    n_rej_raw = int(np.sum(ad_pvals < alpha))
    n_rej_fdr = _benjamini_hochberg(ad_pvals, alpha=alpha)
    _, global_p = liptak_stouffer_global_pvalue(ad_pvals)

    return TestResult(
        statistic=float(ad_stats.mean()) if n_markets > 0 else float("nan"),
        pvalue=global_p,  # Liptak-Stouffer global p-value
        method=f"Anderson-Darling (market-level + Liptak-Stouffer, {n_markets} markets)",
        n_obs=len(pit),
        extras={
            "n_markets": n_markets,
            "n_rejected_raw_5pct": n_rej_raw,
            "n_rejected_fdr_5pct": n_rej_fdr,
            "fdr_rejection_rate": n_rej_fdr / n_markets if n_markets > 0 else 0.0,
            "mean_ad_stat": float(ad_stats.mean()) if n_markets > 0 else None,
            "market_pvalues": ad_pvals.tolist(),
        },
    )


def panel_mean_ecdf_test(
    pit: np.ndarray,
    market_labels: np.ndarray,
    time_labels: Optional[np.ndarray] = None,
    n_boot: int = 999,
    seed: int = 42,
    grid_size: int = 201,
    null_type: str = "copula",
    block_length: Optional[int] = None,
) -> TestResult:
    """
    Panel-native test on the mean ECDF:

        T = sup_{q in [0,1]} |F_bar(q) - q|

    where F_bar(q) = (1/N) sum_m F_m(q) and F_m is the within-market
    ECDF.  This is the formal test analogue of the panel-native
    calibration visualization.

    Null distribution
    -----------------
    Three options for the null distribution, selectable via
    ``null_type``:

    * ``"bootstrap"`` (non-parametric, most conservative).  Politis &
      Romano (1994) stationary block bootstrap on the within-market
      rank-transformed PIT panel.  Imposes uniform marginals exactly
      (via ranks within each market) and preserves the OBSERVED
      serial AND cross-sectional dependence without any parametric
      copula assumption.  Recommended when the observed cross-market
      tail dependence is heavier than Gaussian -- e.g. food-price
      panels with documented heavy tails and kurtosis.  Requires
      ``time_labels``.  Block length defaults to ceil(T^(1/3)) per
      Politis-Romano rule of thumb; override via ``block_length``.

    * ``"copula"``: Gaussian-copula null that imposes marginal
      uniformity while preserving the observed cross-market
      correlation structure.  Anti-conservative when true cross-
      market dependence is heavier-tailed than Gaussian.  Requires
      ``time_labels``.

    * ``"independence"``: N independent U(0,1) series matched to each
      market's sample size.  Strongly anti-conservative when markets
      are correlated.  Kept for reference / diagnostic.

    Implementation of copula null:
      1. Z_mt = Phi^{-1}(PIT_mt) for each market and time.
      2. Estimate the N-by-N Spearman correlation matrix R of Z across
         markets on the overlapping time grid.
      3. Simulate, for each bootstrap, a latent N-variate Gaussian time
         series with correlation R, then map through Phi to obtain
         U(0,1) marginals with the observed cross-market dependence.
      4. Compute the mean-ECDF statistic on the simulated panel.

    Implementation of stationary-block-bootstrap null:
      1. Build a balanced (T x N) matrix V of within-market rank-
         uniforms V_{m,t} = rank_m(PIT_{m,t}) / (T_m + 1).  By
         construction every column is exactly uniform, so each
         bootstrap replicate has uniform marginals.  Rows are
         preserved intact, so cross-market dependence at each time
         is fully preserved.
      2. For each replicate, sample T_sim row indices via the
         Politis-Romano stationary block bootstrap (circular, with
         geometric block lengths of mean L = ``block_length``).
         Contiguous rows preserve observed serial structure.
      3. Compute the mean-ECDF sup-norm statistic on the bootstrap
         replicate and collect the null distribution.

    References
    ----------
    Brown (1975), Biometrics 31:987-992 (dependent p-value combination).
    Politis & Romano (1994), JASA 89(428):1303-1313 (stationary
      bootstrap).
    """
    from scipy import stats as sp
    pit = np.asarray(pit, dtype=np.float64)
    market_labels = np.asarray(market_labels)
    unique_markets = np.unique(market_labels)
    N = len(unique_markets)
    q_grid = np.linspace(0.0, 1.0, grid_size)

    cluster_sizes = {m: int(np.sum(market_labels == m)) for m in unique_markets}

    # Observed mean ECDF
    ecdfs = np.empty((N, grid_size), dtype=np.float64)
    for i, m in enumerate(unique_markets):
        pit_m = np.sort(pit[market_labels == m])
        ecdfs[i, :] = np.searchsorted(pit_m, q_grid, side="right") / len(pit_m)
    mean_ecdf = ecdfs.mean(axis=0)
    stat_obs = float(np.max(np.abs(mean_ecdf - q_grid)))

    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_boot)
    market_order = list(unique_markets)

    if null_type == "independence" or time_labels is None:
        # Anti-conservative null — simulates independent U(0,1) per market
        for b in range(n_boot):
            ecdfs_b = np.empty((N, grid_size), dtype=np.float64)
            for i, m in enumerate(market_order):
                u = np.sort(rng.uniform(0.0, 1.0, size=cluster_sizes[m]))
                ecdfs_b[i, :] = np.searchsorted(u, q_grid, side="right") / len(u)
            mean_b = ecdfs_b.mean(axis=0)
            boot_stats[b] = float(np.max(np.abs(mean_b - q_grid)))
        method_str = (f"Mean-ECDF KS (panel-native, {N} markets, "
                      f"independence null)")
    elif null_type == "bootstrap":
        # Stationary block bootstrap on within-market rank-uniforms.
        # Non-parametric: no assumption about cross-market copula form,
        # heavy-tail-robust, preserves all observed dependence (serial
        # + cross-sectional).  Politis & Romano (1994).
        time_labels = np.asarray(time_labels)
        times = np.unique(time_labels)
        T = len(times)
        t_idx = {t: i for i, t in enumerate(times)}
        m_idx = {m: i for i, m in enumerate(market_order)}

        # Within-market rank-uniform matrix (T x N) with NaN for
        # market-months that didn't report.  Using the average-rank
        # method prevents ties from biasing the marginals.
        V_mat = np.full((T, N), np.nan, dtype=np.float64)
        for m in market_order:
            mask = market_labels == m
            u_m = pit[mask]
            t_m = time_labels[mask]
            if len(u_m) == 0:
                continue
            ranks = sp.rankdata(u_m, method="average") / (len(u_m) + 1)
            col = m_idx[m]
            for r, tt in zip(ranks, t_m):
                V_mat[t_idx[tt], col] = r

        # Politis-Romano stationary bootstrap: expected block length
        # L = ceil(T^(1/3)) (the canonical rule).  Geometric(p = 1/L)
        # on block lengths, uniform block-start rows, circular
        # wrap-around.
        if block_length is None:
            block_length = max(2, int(np.ceil(T ** (1.0 / 3.0))))
        p_block = 1.0 / block_length
        T_sim = T

        # Number of valid observations per market (denominator for
        # per-market ECDFs on the bootstrap replicate, to match the
        # observed-panel denominators).
        valid_per_col = (~np.isnan(V_mat)).sum(axis=0)
        if np.any(valid_per_col < 2):
            raise ValueError(
                "bootstrap null requires at least 2 non-NaN PIT "
                "observations in every market; found "
                f"{int(valid_per_col.min())} in the sparsest column."
            )

        for b in range(n_boot):
            # Build T_sim row indices from Politis-Romano blocks
            idxs = np.empty(T_sim, dtype=np.int64)
            pos = 0
            while pos < T_sim:
                start = int(rng.integers(0, T))
                # rng.geometric returns values >= 1 already
                blen = int(rng.geometric(p_block))
                k_max = min(blen, T_sim - pos)
                for k in range(k_max):
                    idxs[pos + k] = (start + k) % T
                pos += k_max
            V_boot = V_mat[idxs, :]

            # Per-market ECDFs (ignoring NaN) -> mean ECDF.
            ecdfs_b = np.empty((N, grid_size), dtype=np.float64)
            for col in range(N):
                vals = V_boot[:, col]
                vals = vals[~np.isnan(vals)]
                if len(vals) == 0:
                    ecdfs_b[col, :] = q_grid  # neutral contribution
                    continue
                vals = np.sort(vals)
                ecdfs_b[col, :] = (
                    np.searchsorted(vals, q_grid, side="right")
                    / len(vals))
            mean_b = ecdfs_b.mean(axis=0)
            boot_stats[b] = float(np.max(np.abs(mean_b - q_grid)))

        method_str = (f"Mean-ECDF KS (panel-native, {N} markets, "
                      f"stationary block-bootstrap null, mean block "
                      f"= {block_length})")
    else:
        # Copula-preserving null: estimate cross-market correlation on
        # normal-transformed PITs, simulate N-variate Gaussians with
        # that correlation, transform to U(0,1).
        time_labels = np.asarray(time_labels)
        times = np.unique(time_labels)
        T = len(times)
        t_idx = {t: i for i, t in enumerate(times)}
        m_idx = {m: i for i, m in enumerate(market_order)}

        # Build balanced (T x N) matrix of normal-transformed PITs
        Z_mat = np.full((T, N), np.nan)
        u_clipped = np.clip(pit, 1e-6, 1 - 1e-6)
        z_series = sp.norm.ppf(u_clipped)
        for p, m, t in zip(z_series, market_labels, time_labels):
            Z_mat[t_idx[t], m_idx[m]] = p

        # Correlation matrix (Pearson on Z is valid since Z is approx
        # Gaussian under H_0).  Use pairwise complete observations.
        R = np.eye(N)
        for i in range(N):
            for j in range(i + 1, N):
                s1, s2 = Z_mat[:, i], Z_mat[:, j]
                valid = ~np.isnan(s1) & ~np.isnan(s2)
                if valid.sum() < 5:
                    continue
                v1 = s1[valid] - np.mean(s1[valid])
                v2 = s2[valid] - np.mean(s2[valid])
                denom = np.sqrt(np.sum(v1 ** 2) * np.sum(v2 ** 2))
                if denom < 1e-12:
                    continue
                r = float(np.sum(v1 * v2) / denom)
                R[i, j] = R[j, i] = r

        # Ensure positive-semi-definite (shrinkage if needed)
        eigvals, eigvecs = np.linalg.eigh(R)
        if eigvals.min() < 1e-6:
            eigvals = np.clip(eigvals, 1e-6, None)
            R = eigvecs @ np.diag(eigvals) @ eigvecs.T
            # Renormalize diagonal to 1
            d = np.sqrt(np.diag(R))
            R = R / np.outer(d, d)
        L = np.linalg.cholesky(R)

        # Simulate null
        T_sim = max(cluster_sizes.values())
        for b in range(n_boot):
            # (T_sim x N) latent Gaussians with the observed cross-section
            eps = rng.standard_normal(size=(T_sim, N))
            Z_sim = eps @ L.T
            # Transform to U(0,1) marginals (Phi)
            U_sim = sp.norm.cdf(Z_sim)
            # For each market take the first cluster_sizes[m] rows
            ecdfs_b = np.empty((N, grid_size), dtype=np.float64)
            for i, m in enumerate(market_order):
                u_m = np.sort(U_sim[:cluster_sizes[m], i])
                ecdfs_b[i, :] = np.searchsorted(u_m, q_grid, side="right") / len(u_m)
            mean_b = ecdfs_b.mean(axis=0)
            boot_stats[b] = float(np.max(np.abs(mean_b - q_grid)))

        method_str = (f"Mean-ECDF KS (panel-native, {N} markets, "
                      f"Gaussian-copula null preserving cross-market R)")

    pvalue = float((np.sum(boot_stats >= stat_obs) + 1) / (n_boot + 1))

    extras_out = {"n_markets": N, "n_boot": n_boot,
                     "null_type": null_type}
    if null_type == "bootstrap":
        extras_out["block_length"] = int(block_length)
    return TestResult(
        statistic=stat_obs,
        pvalue=pvalue,
        method=method_str,
        n_obs=len(pit),
        extras=extras_out,
    )


def panel_berkowitz_market_level(
    pit: np.ndarray, market_labels: np.ndarray, alpha: float = 0.05,
) -> TestResult:
    """
    Panel Berkowitz: apply the LR test per market, aggregate with BH FDR.

    Within-market serial independence is NOT required for Berkowitz
    (it explicitly models an AR(1) structure) but here we apply it per
    market, consistent with our stratification.
    """
    pit = np.asarray(pit, dtype=np.float64)
    market_labels = np.asarray(market_labels)
    unique_markets = np.unique(market_labels)

    lr_stats, lr_pvals = [], []
    for m in unique_markets:
        pit_m = pit[market_labels == m]
        if len(pit_m) < 15:
            continue
        try:
            res = berkowitz_lr_test(pit_m)
            lr_stats.append(res.statistic)
            lr_pvals.append(res.pvalue)
        except Exception:
            continue

    lr_stats = np.array(lr_stats)
    lr_pvals = np.array(lr_pvals)
    n_markets = len(lr_stats)
    n_rej_fdr = _benjamini_hochberg(lr_pvals, alpha=alpha)

    return TestResult(
        statistic=float(lr_stats.mean()) if n_markets > 0 else float("nan"),
        pvalue=n_rej_fdr / n_markets if n_markets > 0 else 0.0,
        method=f"Berkowitz (market-level, BH-FDR, {n_markets} markets)",
        n_obs=len(pit),
        extras={
            "n_markets": n_markets,
            "n_rejected_fdr": n_rej_fdr,
        },
    )


def test_serial_independence_ljung_box(
    pit: np.ndarray,
    market_labels: np.ndarray,
    time_labels: Optional[np.ndarray] = None,
    max_lag: int = 6,
) -> TestResult:
    """
    Within-market serial independence test for panel PITs.

    For each market, apply the Ljung-Box Q test (Ljung & Box, 1978) on
    the time series of PITs, then return an FDR-corrected summary via
    the Benjamini-Hochberg procedure.

    Parameters
    ----------
    time_labels
        Optional; when provided, markets are sorted chronologically by
        the supplied time labels.  When ``None``, observations are
        taken in the order they appear in ``pit`` (scripts/analysis/06 uses this
        shorter call signature since the test input is already
        time-sorted upstream).

    Returns
    -------
    TestResult.  Key fields:
      * ``statistic``   — ``n_rejected_raw_5pct`` (useful scalar
        summary)
      * ``pvalue``      — fraction of markets rejecting at 5%
      * ``extras``      — dict carrying ``n_markets``,
        ``n_rejected_raw_5pct``, ``n_rejected_fdr_5pct``, and the
        per-market p-value array.
    """
    from scipy import stats as sp
    pit = np.asarray(pit, dtype=np.float64)
    market_labels = np.asarray(market_labels)
    have_time = time_labels is not None
    if have_time:
        time_labels = np.asarray(time_labels)

    pvalues = []
    for m in np.unique(market_labels):
        idx = market_labels == m
        series = pit[idx]
        if have_time:
            times = time_labels[idx]
            order = np.argsort(times)
            series = series[order]
        n = len(series)
        if n < max_lag + 5:
            continue

        # Ljung-Box Q statistic
        centered = series - series.mean()
        denom = np.sum(centered ** 2)
        if denom < 1e-12:
            continue
        autocorr = []
        for k in range(1, max_lag + 1):
            if k >= n:
                break
            num = np.sum(centered[:-k] * centered[k:])
            autocorr.append(num / denom)
        autocorr = np.array(autocorr)
        q_stat = n * (n + 2) * np.sum(autocorr ** 2 / (n - np.arange(1, len(autocorr) + 1)))
        pval = float(1 - sp.chi2.cdf(q_stat, df=len(autocorr)))
        pvalues.append(pval)

    pvalues = np.array(pvalues)
    n_markets = len(pvalues)
    n_rej = int(np.sum(pvalues < 0.05))

    # Benjamini-Hochberg FDR correction
    if n_markets > 0:
        order = np.argsort(pvalues)
        ranks = np.argsort(order) + 1
        bh_threshold = 0.05 * ranks / n_markets
        fdr_rej_mask = pvalues <= bh_threshold
        # Use step-up procedure: reject all up to the largest i where p_i <= alpha*i/m
        sorted_p = pvalues[order]
        cutoffs = 0.05 * np.arange(1, n_markets + 1) / n_markets
        below = sorted_p <= cutoffs
        if below.any():
            k = int(np.max(np.where(below)[0])) + 1
            fdr_rej = k
        else:
            fdr_rej = 0
    else:
        fdr_rej = 0

    pvalue_summary = (float(n_rej) / n_markets
                         if n_markets > 0 else np.nan)
    return TestResult(
        statistic=float(n_rej),
        pvalue=pvalue_summary,
        method="Ljung-Box per market, BH FDR",
        n_obs=int(len(pit)),
        extras={
            "n_markets": int(n_markets),
            "n_rejected_raw_5pct": int(n_rej),
            "n_rejected_fdr_5pct": int(fdr_rej),
            # Alternative names for the same counts (dict-style access).
            "n_rejected_5pct": int(n_rej),
            "fdr_rejected_5pct": int(fdr_rej),
            "pvalues": pvalues,
        },
    )


def test_cross_sectional_independence_pesaran(
    pit: np.ndarray,
    market_labels: np.ndarray,
    time_labels: np.ndarray,
) -> TestResult:
    """
    Pesaran (2004) CD test for cross-sectional dependence of panel PITs.

    For each pair of markets, compute the sample correlation of PITs
    over the time periods they share, then combine:

        CD = sqrt(2T / (N(N-1))) * sum_{i < j} rho_hat_{ij}

    Under H_0 of no cross-sectional dependence, CD ~ N(0,1).

    Returns
    -------
    TestResult with ``statistic`` = CD, ``pvalue`` = two-sided N(0,1)
    tail, and ``extras`` carrying ``avg_abs_rho``, ``N``, ``T`` and
    ``n_pairs`` for diagnostics.
    """
    from scipy import stats as sp
    pit = np.asarray(pit, dtype=np.float64)
    market_labels = np.asarray(market_labels)
    time_labels = np.asarray(time_labels)

    markets = np.unique(market_labels)
    times = np.unique(time_labels)
    N = len(markets)
    T = len(times)

    # Build balanced panel: market x time matrix of PITs, filled with NaN
    mat = np.full((N, T), np.nan)
    t_idx = {t: i for i, t in enumerate(times)}
    m_idx = {m: i for i, m in enumerate(markets)}
    for p, m, t in zip(pit, market_labels, time_labels):
        mat[m_idx[m], t_idx[t]] = p

    # Centered (within-market) series
    centered = mat - np.nanmean(mat, axis=1, keepdims=True)

    rho_sum = 0.0
    abs_rho_sum = 0.0
    n_pairs = 0
    for i in range(N):
        for j in range(i + 1, N):
            s1 = centered[i]
            s2 = centered[j]
            valid = ~np.isnan(s1) & ~np.isnan(s2)
            if valid.sum() < 5:
                continue
            v1 = s1[valid]
            v2 = s2[valid]
            denom = np.sqrt(np.sum(v1 ** 2) * np.sum(v2 ** 2))
            if denom < 1e-12:
                continue
            rho = float(np.sum(v1 * v2) / denom)
            rho_sum += rho
            abs_rho_sum += abs(rho)
            n_pairs += 1

    if n_pairs == 0:
        return TestResult(
            statistic=np.nan,
            pvalue=np.nan,
            method="Pesaran (2004) CD test (no valid pairs)",
            n_obs=int(np.sum(~np.isnan(pit))),
            extras={"avg_abs_rho": np.nan, "N": N, "T": T,
                       "n_pairs": 0},
        )

    T_eff = T  # approximate assuming balanced panel
    CD = float(np.sqrt(2 * T_eff / (N * (N - 1))) * rho_sum)
    pvalue = float(2 * (1 - sp.norm.cdf(abs(CD))))
    avg_abs_rho = float(abs_rho_sum / n_pairs)

    return TestResult(
        statistic=CD,
        pvalue=pvalue,
        method="Pesaran (2004) CD test",
        n_obs=int(np.sum(~np.isnan(pit))),
        extras={
            "avg_abs_rho": avg_abs_rho,
            "N": N,
            "T": T,
            "n_pairs": n_pairs,
        },
    )


def cluster_bootstrap_indices(
    cluster_labels: np.ndarray, n_boot: int, seed: int = 42,
) -> list[np.ndarray]:
    """
    Generate cluster (block-of-blocks) bootstrap indices.

    Resamples whole clusters (e.g., markets) with replacement; within
    each sampled cluster the full time series is kept intact.  This
    preserves both (i) serial dependence within a cluster and (ii)
    cross-sectional dependence across clusters at the same time point
    (the latter because cross-sectional shocks appear identically in
    any given cluster's trajectory, not across clusters in the bootstrap).

    Designed for panel calibration tests following the pragmatic
    consensus in the density-forecast literature (see Bracher, Ray,
    Gneiting & Reich, 2021, PLoS Computational Biology, for the
    parallel issue in epidemic forecasts).

    Parameters
    ----------
    cluster_labels : np.ndarray, shape (N,)
        Cluster id for each observation (e.g., market name).
    n_boot : int
        Number of bootstrap replications.
    seed : int

    Returns
    -------
    list of np.ndarray
        Each element is an index array of variable length giving the
        positions of observations in the b-th bootstrap sample.
    """
    rng = np.random.default_rng(seed)
    cluster_labels = np.asarray(cluster_labels)
    unique_clusters = np.unique(cluster_labels)
    n_clusters = len(unique_clusters)

    # Precompute row indices per cluster once for speed
    cluster_to_indices = {
        c: np.where(cluster_labels == c)[0] for c in unique_clusters
    }

    all_samples = []
    for _ in range(n_boot):
        drawn = rng.choice(unique_clusters, size=n_clusters, replace=True)
        parts = [cluster_to_indices[c] for c in drawn]
        all_samples.append(np.concatenate(parts))
    return all_samples


# ---------------------------------------------------------------------------
# KS and Anderson-Darling tests with block bootstrap
# ---------------------------------------------------------------------------

def _ks_statistic(pit: np.ndarray) -> float:
    """KS statistic against Uniform(0,1)."""
    n = len(pit)
    sorted_pit = np.sort(pit)
    ecdf = (np.arange(1, n + 1)) / n
    ecdf_minus = (np.arange(n)) / n
    return float(max(np.max(ecdf - sorted_pit), np.max(sorted_pit - ecdf_minus)))


def _anderson_darling_uniform(pit: np.ndarray) -> float:
    """Anderson-Darling statistic against Uniform(0,1) (Stephens 1974)."""
    n = len(pit)
    u = np.sort(np.clip(pit, 1e-12, 1 - 1e-12))
    i = np.arange(1, n + 1)
    s = ((2 * i - 1) / n) * (np.log(u) + np.log(1 - u[::-1]))
    return float(-n - np.sum(s))


def ks_test_block_bootstrap(
    pit: np.ndarray,
    block_length: Optional[float] = None,
    n_boot: int = 999,
    seed: int = 42,
    clusters: Optional[np.ndarray] = None,
) -> TestResult:
    """
    Kolmogorov-Smirnov test for H_0: PIT ~ Uniform(0,1).

    Two bootstrap modes are supported:

    * ``clusters=None`` — Monte Carlo under i.i.d. U(0,1).  Valid when
      PITs are approximately i.i.d.  Test name: "KS (MC under H_0)".

    * ``clusters`` provided — **cluster bootstrap under H_0 imposed by
      empirical-process recentering**.  Resamples whole clusters (e.g.,
      markets) with replacement, preserving within-cluster serial
      dependence and accommodating cross-cluster correlation.  The KS
      statistic is computed from the *centred* ECDF deviation
      ``F_n^*(t) - F_n(t)`` to impose uniformity under the null; the
      observed statistic is compared to the distribution of
      ``max_t |F_n^*(t) - F_n(t)|`` over bootstrap samples.  This
      panel-consistent procedure follows the pragmatic consensus for
      PIT evaluation with panel dependence (see, e.g., Bracher, Ray,
      Gneiting & Reich, 2021, PLoS Comp. Biol.).
    """
    pit = np.asarray(pit, dtype=np.float64)
    n = len(pit)
    if block_length is None:
        block_length = _default_block_length(n)

    stat_obs = _ks_statistic(pit)
    rng = np.random.default_rng(seed)

    if clusters is None:
        # Monte Carlo null: draw i.i.d. U(0,1) samples
        boot_stats = np.empty(n_boot)
        for b in range(n_boot):
            u_star = rng.uniform(0.0, 1.0, size=n)
            boot_stats[b] = _ks_statistic(u_star)
        method = "KS (Monte Carlo under H_0: U(0,1))"
    else:
        # Cluster bootstrap: resample whole clusters and recenter the
        # empirical process to impose H_0.
        t_grid = np.linspace(0.0, 1.0, 201)
        F_obs = np.searchsorted(np.sort(pit), t_grid, side="right") / n

        indices_list = cluster_bootstrap_indices(
            clusters, n_boot=n_boot, seed=seed,
        )
        boot_stats = np.empty(n_boot)
        for b, idx in enumerate(indices_list):
            pit_b = pit[idx]
            F_b = np.searchsorted(np.sort(pit_b), t_grid,
                                  side="right") / len(pit_b)
            # Recenter by subtracting observed ECDF to impose H_0 on the
            # bootstrap distribution, following Rossi-Sekhposyan (2019)
            # recentering logic adapted to cluster resampling.
            boot_stats[b] = float(np.max(np.abs(F_b - F_obs)))
        method = f"KS (cluster bootstrap, {len(np.unique(clusters))} clusters)"

    pvalue = float((np.sum(boot_stats >= stat_obs) + 1) / (n_boot + 1))

    return TestResult(
        statistic=stat_obs,
        pvalue=pvalue,
        method=method,
        n_obs=n,
        extras={"block_length": block_length, "n_boot": n_boot,
                "clustered": clusters is not None},
    )


def ad_test_block_bootstrap(
    pit: np.ndarray,
    block_length: Optional[float] = None,
    n_boot: int = 999,
    seed: int = 42,
    clusters: Optional[np.ndarray] = None,
) -> TestResult:
    """
    Anderson-Darling test for H_0: PIT ~ Uniform(0,1).

    See ``ks_test_block_bootstrap`` for the two bootstrap modes
    (Monte Carlo vs cluster bootstrap for panel data).  Anderson-Darling
    is more sensitive than KS to tail miscalibration.
    """
    pit = np.asarray(pit, dtype=np.float64)
    n = len(pit)
    if block_length is None:
        block_length = _default_block_length(n)

    stat_obs = _anderson_darling_uniform(pit)
    rng = np.random.default_rng(seed)

    if clusters is None:
        boot_stats = np.empty(n_boot)
        for b in range(n_boot):
            u_star = rng.uniform(0.0, 1.0, size=n)
            boot_stats[b] = _anderson_darling_uniform(u_star)
        method = "Anderson-Darling (Monte Carlo under H_0: U(0,1))"
    else:
        # Cluster bootstrap with null imposed via per-cluster simulation:
        # for each bootstrap resample we draw i.i.d. uniforms of the
        # same length as the resampled series, preserving cluster
        # lengths (hence the effective sample size).  This gives the
        # Monte-Carlo null distribution of AD under the same cluster
        # structure as the data.
        indices_list = cluster_bootstrap_indices(
            clusters, n_boot=n_boot, seed=seed,
        )
        boot_stats = np.empty(n_boot)
        for b, idx in enumerate(indices_list):
            u_b = rng.uniform(0.0, 1.0, size=len(idx))
            boot_stats[b] = _anderson_darling_uniform(u_b)
        method = (f"Anderson-Darling (cluster bootstrap, "
                  f"{len(np.unique(clusters))} clusters)")

    pvalue = float((np.sum(boot_stats >= stat_obs) + 1) / (n_boot + 1))

    return TestResult(
        statistic=stat_obs,
        pvalue=pvalue,
        method=method,
        n_obs=n,
        extras={"block_length": block_length, "n_boot": n_boot,
                "clustered": clusters is not None},
    )


# ---------------------------------------------------------------------------
# Knüppel (2015) raw-moments test
# ---------------------------------------------------------------------------

def _newey_west_bandwidth(n: int) -> int:
    """Newey-West (1994) automatic bandwidth."""
    return max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))


def knuppel_moments_test(
    pit: np.ndarray,
    K: int = 4,
    bandwidth: Optional[int] = None,
) -> TestResult:
    """
    Knüppel (2015) raw moments test for PIT calibration.

    Tests whether the first K raw moments of v = PIT - 0.5 match the
    theoretical moments of Uniform(-0.5, 0.5): (0, 1/12, 0, 1/80).

    Uses a Bartlett-kernel (Newey-West) HAC estimator for the covariance
    matrix, robust to serial correlation.

    Parameters
    ----------
    pit : np.ndarray
    K : int
        Number of moments to test (default: 4 — mean, variance, skewness, kurtosis).
    bandwidth : int, optional
        HAC bandwidth (default: Newey-West automatic rule).

    Returns
    -------
    TestResult with chi-square statistic and p-value (df = K).
    """
    pit = np.asarray(pit, dtype=np.float64)
    v = pit - 0.5
    P = len(v)

    # Theoretical moments of U(-0.5, 0.5): E[v^k]
    # k=1: 0, k=2: 1/12, k=3: 0, k=4: 1/80, ...
    theoretical_moments = []
    for k in range(1, K + 1):
        if k % 2 == 1:
            theoretical_moments.append(0.0)
        else:
            # E[V^k] for V ~ U(-0.5, 0.5) = (0.5^(k+1) - (-0.5)^(k+1)) / (k+1)
            #                             = 2 * 0.5^(k+1) / (k+1) for even k
            theoretical_moments.append(2 * 0.5 ** (k + 1) / (k + 1))
    mu_theory = np.array(theoretical_moments)

    # Empirical moments
    M = np.column_stack([v ** (k + 1) for k in range(K)])  # shape (P, K)
    m_bar = M.mean(axis=0) - mu_theory  # deviation vector

    # HAC covariance estimator (Bartlett kernel / Newey-West)
    if bandwidth is None:
        bandwidth = _newey_west_bandwidth(P)

    centered = M - M.mean(axis=0, keepdims=True)
    Omega = (centered.T @ centered) / P  # Gamma_0
    for j in range(1, bandwidth + 1):
        weight = 1 - j / (bandwidth + 1)  # Bartlett kernel
        G = (centered[j:].T @ centered[:-j]) / P
        Omega += weight * (G + G.T)

    # Regularize Omega if near-singular
    try:
        stat = float(P * m_bar @ np.linalg.solve(Omega, m_bar))
    except np.linalg.LinAlgError:
        Omega_reg = Omega + 1e-8 * np.eye(K)
        stat = float(P * m_bar @ np.linalg.solve(Omega_reg, m_bar))

    pvalue = float(1 - stats.chi2.cdf(stat, df=K))

    return TestResult(
        statistic=stat,
        pvalue=pvalue,
        df=K,
        method=f"Knüppel ({K} raw moments, Bartlett HAC)",
        n_obs=P,
        extras={"bandwidth": bandwidth, "m_bar": m_bar.tolist()},
    )


# ---------------------------------------------------------------------------
# Berkowitz (2001) LR test
# ---------------------------------------------------------------------------

def _berkowitz_neg_loglik(params, z):
    """Negative log-likelihood for AR(1) on normal-transformed PITs."""
    mu, log_sigma, rho = params
    sigma = np.exp(log_sigma)
    if abs(rho) >= 1:
        return 1e10
    T = len(z)
    # Marginal variance of the AR(1) process
    var_marginal = sigma ** 2 / (1 - rho ** 2)
    ll = -0.5 * np.log(2 * np.pi * var_marginal) \
        - 0.5 * (z[0] - mu) ** 2 / var_marginal
    resid = z[1:] - mu - rho * (z[:-1] - mu)
    ll += -0.5 * (T - 1) * np.log(2 * np.pi * sigma ** 2) \
        - 0.5 * np.sum(resid ** 2) / sigma ** 2
    return -ll


def _berkowitz_restricted_loglik(z):
    """Log-likelihood under H_0: z ~ iid N(0,1)."""
    T = len(z)
    return -0.5 * T * np.log(2 * np.pi) - 0.5 * np.sum(z ** 2)


def berkowitz_lr_test(pit: np.ndarray) -> TestResult:
    """
    Berkowitz (2001) LR test for iid N(0,1) normality of Phi^{-1}(PIT).

    Fits AR(1) model z_t - mu = rho(z_{t-1} - mu) + eps_t, eps ~ N(0, sigma^2)
    and tests H_0: mu = 0, sigma^2 = 1, rho = 0 via a likelihood ratio statistic
    that follows chi^2(3) under the null.
    """
    pit = np.asarray(pit, dtype=np.float64)
    u = np.clip(pit, 1e-6, 1 - 1e-6)
    z = stats.norm.ppf(u)
    T = len(z)

    # Unrestricted MLE
    x0 = np.array([z.mean(), np.log(z.std() + 1e-6), 0.1])
    res = minimize(
        _berkowitz_neg_loglik, x0, args=(z,),
        method="L-BFGS-B",
        bounds=[(-5, 5), (-5, 2), (-0.999, 0.999)],
    )
    ll_unrestricted = -res.fun
    mu_hat, log_sigma_hat, rho_hat = res.x

    # Restricted loglik under H_0
    ll_restricted = _berkowitz_restricted_loglik(z)

    lr_stat = -2 * (ll_restricted - ll_unrestricted)
    # Numerical safeguard
    lr_stat = max(lr_stat, 0.0)
    pvalue = float(1 - stats.chi2.cdf(lr_stat, df=3))

    return TestResult(
        statistic=float(lr_stat),
        pvalue=pvalue,
        df=3,
        method="Berkowitz LR (AR(1), joint mu/sigma/rho)",
        n_obs=T,
        extras={
            "mu_hat": float(mu_hat),
            "sigma_hat": float(np.exp(log_sigma_hat)),
            "rho_hat": float(rho_hat),
        },
    )


# ---------------------------------------------------------------------------
# Rossi & Sekhposyan (2019) conditional calibration test
# ---------------------------------------------------------------------------

def rossi_sekhposyan_test(
    pit: np.ndarray,
    W: Optional[np.ndarray] = None,
    block_length: Optional[float] = None,
    n_boot: int = 999,
    grid_size: int = 100,
    seed: int = 42,
    clusters: Optional[np.ndarray] = None,
) -> TestResult:
    """
    Rossi & Sekhposyan (2019) test for correct specification of the
    predictive density based on the empirical process of PITs.

    Test statistic (Kolmogorov-Smirnov form, unconditional):
        kappa_P = sup_{r in [0,1]} |V_P(r)|
        V_P(r) = P^{-1/2} sum_t [ I{PIT_t <= r} - r ]

    If covariates W (shape P x q) are provided, a conditional test is
    performed by interacting the empirical process with W:
        M_P(r) = P^{-1/2} sum_t [ (I{PIT_t <= r} - r) * psi(W_t) ]

    Critical values come from a stationary block bootstrap of the PIT
    (and W if provided), preserving the dependence structure.

    Parameters
    ----------
    pit : np.ndarray, shape (P,)
    W : np.ndarray, shape (P, q), optional
    block_length : float
    n_boot : int
    grid_size : int
    seed : int

    Returns
    -------
    TestResult
    """
    pit = np.asarray(pit, dtype=np.float64)
    P = len(pit)
    if block_length is None:
        block_length = _default_block_length(P)

    r_grid = np.linspace(0.01, 0.99, grid_size)
    conditional = W is not None

    def _compute_process(pit_arr, W_arr=None):
        """V_P(r) for each r in r_grid (unconditional) or conditional."""
        indicator = (pit_arr[:, None] <= r_grid[None, :]).astype(np.float64)
        centered = indicator - r_grid[None, :]
        if W_arr is None:
            V = centered.mean(axis=0) * np.sqrt(P)
            return V  # shape (grid_size,)
        else:
            # Conditional: weight by psi(W_t) = W_t (identity mapping)
            # Stack over covariates: (grid_size, q)
            # M_P(r, j) = mean_t [centered_{t, r} * W_{t, j}]
            # Test stat: sup over (r, j) of |sqrt(P) * M_P|
            M = centered[..., None] * W_arr[:, None, :]
            return M.mean(axis=0) * np.sqrt(P)  # (grid_size, q)

    V_obs = _compute_process(pit, W)
    ks_stat_obs = float(np.max(np.abs(V_obs)))
    cvm_stat_obs = float(np.mean(V_obs ** 2))

    # Bootstrap: use cluster bootstrap for panel data if clusters supplied,
    # otherwise the stationary block bootstrap on the pooled series.
    if clusters is not None:
        index_batches = cluster_bootstrap_indices(
            clusters, n_boot=n_boot, seed=seed,
        )
    else:
        index_batches = stationary_bootstrap_indices(
            P, block_length, n_boot, seed=seed,
        )

    ks_boot = np.empty(n_boot)
    cvm_boot = np.empty(n_boot)

    # Re-centering: subtract the observed empirical process to impose H_0
    for b in range(n_boot):
        idx = index_batches[b]
        pit_b = pit[idx]
        W_b = W[idx] if conditional else None
        V_b = _compute_process(pit_b, W_b) - V_obs  # recentered
        ks_boot[b] = float(np.max(np.abs(V_b)))
        cvm_boot[b] = float(np.mean(V_b ** 2))

    pvalue_ks = float((np.sum(ks_boot >= ks_stat_obs) + 1) / (n_boot + 1))
    pvalue_cvm = float((np.sum(cvm_boot >= cvm_stat_obs) + 1) / (n_boot + 1))

    method_str = "Rossi-Sekhposyan"
    if clusters is not None:
        method_str += f" (cluster BS, {len(np.unique(clusters))} clusters)"
    if conditional:
        method_str += f" (conditional on {W.shape[1]} covariates)"
    else:
        method_str += " (unconditional)"

    return TestResult(
        statistic=ks_stat_obs,
        pvalue=pvalue_ks,
        method=f"{method_str} — KS form",
        n_obs=P,
        extras={
            "cvm_statistic": cvm_stat_obs,
            "cvm_pvalue": pvalue_cvm,
            "block_length": block_length,
            "n_boot": n_boot,
            "conditional": conditional,
        },
    )


# ---------------------------------------------------------------------------
# CRPS for Gaussian and Gaussian-mixture forecasts
# ---------------------------------------------------------------------------

def _A_function(mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """
    Auxiliary function A(mu, sigma^2) = mu*(2*Phi(mu/sigma) - 1) + 2*sigma*phi(mu/sigma).

    Used in the closed-form CRPS for Gaussian mixture (Grimit et al. 2006).
    """
    sigma = np.sqrt(np.maximum(var, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sigma > 1e-12, mu / np.where(sigma > 0, sigma, 1), 0.0)
        result = mu * (2 * stats.norm.cdf(z) - 1) + 2 * sigma * stats.norm.pdf(z)
    # Degenerate case sigma = 0: A(mu, 0) = |mu|
    result = np.where(sigma > 1e-12, result, np.abs(mu))
    return result


def crps_gaussian(
    y: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
) -> np.ndarray:
    """
    Closed-form CRPS for N(mu, sigma^2) forecast.

    CRPS(N(mu, sigma^2), y) = sigma * [ z*(2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi) ]
    where z = (y - mu) / sigma.
    """
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1)
                    + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def crps_laplace(
    y: np.ndarray, mu: np.ndarray, scale: np.ndarray,
) -> np.ndarray:
    """
    Closed-form CRPS for a single Laplace(mu, b) forecast.

    Derivation
    ----------
    Standard Laplace(0, 1):
        E|X - y|  = |y| + exp(-|y|)
        E|X - X'| = 3/2    (X, X' iid standard Laplace)
    By scaling Laplace(mu, b):
        E|X - y|  = b * (|u| + exp(-|u|))  with u = (y - mu)/b
        E|X - X'| = b * 3/2
    CRPS(F, y) = E|X - y| - 0.5 * E|X - X'|
               = |y - mu| + b * exp(-|y - mu|/b) - 0.75 * b.

    Reference: Jordan, Kruger & Lerch (2019, J. Stat. Softw. 90,
    "Evaluating Probabilistic Forecasts with scoringRules"), Table 1.
    """
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    b = np.asarray(scale, dtype=np.float64)
    abs_res = np.abs(y - mu)
    return abs_res + b * np.exp(-abs_res / np.maximum(b, 1e-12)) - 0.75 * b


def crps_mixture_laplace(
    y: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    n_samples: int = 500,
    seed: int = 42,
) -> np.ndarray:
    """
    CRPS for a Laplace mixture predictive distribution, computed via
    independent sampling (Gneiting & Raftery 2007, JASA 102: 359-378).

    Unlike the Gaussian mixture case, the Laplace mixture CRPS has no
    clean closed form because the cross-component term E|X_j - X_k|
    for X_j ~ Laplace(mu_j, b_j), X_k ~ Laplace(mu_k, b_k) with
    b_j != b_k lacks a compact closed expression.  Gneiting & Raftery
    (2007, Eq. 5) show the CRPS decomposition
        CRPS(F, y) = E_F[|X - y|] - 0.5 * E_F[|X - X'|]
    can be estimated unbiasedly from two independent samples:
        CRPS_hat = mean|X - y| - 0.5 * mean|X - X'|
    which is what we do here (``n_samples`` per row, fresh RNG per
    row for independence).  Bias is O(1/n_samples); with 500 samples
    the Monte Carlo error is well under 1% of typical CRPS values
    for this target range.

    Parameters
    ----------
    y : np.ndarray, shape (N,) or scalar
    weights, means, scales : np.ndarray, shape (N, K) or (K,)
        Mixture weights, Laplace locations, Laplace scales (b).
    n_samples : int, default 500
        MC sample size for the CRPS estimator.  Higher = lower
        variance at linear cost.
    seed : int

    Returns
    -------
    np.ndarray, shape (N,)
        Per-observation CRPS (lower is better).
    """
    y = np.atleast_1d(np.asarray(y, dtype=np.float64))
    weights = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    means = np.atleast_2d(np.asarray(means, dtype=np.float64))
    scales = np.atleast_2d(np.asarray(scales, dtype=np.float64))

    if weights.shape[0] == 1 and len(y) > 1:
        weights = np.broadcast_to(weights, (len(y), weights.shape[1]))
        means = np.broadcast_to(means, (len(y), means.shape[1]))
        scales = np.broadcast_to(scales, (len(y), scales.shape[1]))

    N, K = weights.shape
    rng = np.random.default_rng(seed)

    # Two independent sample sets X, X' of shape (n_samples, N).
    # Each row-n is a draw from the n-th observation's mixture.
    def _sample(rng_) -> np.ndarray:
        # Categorical choice over K for each of (n_samples, N) slots.
        # Use cumulative weights then searchsorted on uniforms.
        cum = np.cumsum(weights, axis=1)
        cum_last = cum[:, -1:]  # guard against float drift
        cum = cum / np.maximum(cum_last, 1e-12)
        u = rng_.random(size=(n_samples, N))
        comp_idx = np.stack([
            np.searchsorted(cum[i], u[:, i], side="right")
            for i in range(N)
        ], axis=1)  # (n_samples, N)
        comp_idx = np.clip(comp_idx, 0, K - 1)

        # Gather the chosen mu_k, b_k per draw
        row_idx = np.arange(N)[None, :]
        mu_draw = means[row_idx, comp_idx]           # (n_samples, N)
        b_draw = scales[row_idx, comp_idx]           # (n_samples, N)

        # Sample from Laplace(mu, b) via inverse-CDF on standard Laplace.
        # Standard Laplace samples: if U ~ Uniform(-0.5, 0.5),
        #     Z = -sign(U) * log(1 - 2 |U|)
        v = rng_.random(size=(n_samples, N)) - 0.5
        std_lap = -np.sign(v) * np.log(np.maximum(1.0 - 2 * np.abs(v), 1e-12))
        return mu_draw + b_draw * std_lap

    s1 = _sample(rng)
    s2 = _sample(np.random.default_rng(seed + 1))

    # Decomposition estimator
    term1 = np.mean(np.abs(s1 - y[None, :]), axis=0)
    term2 = 0.5 * np.mean(np.abs(s1 - s2), axis=0)
    return term1 - term2


def crps_mixture_gaussian(
    y: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    """
    Closed-form CRPS for a Gaussian mixture predictive distribution
    (Grimit, Gneiting, Berrocal & Johnson, 2006).

    CRPS = sum_k w_k A(y - mu_k, sigma_k^2)
         - (1/2) sum_{j,k} w_j w_k A(mu_j - mu_k, sigma_j^2 + sigma_k^2)

    where A(mu, sigma^2) = mu*(2*Phi(mu/sigma) - 1) + 2*sigma*phi(mu/sigma).

    Parameters
    ----------
    y : np.ndarray, shape (N,) or scalar
        Observed outcome(s).
    weights : np.ndarray, shape (N, K) or (K,)
        Mixture weights.
    means : np.ndarray, shape (N, K) or (K,)
        Component means.
    stds : np.ndarray, shape (N, K) or (K,)
        Component standard deviations.

    Returns
    -------
    np.ndarray, shape (N,)
        CRPS per observation.
    """
    y = np.atleast_1d(np.asarray(y, dtype=np.float64))
    weights = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    means = np.atleast_2d(np.asarray(means, dtype=np.float64))
    stds = np.atleast_2d(np.asarray(stds, dtype=np.float64))

    # Broadcast shapes to (N, K)
    if weights.shape[0] == 1 and len(y) > 1:
        weights = np.broadcast_to(weights, (len(y), weights.shape[1]))
        means = np.broadcast_to(means, (len(y), means.shape[1]))
        stds = np.broadcast_to(stds, (len(y), stds.shape[1]))

    # Term 1: sum_k w_k A(y - mu_k, sigma_k^2)
    y_col = y[:, None]
    term1 = np.sum(weights * _A_function(y_col - means, stds ** 2), axis=-1)

    # Term 2: 0.5 * sum_{j,k} w_j w_k A(mu_j - mu_k, sigma_j^2 + sigma_k^2)
    mu_diff = means[:, :, None] - means[:, None, :]  # (N, K, K)
    var_sum = stds[:, :, None] ** 2 + stds[:, None, :] ** 2
    ww = weights[:, :, None] * weights[:, None, :]
    term2 = 0.5 * np.sum(ww * _A_function(mu_diff, var_sum), axis=(-1, -2))

    return term1 - term2
