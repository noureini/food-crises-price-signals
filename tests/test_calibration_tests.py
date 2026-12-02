"""
Statistical-correctness sanity checks for src/sahel_signals/evaluation/calibration_tests.py.

These are fast, deterministic, closed-form checks that guard the five
calibration-tool implementations required for the PNAS evaluation:

    * PAVA isotonic regression
    * Closed-form CRPS (single Gaussian and Gaussian mixture)
    * Berkowitz (2001) LR test
    * Knüppel (2015) raw-moments test
    * CORP reliability diagram decomposition identity

All tests use synthetic data (seeded) — no model artifacts required.
"""

from __future__ import annotations



import numpy as np
from scipy import stats

from sahel_signals.evaluation.calibration_tests import (
    berkowitz_lr_test,
    corp_reliability_diagram,
    crps_gaussian,
    crps_mixture_gaussian,
    knuppel_moments_test,
    pava_fit,
)


# ---------------------------------------------------------------------------
# PAVA
# ---------------------------------------------------------------------------

def test_pava_identity_on_monotone_input():
    """PAVA of an already-monotone sequence returns the sequence unchanged."""
    z = np.linspace(0, 1, 50)
    y = z.copy()  # identity -> already non-decreasing
    g_hat, z_sorted = pava_fit(z, y)
    np.testing.assert_allclose(g_hat, z_sorted, atol=1e-12)


def test_pava_pools_strict_violations():
    """Strict violation of monotonicity is pooled to the weighted mean."""
    z = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 0.0])  # 1.0 at z=1 violates the drop to 0 at z=2
    g_hat, _ = pava_fit(z, y)
    # Optimal isotonic fit pools the last two points: mean = 0.5
    np.testing.assert_allclose(g_hat, np.array([0.0, 0.5, 0.5]), atol=1e-12)


def test_pava_sorts_input():
    """PAVA handles unsorted z."""
    z = np.array([2.0, 0.0, 1.0])
    y = np.array([2.0, 0.0, 1.0])
    g_hat, z_sorted = pava_fit(z, y)
    np.testing.assert_allclose(z_sorted, np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(g_hat, np.array([0.0, 1.0, 2.0]))


# ---------------------------------------------------------------------------
# CRPS: single Gaussian
# ---------------------------------------------------------------------------

def test_crps_gaussian_closed_form_matches_numerical_integration():
    """Closed-form CRPS(N(mu, sigma^2), y) matches numerical integration."""
    mu, sigma, y = 0.3, 0.5, 0.8
    # Numerical: CRPS = int_{-inf}^{inf} (F(t) - 1{t >= y})^2 dt
    t = np.linspace(-5, 5, 20001)
    F = stats.norm.cdf(t, loc=mu, scale=sigma)
    # np.trapz was removed in NumPy 2.0; use np.trapezoid (falls back to trapz
    # on older NumPy).
    trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))
    numeric = trapezoid((F - (t >= y).astype(float)) ** 2, t)
    closed = float(crps_gaussian(np.array([y]), np.array([mu]), np.array([sigma]))[0])
    # Trapezoid rule on 20k points has O(h^2) ≈ 1e-4 error; 5e-4 is tight.
    assert abs(numeric - closed) < 5e-4, f"numeric={numeric}, closed={closed}"


def test_crps_gaussian_shrinks_with_exact_prediction():
    """A narrow Gaussian centred on y gives lower CRPS than a wide one."""
    y = 0.0
    narrow = float(crps_gaussian(np.array([y]), np.array([0.0]), np.array([0.1]))[0])
    wide = float(crps_gaussian(np.array([y]), np.array([0.0]), np.array([1.0]))[0])
    assert narrow < wide


# ---------------------------------------------------------------------------
# CRPS: Gaussian mixture
# ---------------------------------------------------------------------------

def test_crps_mixture_one_component_reduces_to_crps_gaussian():
    """K=1 mixture CRPS must equal closed-form single-Gaussian CRPS."""
    y = np.array([0.2, -0.5, 1.0])
    mu = np.array([0.0, 0.1, 0.9])
    sigma = np.array([0.5, 0.3, 1.2])
    weights = np.ones((3, 1))
    means = mu[:, None]
    stds = sigma[:, None]
    mixture = crps_mixture_gaussian(y, weights, means, stds)
    single = crps_gaussian(y, mu, sigma)
    np.testing.assert_allclose(mixture, single, atol=1e-10)


def test_crps_mixture_two_equal_components_matches_single():
    """A mixture of two IDENTICAL components must equal the single-component CRPS."""
    y = np.array([0.3])
    mu, sigma = 0.0, 0.5
    weights = np.array([[0.5, 0.5]])
    means = np.array([[mu, mu]])
    stds = np.array([[sigma, sigma]])
    mixture = float(crps_mixture_gaussian(y, weights, means, stds)[0])
    single = float(crps_gaussian(y, np.array([mu]), np.array([sigma]))[0])
    assert abs(mixture - single) < 1e-10


def test_crps_mixture_nonnegative():
    """CRPS is a strictly proper scoring rule — must be >= 0."""
    rng = np.random.default_rng(0)
    N, K = 50, 3
    weights = rng.dirichlet(np.ones(K), size=N)
    means = rng.normal(size=(N, K))
    stds = 0.1 + rng.uniform(size=(N, K))
    y = rng.normal(size=N)
    crps = crps_mixture_gaussian(y, weights, means, stds)
    assert np.all(crps >= -1e-10), f"Negative CRPS detected: min = {crps.min()}"


# ---------------------------------------------------------------------------
# Berkowitz LR test — null behaviour
# ---------------------------------------------------------------------------

def test_berkowitz_passes_on_uniform_sample():
    """Berkowitz LR should NOT reject on a clean U(0,1) sample."""
    rng = np.random.default_rng(123)
    pit = rng.uniform(0, 1, size=500)
    res = berkowitz_lr_test(pit)
    assert res.pvalue > 0.05, f"Berkowitz wrongly rejected U(0,1): p = {res.pvalue}"


def test_berkowitz_rejects_on_shifted_pits():
    """Berkowitz should detect a clear mean shift in the normal-transformed PITs."""
    rng = np.random.default_rng(7)
    # PITs heavily concentrated near 0 -> after Phi^{-1} they are shifted left
    pit = np.clip(rng.beta(1.5, 5.0, size=500), 1e-4, 1 - 1e-4)
    res = berkowitz_lr_test(pit)
    assert res.pvalue < 0.01, f"Berkowitz failed to reject miscalibration: p = {res.pvalue}"


# ---------------------------------------------------------------------------
# Knüppel moments — null behaviour
# ---------------------------------------------------------------------------

def test_knuppel_passes_on_uniform_sample():
    """Knüppel should NOT reject on a clean U(0,1) sample (size reasonable)."""
    rng = np.random.default_rng(321)
    pit = rng.uniform(0, 1, size=500)
    res = knuppel_moments_test(pit, K=4)
    assert res.pvalue > 0.05, f"Knüppel wrongly rejected U(0,1): p = {res.pvalue}"


def test_knuppel_rejects_on_non_uniform_sample():
    """Knüppel should detect clear non-uniformity (Beta(2, 5))."""
    rng = np.random.default_rng(8)
    pit = rng.beta(2.0, 5.0, size=500)
    res = knuppel_moments_test(pit, K=4)
    assert res.pvalue < 0.01, f"Knüppel failed to reject Beta(2,5): p = {res.pvalue}"


# ---------------------------------------------------------------------------
# CORP reliability diagram
# ---------------------------------------------------------------------------

def test_corp_decomposition_on_uniform_sample():
    """
    On a clean U(0,1) sample, MCB should be small and the score should
    approximately equal UNC (MCB - DSC + UNC with MCB small, DSC = 0 at
    a dense grid → score ≈ UNC).
    """
    rng = np.random.default_rng(42)
    pit = rng.uniform(0, 1, size=2000)
    diag = corp_reliability_diagram(pit, n_boot=200, seed=0)
    # UNC upper bound for Bernoulli(p) is 0.25, average over grid -> ~1/6
    assert 0.10 < diag.UNC < 0.25, f"UNC out of expected range: {diag.UNC}"
    # MCB should be very small relative to UNC
    assert diag.MCB < diag.UNC * 0.05, (
        f"MCB too large for a uniform sample: MCB={diag.MCB}, UNC={diag.UNC}"
    )
    # Score decomposition identity: score = MCB - DSC + UNC
    np.testing.assert_allclose(
        diag.score, diag.MCB - diag.DSC + diag.UNC, atol=1e-10,
    )


def test_corp_ecdf_falls_inside_consistency_band():
    """
    On a clean U(0,1) sample, the empirical CDF curve should lie mostly
    inside the 90% consistency band (at least at the interior points).
    """
    rng = np.random.default_rng(11)
    pit = rng.uniform(0, 1, size=1500)
    diag = corp_reliability_diagram(pit, n_boot=500, alpha_ci=0.10, seed=1)
    # Exclude the two endpoints where band is degenerate at 0 or 1
    interior = slice(1, -1)
    inside = (
        (diag.g_hat_sorted[interior] >= diag.band_lower[interior] - 1e-9)
        & (diag.g_hat_sorted[interior] <= diag.band_upper[interior] + 1e-9)
    )
    # Allow up to 20% excursions outside (90% pointwise ≠ 90% uniform)
    assert inside.mean() > 0.80, (
        f"ECDF left band too often: only {inside.mean():.2%} inside"
    )
