"""
Pooled ARIMAX benchmark for the MDN paper.

Design decisions (locked in the benchmarking design discussion):

* Pooled, not per-market.  One ARIMA fit on all 57 markets stacked,
  with market heterogeneity absorbed entirely through the 42-feature
  exogenous vector (same features the MDN uses).  This matches the
  MDN's training regime exactly — single model, no per-market weights,
  feature-driven heterogeneity — so the head-to-head contrast isolates
  (linear + Gaussian) vs. (neural + mixture density).

* Gaussian predictive density.  Point forecast ``mu_{i,t}`` from the
  ARIMA recursion, residual std ``sigma_hat`` estimated once on the
  training residuals (homoskedastic by construction).  This gives a
  legitimate if restrictive predictive distribution from which we can
  evaluate CRPS / calibration / coverage / NLL directly and derive
  P(y > tau) via 1 - Phi((tau - mu)/sigma).

* ARMA order selection.  Small pre-specified grid, picked on training
  log-likelihood; ARIMAX is a baseline, not the paper's contribution.

References
----------
Box, G.E.P. & Jenkins, G.M. (1970). Time Series Analysis.
Gneiting, T. & Raftery, A.E. (2007). Strictly Proper Scoring Rules,
    Prediction, and Estimation.  JASA 102(477), Eq. 20 (Gaussian CRPS).
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.arima.model import ARIMA

from sahel_signals.models._base_forecaster import PredictiveDensity

logger = logging.getLogger(__name__)


class PooledARIMAXGaussian:
    """Pooled ARIMAX(p,0,q) with Gaussian predictive density.

    The panel is stacked into a single time series keyed by
    (country, market, year, month).  Because ARIMA's serial structure
    is defined by row order, we sort strictly by (Country, market,
    Year, Month) before fitting.  Lag features computed inside the
    MDN pipeline remain available as exogenous regressors, so the
    ARIMAX effectively becomes a generalized linear regression with
    AR / MA noise on the pooled panel — the right control for the
    MDN's nonlinear, conditional-density-shape contribution.

    Parameters
    ----------
    order : tuple (p, d, q)
        ARMA order; d=0 because the target is already stationary
        (log-return).  Default (2, 0, 1) is a common choice for
        monthly agricultural prices; can be overridden via
        hyperparameter search.
    """

    is_probabilistic = True
    alarm_only = False
    name = "ARIMAX (pooled)"

    def __init__(self, order: tuple[int, int, int] = (2, 0, 1)):
        self.order = order
        self.result_ = None
        self.sigma_ = None
        self.features_: list[str] = []
        self.target_ = "return_price"

    # ------------------------------------------------------------------
    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        horizon: int,
        target_col: str,
        features: list[str],
    ) -> "PooledARIMAXGaussian":
        """Fit the pooled ARIMA(p,0,q) with exogenous regressors.

        Parameters
        ----------
        train_df : DataFrame
            Must contain Country, market, Year, Month, `target_col`, and
            every feature in `features`.
        horizon : int
            1, 3, or 6.  Used only to label the model — the target
            column already encodes horizon (return_price_3m etc.).
        target_col : str
            Name of the target column for this horizon.
        features : list[str]
            Exogenous regressors (same 42 as MDN).
        """
        self.target_ = target_col
        self.features_ = list(features)

        # Sort so ARIMA sees a consistent time order.  Panel boundaries
        # between markets will cause minor distortions in AR recursion,
        # but these are absorbed into the residual variance and
        # dominated by the within-market structure (14 years × 57 mkts
        # = ~7k observations; boundary rows are ~1% of the panel).
        df = train_df.sort_values(
            ["Country", "market", "Year", "Month"]).reset_index(drop=True)
        df = df.dropna(subset=[target_col] + features).reset_index(drop=True)
        y = df[target_col].to_numpy(dtype="float64")
        X = df[features].to_numpy(dtype="float64")

        logger.info("Fitting pooled ARIMAX order=%s on %d rows, %d features",
                     self.order, len(df), len(features))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(endog=y, exog=X, order=self.order)
            self.result_ = model.fit(method_kwargs={"warn_convergence": False})

        # Residual std for the predictive Gaussian density.
        #
        # Design note:  statsmodels' .resid for
        # SARIMAX returns the ONE-STEP-AHEAD Kalman-filtered
        # INNOVATIONS, i.e., residuals computed after the AR/MA
        # structure has been used to form the conditional expectation.
        # However, the `_predict_mu` rule used at test time is
        # exog-only:   y_hat = const + beta' X,  with AR and MA terms
        # set to zero at forecast time.  The correct sigma for that
        # predictor is therefore the std of the exog-only residuals,
        # NOT the innovation std.
        #
        # Using the innovation std would yield a predictive Gaussian
        # that is systematically too narrow -- under-predicting tail
        # probabilities at extreme thresholds and giving a spurious
        # Brier advantage at moderate thresholds (where the too-narrow
        # Gaussian happens to match the empirical base rate).
        #
        # We compute sigma as the std of the actual one-step-ahead
        # forecast error under the exog-only prediction rule used at
        # test time, making the Gaussian predictive density well
        # calibrated under that rule.
        mu_train = self._predict_mu_from_result(X)
        exog_resid = y - mu_train
        self.sigma_ = float(np.sqrt(np.nanmean(exog_resid ** 2)))
        # Also store the innovation std for reference / diagnostics.
        inno_resid = self.result_.resid
        self.sigma_innovation_ = float(
            np.sqrt(np.nanmean(inno_resid ** 2))
        )
        logger.info(
            "  sigma (exog-only forecast error) = %.4f   "
            "[innovation sigma was %.4f]",
            self.sigma_, self.sigma_innovation_,
        )
        return self

    def _predict_mu_from_result(self, X: np.ndarray) -> np.ndarray:
        """Helper used during fit: compute const + X @ beta using the
        freshly-fitted parameters, BEFORE self.features_ is wired up
        for the general _predict_mu path."""
        params = self.result_.params
        if hasattr(self.result_, "params_exog") and \
           self.result_.params_exog is not None:
            beta = np.asarray(self.result_.params_exog)
        else:
            # Fallback consistent with _predict_mu
            param_names = list(params.index) if hasattr(params, "index") \
                           else list(self.result_.param_names)
            exog_idx = [i for i, n in enumerate(param_names)
                         if n.startswith("x") and n[1:].isdigit()]
            if not exog_idx:
                exog_idx = list(range(X.shape[1]))
            vals = params.iloc[exog_idx] if hasattr(params, "iloc") \
                    else np.asarray(params)[exog_idx]
            beta = np.asarray(vals, dtype="float64")
        const = 0.0
        if hasattr(self.result_, "params_trend") and \
           self.result_.params_trend is not None:
            trend_vals = np.asarray(self.result_.params_trend).ravel()
            if trend_vals.size > 0:
                const = float(trend_vals[0])
        elif hasattr(params, "index") and "const" in params.index:
            const = float(params["const"])
        if beta.shape[0] != X.shape[1]:
            # If there's a mismatch here, fall back to the innovation
            # residuals as a conservative choice.
            return np.zeros(X.shape[0], dtype="float64")
        return const + X @ beta

    # ------------------------------------------------------------------
    def _predict_mu(self, test_df: pd.DataFrame) -> np.ndarray:
        """Linear predictor for test exogenous features.

        We use the ARIMAX *conditional mean* given the exogenous
        regressors alone, treating the AR and MA terms as zero at
        forecast time.  Rationale: the lag-of-return features that
        enter as part of the 42-feature exog vector already carry
        whatever AR signal exists; handing them to ARIMAX as exogenous
        is the cleanest linear-features-only control for the MDN's
        nonlinear-features-only setup.

        Uses statsmodels' structured parameter access
        (``params_exog``) when available, falling back to the named
        parameter vector otherwise — single implementation, no
        positional-indexing fragility.
        """
        exog = test_df[self.features_].to_numpy(dtype="float64")
        params = self.result_.params

        # Prefer structured accessors available in statsmodels >= 0.14
        if hasattr(self.result_, "params_exog") and self.result_.params_exog is not None:
            beta = np.asarray(self.result_.params_exog)
        else:
            # Named-parameter lookup (robust to reorderings).  ARIMA's
            # exog coefficients are named either 'x1..xK' or by the
            # column labels supplied to ``exog``.
            param_names = list(params.index) if hasattr(params, "index") \
                           else list(self.result_.param_names)
            exog_idx = [i for i, n in enumerate(param_names)
                         if n.startswith("x") and n[1:].isdigit()]
            if not exog_idx:
                # Fall back: assume exog params are the first K entries
                # in the result's ``params`` vector (consistent with
                # statsmodels' SARIMAX layout).
                exog_idx = list(range(len(self.features_)))
            vals = params.iloc[exog_idx] if hasattr(params, "iloc") \
                    else np.asarray(params)[exog_idx]
            beta = np.asarray(vals, dtype="float64")

        if beta.shape[0] != exog.shape[1]:
            raise RuntimeError(
                f"ARIMAX exog-param count {beta.shape[0]} does not match "
                f"feature count {exog.shape[1]}; check order of fit.")

        # Include the trend/intercept term if the model was fit with
        # trend='c' (statsmodels default for d=0).  Without this the
        # predictor is biased by the residual-mean term that the fit
        # absorbed into 'const'.
        const = 0.0
        if hasattr(self.result_, "params_trend") and self.result_.params_trend is not None:
            trend_vals = np.asarray(self.result_.params_trend).ravel()
            if trend_vals.size > 0:
                const = float(trend_vals[0])
        elif hasattr(params, "index") and "const" in params.index:
            const = float(params["const"])
        return const + exog @ beta

    def predict_mean(self, test_df: pd.DataFrame) -> np.ndarray:
        return self._predict_mu(test_df)

    def predict_density(
        self, test_df: pd.DataFrame,
    ) -> PredictiveDensity:
        mu = self._predict_mu(test_df)
        sigma = np.full_like(mu, self.sigma_)
        return PredictiveDensity(kind="gaussian", mu=mu, sigma=sigma)

    def predict_exceedance(
        self, test_df: pd.DataFrame, tau_per_row: np.ndarray,
    ) -> np.ndarray:
        d = self.predict_density(test_df)
        z = (tau_per_row - d.mu) / d.sigma
        return 1.0 - norm.cdf(z)


# -----------------------------------------------------------------------
# Heteroskedastic ARIMAX: same mean model, but Var depends on features
# -----------------------------------------------------------------------

class PooledARIMAXHeteroskedasticGaussian(PooledARIMAXGaussian):
    """Pooled ARIMAX with HETEROSKEDASTIC Gaussian predictive density.

    Mean model is identical to `PooledARIMAXGaussian`:
        mu_hat(x_t) = const + beta'x_t
    (AR and MA terms held at zero at forecast time, matching the
    homoskedastic sibling for a clean like-for-like comparison).

    Variance model is fit as a second-stage log-variance OLS:
        log(eps_t^2 + eps_floor)  =  const + gamma' x_t + eta_t
    using training residuals eps_t = y_t - mu_hat(x_t).  Predictive
    scale at test time is
        sigma_hat(x_t)  =  exp( (const_gamma + gamma' x_t) / 2 )
    giving a Normal(mu_hat, sigma_hat^2) predictive density where BOTH
    mean and variance are functions of x_t.

    This is the right comparator for isolating the MDN's density-shape
    contribution (Laplace mixture, multimodal) from the baseline gain
    of feature-driven variance (known to matter since Harvey 1976 and
    Engle 1982).  If the MDN still beats this comparator on CRPS/NLL/
    PIT, the advantage is genuinely from density flexibility, not just
    from heteroskedasticity.

    References
    ----------
    Harvey, A.C. (1976). Estimating Regression Models with
        Multiplicative Heteroscedasticity.  Econometrica 44, 461-465.
    Engle, R.F. (1982). Autoregressive Conditional Heteroscedasticity
        with Estimates of the Variance of UK Inflation.  Econometrica
        50, 987-1007.
    """

    name = "ARIMAX (pooled, heteroskedastic)"

    def __init__(self, order: tuple[int, int, int] = (2, 0, 1),
                 eps_floor: float = 1e-4):
        super().__init__(order=order)
        self.eps_floor = eps_floor
        self.log_var_beta_ = None   # (K+1,) with intercept first
        self.log_var_bias_ = 0.0    # smearing correction

    def fit(
        self, train_df: pd.DataFrame, *, horizon: int,
        target_col: str, features: list[str],
    ) -> "PooledARIMAXHeteroskedasticGaussian":
        # Stage 1: same mean-model fit as the homoskedastic sibling
        super().fit(train_df, horizon=horizon,
                      target_col=target_col, features=features)

        # Stage 2: log-variance regression on the SAME training rows
        df = train_df.sort_values(
            ["Country", "market", "Year", "Month"]).reset_index(drop=True)
        df = df.dropna(subset=[target_col] + features).reset_index(drop=True)
        y = df[target_col].to_numpy(dtype="float64")
        X = df[features].to_numpy(dtype="float64")
        mu_hat = self._predict_mu_from_result(X)
        eps = y - mu_hat
        log_eps2 = np.log(eps ** 2 + self.eps_floor)

        X1 = np.column_stack([np.ones(X.shape[0]), X])
        # Standard OLS via normal equations (fast, stable for our size)
        beta_hat, *_ = np.linalg.lstsq(X1, log_eps2, rcond=None)
        self.log_var_beta_ = beta_hat

        # Smearing bias correction (Duan 1983): the log-variance OLS
        # is unbiased for log(sigma^2) under Gaussianity, but the
        # residual distribution of log(eps^2) is not symmetric
        # (it's log-chi^2_1).  We fit a small additive correction so
        # that mean predicted sigma^2 matches mean observed eps^2.
        log_var_hat = X1 @ beta_hat
        # Target: mean(eps^2) = mean(exp(log_var_hat + bias)) ->
        # bias = log( mean(eps^2) / mean(exp(log_var_hat)) )
        mean_eps2 = float(np.mean(eps ** 2))
        mean_exp = float(np.mean(np.exp(log_var_hat)))
        if mean_exp > 0 and mean_eps2 > 0:
            self.log_var_bias_ = float(np.log(mean_eps2 / mean_exp))
        else:
            self.log_var_bias_ = 0.0

        logger.info("Heteroskedastic ARIMAX: fitted log-variance OLS")
        logger.info(
            "  var-model smearing bias = %.3f  "
            "(mean eps^2 = %.4g, mean exp(log_var_hat) = %.4g)",
            self.log_var_bias_, mean_eps2, mean_exp,
        )
        return self

    def _predict_sigma(self, test_df: pd.DataFrame) -> np.ndarray:
        X = test_df[self.features_].to_numpy(dtype="float64")
        X1 = np.column_stack([np.ones(X.shape[0]), X])
        log_sigma2 = X1 @ self.log_var_beta_ + self.log_var_bias_
        # Clip log-variance to avoid numerical blow-up
        log_sigma2 = np.clip(log_sigma2, -20.0, 20.0)
        return np.sqrt(np.exp(log_sigma2))

    def predict_density(
        self, test_df: pd.DataFrame,
    ) -> PredictiveDensity:
        mu = self._predict_mu(test_df)
        sigma = self._predict_sigma(test_df)
        return PredictiveDensity(kind="gaussian", mu=mu, sigma=sigma)


# -----------------------------------------------------------------------
# Helper: pick ARMA order by training log-likelihood over a small grid
# -----------------------------------------------------------------------

def select_arma_order(
    train_df: pd.DataFrame,
    target_col: str,
    features: list[str],
    p_grid: tuple[int, ...] = (0, 1, 2),
    q_grid: tuple[int, ...] = (0, 1, 2),
) -> tuple[int, int, int]:
    """Small-grid ARMA order selection by BIC on training residuals."""
    best_order = (1, 0, 0)
    best_bic = np.inf
    df = train_df.sort_values(
        ["Country", "market", "Year", "Month"]).reset_index(drop=True)
    df = df.dropna(subset=[target_col] + features).reset_index(drop=True)
    y = df[target_col].to_numpy(dtype="float64")
    X = df[features].to_numpy(dtype="float64")
    for p in p_grid:
        for q in q_grid:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = ARIMA(endog=y, exog=X, order=(p, 0, q)).fit(
                        method_kwargs={"warn_convergence": False})
                if fit.bic < best_bic:
                    best_bic = fit.bic
                    best_order = (p, 0, q)
            except Exception as e:
                logger.debug("ARMA(%d,0,%d) failed: %s", p, q, e)
    logger.info("Selected ARMA order %s (BIC %.3f)", best_order, best_bic)
    return best_order
