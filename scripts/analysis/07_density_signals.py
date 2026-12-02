"""
Analysis step 7 -- density signals (U, H, D, kappa)

Computes the four density-derived signals for every market-month and for
admin2-pooled mixtures, and joins them to HFID household-coping outcomes.
Its CSVs feed steps 10-21.

Inputs (read):
    data/processed/test.parquet
    data/processed/test_extended.parquet
    data/processed/train.parquet
    data/processed/validation.parquet
    data/raw/cadre_harmonise/cadre_harmonise_caf_ipc.xlsx
    data/raw/hfid/HFID_hv1.csv
    models/mdn_h1/ (model.keras, scaler.pkl, features.json)

Outputs (written):
    outputs/figures/fig_7_food_price_signals.pdf
    outputs/figures/fig_7_food_price_signals.png
    outputs/tables/food_price_signals_admin2_by_month.csv
    outputs/tables/food_price_signals_correlation.csv
    outputs/tables/food_price_signals_correlation_spearman.csv
    outputs/tables/food_price_signals_correlation_vif.tex
    outputs/tables/food_price_signals_ipc_regression.csv
    outputs/tables/food_price_signals_ipc_regression.tex
    outputs/tables/food_price_signals_joint_regression.csv
    outputs/tables/food_price_signals_joint_regression.tex
    outputs/tables/food_price_signals_market_by_row.csv
    outputs/tables/food_price_signals_vif.csv

Run:
    uv run python scripts/analysis/07_density_signals.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Four density-derived food-price signals and their validation against
multiple food-security outcomes.

Pipeline
--------
Market-level MDN densities  f^{(m)}_t(r)  are pooled to admin2-level:

    bar_f^{(a)}_t(r)  =  (1 / |M_a|) * sum_{m in M_a}  f^{(m)}_t(r)

This is the natural admin2-level forecasting object.  No threshold is
imposed anywhere in the aggregation.

From  bar_f^{(a)}_t  we compute four economically-distinct signals:

    U^{(a)}     = E[r^+]                             upside
    H^{(a)}     = H[ bar_f^{(a)} ]                   predictive entropy
                                                       (>= mean of H^{(m)})
    D^{(a)}     = KL( bar_f^{(a)} || f_0 )           regime distance
                                                       (<= mean of D^{(m)})
    kappa^{(a)} = U^{(a)} / (U^{(a)} + L^{(a)})      crisis tilt

Each answers a distinct policy question; together they project the
admin2-pooled density onto orthogonal economic dimensions.

Validation
----------
Outcome: rCSI (reduced Coping Strategy Index), from HFID monthly
household surveys.  Range [0, 1], higher = worse food security.
~86% coverage in Sahel 2020-2024.

Temporal alignment
------------------
Features are F_{t-1}-measurable by construction (see
config/features.yaml: contemporaneous_price_features = []), so the
MDN's density at row t is a genuine one-step-ahead forecast.  Writing
X^{(a)}_t for the signal on row t:

    X^{(a)}_t  =  functional of f_MDN( r_t | F_{t-1} )

Under the forecast-period indexing convention used throughout the
paper, this is arithmetically identical to f_MDN( r_{t+1} | F_t ) --
the same object, relabelled by the row index.  Either way, the
signal is available at the end of month t-1 and targets month t.

Forecast horizon h.  Joining the signal on row t with
rcsi_{stat}_lead_k gives a regression at horizon h = k + 1 months:
the signal issued at end of t-1 predicts coping rCSI during month
t+k.  Even "k = 0" (signal vs. rCSI in the same obs-month row)
has one full month of operational lead time baked in.  We therefore
label the x-axis in figure panels as h in {1, 2, 3, 4} rather than
k in {0, 1, 2, 3}; the regressions themselves are unchanged.

    logit(rCSI^{stat}_{a, t+k})  =  alpha_a + gamma_{ym_{t+k}}
                                     +  beta_h * X^{(a)}_{a, t}
                                     +  eps,         h = k + 1.

If beta_h remains significant at h >= 2, the density signals carry
predictive content 2-4 months ahead of the coping-behaviour month.

Two-way fixed-effects OLS on admin2-month rows; admin2-clustered SEs.

Output
------
    outputs/figures/fig_7_food_price_signals.{pdf,png}
    outputs/tables/food_price_signals_market_by_row.csv
    outputs/tables/food_price_signals_admin2_by_month.csv
    outputs/tables/food_price_signals_ipc_regression.{csv,tex}
    outputs/tables/food_price_signals_joint_regression.{csv,tex}
    outputs/tables/food_price_signals_correlation.csv
    outputs/tables/food_price_signals_correlation_spearman.csv
    outputs/tables/food_price_signals_vif.csv
    outputs/tables/food_price_signals_correlation_vif.tex
"""

from __future__ import annotations

import json

import pickle


import warnings

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

import tensorflow as tf

from scipy.special import logsumexp

import statsmodels.api as sm

try:
    import seaborn as sns
    _HAS_SEABORN = True
except ImportError:
    sns = None
    _HAS_SEABORN = False

from sahel_signals.config import load_config, setup_logging

from sahel_signals.models.mdn import load_mdn_model, predict as mdn_predict

from sahel_signals.data.load_hfid import _normalize_admin_name

from sahel_signals.data.market_admin import load_market_admin
from sahel_signals.household.outcomes import (  # noqa: F401
    _logit,
    join_outcomes,
    load_ch_share35,
    load_hfid_outcomes,
)

try:
    from linearmodels.panel import PanelOLS
    _HAS_LINEARMODELS = True
except ImportError:
    PanelOLS = None
    _HAS_LINEARMODELS = False

warnings.filterwarnings("ignore", category=RuntimeWarning)

warnings.filterwarnings("ignore", category=FutureWarning)

# Monte Carlo H and D: one implementation, one draw count and one seed for
# every simulated signal (sahel_signals.mc_signals).
from sahel_signals import mc_signals as MC

SEED = 42

def load_mdn(cfg, h: int = 1):
    root = Path(cfg.root)
    m_dir = Path(cfg.paths.models) / f"mdn_h{h}"
    model = load_mdn_model(m_dir / "model.keras")
    with open(m_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(m_dir / "features.json") as f:
        meta = json.load(f)
    return {"model": model, "scaler": scaler,
            "features": meta["features"],
            "numeric_features": meta["numeric_features"]}

def load_splits(cfg):
    root = Path(cfg.root)
    paths = {
        "train":      cfg.paths.processed.train,
        "validation": cfg.paths.processed.validation,
        "test":       cfg.paths.processed.test,
        "extended":   root / "data/processed/test_extended.parquet",
    }
    out = {}
    for name, p in paths.items():
        if not Path(p).exists():
            continue
        df = pd.read_parquet(p)
        if "Date" not in df.columns:
            df["Date"] = pd.to_datetime(
                dict(year=df["Year"], month=df["Month"], day=1))
        out[name] = df
    if "extended" in out and "test" in out:
        out["extended"] = _compute_missing_diffs(out["test"], out["extended"])
    return out

def _compute_missing_diffs(test, ext):
    # Reconstruct any ``*_diff`` column that's present in ``test`` but
    # absent from ``ext`` by chronologically stitching the two frames
    # and groupby-diff'ing the level base column.  Skip any candidate
    # whose level base isn't actually stored on BOTH frames (e.g.
    # ``lag1_*_diff`` new-style columns, which were created by
    # shifting an already-diffed column -- they have no level base).
    candidates = [c for c in test.columns if c.endswith("_diff")
                     and c not in ext.columns]
    if not candidates:
        return ext
    valid = [c for c in candidates
                if c[:-len("_diff")] in test.columns
                and c[:-len("_diff")] in ext.columns]
    if not valid:
        return ext
    bases = [c[:-len("_diff")] for c in valid]
    test_tag = test[["Country", "market", "Date"] + bases].assign(_src="test")
    ext_tag = ext[["Country", "market", "Date"] + bases].assign(_src="ext")
    combined = (pd.concat([test_tag, ext_tag], ignore_index=True)
                  .sort_values(["Country", "market", "Date"])
                  .reset_index(drop=True))
    for base in bases:
        combined[base + "_diff"] = (
            combined.groupby(["Country", "market"])[base].diff()
        )
    ext_out = ext.copy()
    ext_key = ext_out[["Country", "market", "Date"]].copy()
    merged = ext_key.merge(
        combined[combined["_src"] == "ext"][
            ["Country", "market", "Date"] + [b + "_diff" for b in bases]
        ],
        on=["Country", "market", "Date"], how="left",
    )
    for base in bases:
        ext_out[base + "_diff"] = merged[base + "_diff"].to_numpy()
    return ext_out

def predict_mixture(art, df):
    mask = df[art["features"]].notna().all(axis=1).to_numpy()
    sub = df[mask].reset_index(drop=True)
    params = mdn_predict(art, sub)
    K = params.shape[1] // 3
    alpha = params[:, :K]
    mu = params[:, K:2 * K]
    b = np.clip(params[:, 2 * K:], 1e-4, None)
    return alpha, mu, b, mask

def fit_country_laplace(values: pd.Series) -> tuple[float, float]:
    r = values.dropna().to_numpy(dtype=float)
    mu = float(np.median(r))
    b = float(np.mean(np.abs(r - mu)))
    return mu, b

def _upm1_laplace(mu, b):
    mu = np.asarray(mu, dtype=float)
    b = np.asarray(b, dtype=float)
    pos = mu + 0.5 * b * np.exp(-mu / b)
    neg = 0.5 * b * np.exp(mu / b)
    return np.where(mu >= 0.0, pos, neg)

def mixture_upm1(alpha, mu, b):
    return (alpha * _upm1_laplace(mu, b)).sum(axis=-1)

def mixture_lpm1(alpha, mu, b):
    return (alpha * _upm1_laplace(-mu, b)).sum(axis=-1)

def mc_entropy_and_kl(alpha, mu, b, mu_0, b_0, keys, kind="laplace"):
    """Market-level Monte Carlo H and D (shared implementation)."""
    H, D, _, _ = MC.mc_entropy_divergence(alpha, mu, b, mu_0, b_0, keys, kind=kind)
    return H, D

def market_level_signals(cfg, splits, art):
    baselines = {
        c: fit_country_laplace(g["return_price"])
        for c, g in splits["train"].groupby("Country")
    }
    pieces = []
    K = None
    for name in ["train", "validation", "test", "extended"]:
        if name not in splits:
            continue
        df = splits[name]
        alpha, mu, b, mask = predict_mixture(art, df)
        K = alpha.shape[1]
        sub = df[mask].reset_index(drop=True)
        mu_0 = np.array([baselines[c][0] for c in sub["Country"]],
                         dtype=float)
        b_0 = np.array([baselines[c][1] for c in sub["Country"]],
                        dtype=float)
        U_m = mixture_upm1(alpha, mu, b)
        L_m = mixture_lpm1(alpha, mu, b)
        kappa_m = U_m / (U_m + L_m + 1e-12)
        keys = MC.row_keys(sub["Country"], sub["market"], MC.month_str(sub["Date"]))
        H_m, D_m = mc_entropy_and_kl(alpha, mu, b, mu_0, b_0, keys)
        pieces.append(pd.DataFrame({
            "split":   name,
            "Country": sub["Country"].to_numpy(),
            "market":  sub["market"].to_numpy(),
            "Date":    pd.to_datetime(sub["Date"]).to_numpy(),
            "Year":    sub["Year"].to_numpy(),
            "Month":   sub["Month"].to_numpy(),
            "return_price": sub["return_price"].to_numpy(),
            "U": U_m, "L": L_m, "kappa": kappa_m,
            "H": H_m, "D": D_m,
            # Country baseline f_0 = Laplace(base_mu, base_b).  Not named
            # mu_0 / b_0: those names belong to mixture component 0 below.
            "base_mu": mu_0, "base_b": b_0,
            **{f"alpha_{k}": alpha[:, k] for k in range(K)},
            **{f"mu_{k}":    mu[:, k]    for k in range(K)},
            **{f"b_{k}":     b[:, k]     for k in range(K)},
        }))
    out = pd.concat(pieces, ignore_index=True)
    out.attrs["K"] = int(K)
    return out, baselines

def admin2_pooled_signals(market_signals: pd.DataFrame,
                            market_admin: pd.DataFrame,
                            K: int = None, kind: str = "laplace") -> pd.DataFrame:
    """Equal-weight pooled mixture of the markets of each unit-month (admin2,
    or region when ``market_admin['admin2']`` holds the region), its linear
    signals and its Monte Carlo H and D.  Used by this script and by the
    region-level design (sahel_signals.regional.region and .variants), so
    identical inputs give identical signals."""
    if K is None:
        K = int(market_signals.attrs.get("K", 2))
    work = market_signals.merge(
        market_admin[["Country", "market", "Date", "admin2"]]
          .drop_duplicates(subset=["Country", "market", "Date"]),
        on=["Country", "market", "Date"], how="left",
    ).dropna(subset=["admin2"]).copy()
    work["admin2_norm"] = work["admin2"].apply(_normalize_admin_name)

    # Pool by the HFID admin2 (admin2_norm), so that markets whose WFP
    # commune is mapped to its parent HFID department (e.g. Takieta ->
    # Mirriah) are pooled with the other markets of that department rather
    # than forming a second row for the same admin2-month.
    grp_keys = ["Country", "admin2_norm", "Date", "Year", "Month", "split"]
    summary, pooled = _pool_groups(work, grp_keys, K)
    summary.insert(1, "admin2", (work.groupby(grp_keys, sort=False)["admin2"]
                                 .agg(lambda s: "/".join(sorted(s.astype(str).unique())))
                                 .to_numpy()))
    _pooled_mc(summary, pooled, kind)
    for col in ("H_a", "D_a"):
        mcse = summary[f"{col}_mcse"]
        sd_x = float(np.nanstd(summary[col], ddof=1))
        ratio = float(np.nanmean(mcse)) / sd_x if sd_x > 0 else float("nan")
        print(f"      {col}: MC SE (S={MC.N_DRAWS}) mean={np.nanmean(mcse):.4f}, "
              f"max={np.nanmax(mcse):.4f}; cross-sectional SD={sd_x:.4f}; "
              f"noise-to-signal={ratio:.4f} "
              f"(reliability ~ {1.0 - ratio**2:.4f})")
    return summary


def _pool_groups(work: pd.DataFrame, grp_keys: list, K: int):
    """Equal-weight mixture of the market densities in each group, plus the
    linear signals (U, L, kappa) and the market averages of H and D."""
    rows = []
    pooled = []
    for key, g in work.groupby(grp_keys, sort=False):
        g = g.sort_values("market")      # fixed component order
        n_m = len(g)
        U_a = float(g["U"].mean())
        L_a = float(g["L"].mean())
        kappa_a = U_a / (U_a + L_a + 1e-12)
        H_mean = float(g["H"].mean())
        D_mean = float(g["D"].mean())

        a_cols = [f"alpha_{k}" for k in range(K)]
        m_cols = [f"mu_{k}"    for k in range(K)]
        b_cols = [f"b_{k}"     for k in range(K)]
        alphas = (g[a_cols].to_numpy(dtype=float) / n_m).reshape(-1)
        mus    = g[m_cols].to_numpy(dtype=float).reshape(-1)
        bs     = g[b_cols].to_numpy(dtype=float).reshape(-1)
        pooled.append({
            "alpha": alphas, "mu": mus, "b": bs,
            "mu_0": float(g["base_mu"].iloc[0]),
            "b_0":  float(g["base_b"].iloc[0]),
        })
        row = dict(zip(grp_keys, key))
        row.update({
            "n_markets": n_m,
            "U_a":     U_a,
            "L_a":     L_a,
            "kappa_a": kappa_a,
            "H_mean":  H_mean,
            "D_mean":  D_mean,
        })
        rows.append(row)
    return pd.DataFrame(rows), pooled


def _pooled_mc(summary: pd.DataFrame, pooled: list, kind: str = "laplace") -> None:
    """Monte Carlo H and D of the pooled mixtures (in place), with their Monte
    Carlo standard errors.  H_a and D_a enter the household regressions as
    generated regressors; the draw count (sahel_signals.mc_signals.N_DRAWS)
    keeps their simulation error small relative to their within-unit SD."""
    max_K = max(p["alpha"].size for p in pooled)
    N = len(pooled)
    A = np.zeros((N, max_K)); M = np.zeros((N, max_K)); B = np.ones((N, max_K))
    for i, p in enumerate(pooled):
        k_i = p["alpha"].size
        A[i, :k_i] = p["alpha"]; M[i, :k_i] = p["mu"]; B[i, :k_i] = p["b"]
    mu0 = np.array([p["mu_0"] for p in pooled]); b0 = np.array([p["b_0"] for p in pooled])
    unit = summary["admin2_norm"] if "admin2_norm" in summary else summary.iloc[:, 1]
    keys = MC.row_keys(summary["Country"], unit, MC.month_str(summary["Date"]))
    H, D, H_se, D_se = MC.mc_entropy_divergence(A, M, B, mu0, b0, keys, kind=kind)
    summary["H_a"] = H
    summary["D_a"] = D
    summary["H_jensen_gap"] = summary["H_a"] - summary["H_mean"]
    summary["D_jensen_gap"] = summary["D_a"] - summary["D_mean"]
    summary["H_a_mcse"] = H_se
    summary["D_a_mcse"] = D_se

def load_market_admin2(cfg) -> pd.DataFrame:
    root = Path(cfg.root)
    t = pd.read_parquet(cfg.paths.processed.test)
    if "Date" not in t.columns:
        t["Date"] = pd.to_datetime(
            dict(year=t["Year"], month=t["Month"], day=1))
    frames = [t[["Country", "market", "admin2",
                  "Year", "Month", "Date"]].assign(_src="test")]
    e_path = root / "data/processed/test_extended.parquet"
    if e_path.exists():
        e = pd.read_parquet(e_path)
        if "Date" not in e.columns:
            e["Date"] = pd.to_datetime(
                dict(year=e["Year"], month=e["Month"], day=1))
        amap = (t[["Country", "market", "admin2"]]
                .drop_duplicates()
                .dropna(subset=["admin2"]))
        e = e.merge(amap, on=["Country", "market"], how="left")
        frames.append(e[["Country", "market", "admin2",
                          "Year", "Month", "Date"]].assign(_src="ext"))
    for p in [cfg.paths.processed.train, cfg.paths.processed.validation]:
        if Path(p).exists():
            d = pd.read_parquet(p)
            if "Date" not in d.columns:
                d["Date"] = pd.to_datetime(
                    dict(year=d["Year"], month=d["Month"], day=1))
            frames.append(d[["Country", "market", "admin2",
                              "Year", "Month", "Date"]]
                           .assign(_src=Path(p).stem))
    out = pd.concat(frames, ignore_index=True)
    # admin2 from the single verified map (data/reference/market_admin.csv),
    # shared with script 14, which assigns each market to its admin2 unit
    # consistently with the WFP market files.
    amap = load_market_admin(cfg)[["Country", "market", "admin2"]]
    out = out.drop(columns="admin2").merge(amap, on=["Country", "market"], how="left")
    return out

def fit_twoway_fe_joint(df: pd.DataFrame, outcome: str,
                          predictors: list[str],
                          logit_outcome: bool = True) -> dict:
    """Two-way FE panel regression with ALL four signals jointly:

        g(Y)_{a,t} = alpha_a + gamma_t + sum_j beta_j P_j_{a,t} + eps

    Tests (a) whether each signal retains its sign and significance
    after controlling for the other three (orthogonality-in-information
    claim) and (b) joint significance of the four-signal block via
    F-test.  Admin2-clustered SE.  Natural units preserved.
    """
    need = predictors + [outcome, "admin2_norm", "Year", "Month", "Country"]
    df = df.dropna(subset=need).reset_index(drop=True).copy()
    if len(df) < 30 or df["admin2_norm"].nunique() < 3:
        return {"n": int(len(df)),
                "n_admin2": int(df["admin2_norm"].nunique()),
                "error": "insufficient rows/admin2 groups"}

    df["entity"] = df["admin2_norm"].astype(str)
    df["time"] = pd.to_datetime(dict(year=df["Year"],
                                        month=df["Month"], day=1))
    df = df.drop_duplicates(subset=["entity", "time"], keep="first")

    pdata = df.set_index(["entity", "time"]).sort_index()
    if logit_outcome:
        y = pd.Series(_logit(pdata[outcome].to_numpy()), index=pdata.index)
    else:
        y = pdata[outcome]
    X = pdata[predictors]

    if not _HAS_LINEARMODELS:
        return {"n": int(len(df)),
                "error": "linearmodels required for joint regression"}
    try:
        mod = PanelOLS(y, X,
                        entity_effects=True, time_effects=True,
                        drop_absorbed=True, check_rank=False)
        fit = mod.fit(cov_type="clustered", cluster_entity=True)
    except Exception as e:
        return {"n": int(len(df)), "error": f"PanelOLS failed: {e}"}

    try:
        # linearmodels wants restrictions as a comma-separated string:
        # "U_a = 0, H_a = 0, D_a = 0, kappa_a = 0"
        restriction = ", ".join(f"{p} = 0" for p in predictors)
        wald = fit.wald_test(formula=restriction)
        f_stat = float(wald.stat)
        f_p = float(wald.pval)
    except Exception:
        f_stat, f_p = float("nan"), float("nan")

    result = {
        "n": int(fit.nobs),
        "n_admin2": int(df["entity"].nunique()),
        "r2_within":  float(fit.rsquared_within),
        "r2_between": float(fit.rsquared_between),
        "r2_overall": float(fit.rsquared_overall),
        "f_joint":    f_stat,
        "f_joint_p":  f_p,
        "outcome_scale": "logit" if logit_outcome else "natural",
        "estimator": "linearmodels.PanelOLS joint 4-signal",
    }
    for p in predictors:
        if p in fit.params.index:
            result[f"beta_{p}"] = float(fit.params[p])
            result[f"se_{p}"]   = float(fit.std_errors[p])
            result[f"t_{p}"]    = float(fit.tstats[p])
            result[f"p_{p}"]    = float(fit.pvalues[p])
        else:
            # Absorbed by FE (degenerate within variation).
            result[f"beta_{p}"] = float("nan")
            result[f"se_{p}"]   = float("nan")
            result[f"t_{p}"]    = float("nan")
            result[f"p_{p}"]    = float("nan")
    return result

def compute_signal_vif(df: pd.DataFrame,
                         predictors: list[str]) -> pd.DataFrame:
    """VIF on the within-transformed regressors (entity + time demeaned).

    VIF_j = 1 / (1 - R^2_j)  where R^2_j is from regressing the
    within-transformed signal j on the within-transformed others.  This
    mirrors what PanelOLS actually sees after entity+time absorption.
    """
    need = predictors + ["admin2_norm", "Year", "Month"]
    df = df.dropna(subset=need).reset_index(drop=True).copy()
    df["entity"] = df["admin2_norm"].astype(str)
    df["time"] = pd.to_datetime(dict(year=df["Year"],
                                        month=df["Month"], day=1))
    df = df.drop_duplicates(subset=["entity", "time"], keep="first")

    # Iterative within-demean (entity then time) on each signal.
    # For balanced panels one pass suffices; for unbalanced, a handful
    # of passes converges.  We iterate until the max absolute change
    # falls below 1e-10 or 50 passes.
    W = df[predictors].to_numpy(dtype=float).copy()
    ent = df["entity"].to_numpy()
    tim = df["time"].to_numpy()
    for _ in range(50):
        prev = W.copy()
        for j, col in enumerate(predictors):
            W[:, j] -= pd.Series(W[:, j]).groupby(ent).transform("mean").to_numpy()
            W[:, j] -= pd.Series(W[:, j]).groupby(tim).transform("mean").to_numpy()
        if np.nanmax(np.abs(W - prev)) < 1e-10:
            break

    rows = []
    for j, col in enumerate(predictors):
        others = [k for k in range(len(predictors)) if k != j]
        X = W[:, others]
        y = W[:, j]
        X_ = sm.add_constant(X)
        try:
            r2 = sm.OLS(y, X_).fit().rsquared
        except Exception:
            r2 = float("nan")
        vif = float(1.0 / (1.0 - r2)) if np.isfinite(r2) and r2 < 1.0 \
            else float("inf")
        rows.append({"signal": col, "r2_on_others_within": float(r2),
                      "VIF": vif})
    return pd.DataFrame(rows)

def compute_signal_correlation(df: pd.DataFrame,
                                  predictors: list[str]) -> pd.DataFrame:
    """Pairwise Pearson and Spearman correlation between signals on
    the regression sample (admin2-month rows, non-NA)."""
    need = predictors
    sub = df.dropna(subset=need)[predictors]
    pear = sub.corr(method="pearson")
    spear = sub.corr(method="spearman")
    out = pd.DataFrame(index=predictors, columns=predictors, dtype=object)
    for i, a in enumerate(predictors):
        for b in predictors:
            out.loc[a, b] = (f"{pear.loc[a,b]:+.3f} / "
                               f"{spear.loc[a,b]:+.3f}")
    return out, pear, spear

def write_joint_latex_table(joint_results: list[dict],
                                predictors: list[str],
                                out_path: Path,
                                lead_max: int = 3) -> None:
    """LaTeX table: four signals entered jointly on rcsi_mean at leads
    k = 0..lead_max.  One column per lead; four rows (one per signal)
    plus a joint F-test row and a model-fit row.
    """
    pretty_sig = {
        "U_a":     r"$\mathcal{U}^{(a)}$",
        "H_a":     r"$H^{(a)}$",
        "D_a":     r"$\mathcal{D}^{(a)}$",
        "kappa_a": r"$\kappa^{(a)}$",
    }
    def _stars(p):
        if not np.isfinite(p): return ""
        if p < 0.001: return r"$^{***}$"
        if p < 0.01:  return r"$^{**}$"
        if p < 0.05:  return r"$^{*}$"
        return ""
    lead_cols = " & ".join(f"$k={k}$" for k in range(lead_max + 1))
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Joint specification with all four admin2-pooled "
        r"density signals entered simultaneously as predictors of "
        r"monthly HFID rCSI (mean) prevalence at leads "
        r"$k \in \{0,1,2,3\}$.  Two-way fixed-effects panel regression "
        r"($\mathtt{linearmodels.PanelOLS}$): "
        r"$\mathrm{logit}(\mathrm{rCSI}_{a,t+k}) = \alpha_a + "
        r"\gamma_{t+k} + \sum_j \beta_j\, P^{(j)}_{a,t} + \varepsilon$. "
        r"Admin2 and year-month fixed effects; admin2-clustered standard "
        r"errors.  If a signal's sign and significance survive the "
        r"joint specification, it carries information about household "
        r"coping not already contained in the other three signals "
        r"(orthogonality-in-information claim).  Sample: "
        r"Burkina Faso, Mali, Niger admin2 2020-10 to 2023-12, "
        r"TEST$+$EXTENDED.}",
        r"\label{tab:signals_rcsi_joint}",
        r"\begin{tabular}{l" + "r" * (lead_max + 1) + r"}",
        r"\toprule",
        r"Signal & " + lead_cols + r" \\",
        r"\midrule",
    ]
    for sig in predictors:
        cells = []
        for k in range(lead_max + 1):
            matches = [r for r in joint_results if r["lead"] == k]
            if not matches or "error" in matches[0]:
                cells.append("---")
                continue
            r = matches[0]
            beta = r.get(f"beta_{sig}", float("nan"))
            se   = r.get(f"se_{sig}",   float("nan"))
            p    = r.get(f"p_{sig}",    float("nan"))
            if not np.isfinite(beta):
                cells.append("---")
            else:
                cells.append(f"${beta:+.3f}$ ({se:.3f}){_stars(p)}")
        lines.append(f"{pretty_sig[sig]} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    f_cells = []
    r2_cells = []
    n_cells = []
    for k in range(lead_max + 1):
        matches = [r for r in joint_results if r["lead"] == k]
        if not matches or "error" in matches[0]:
            f_cells.append("---")
            r2_cells.append("---")
            n_cells.append("---")
            continue
        r = matches[0]
        f_s = r.get("f_joint", float("nan"))
        f_p = r.get("f_joint_p", float("nan"))
        r2w = r.get("r2_within", float("nan"))
        n   = r.get("n", 0)
        if np.isfinite(f_s):
            f_cells.append(f"${f_s:.2f}${_stars(f_p)}")
        else:
            f_cells.append("---")
        r2_cells.append(f"{r2w:.3f}" if np.isfinite(r2w) else "---")
        n_cells.append(f"{n:,}")
    lines.append(r"Joint $F$ (4 df) & " + " & ".join(f_cells) + r" \\")
    lines.append(r"$R^2_{\text{within}}$ & "
                   + " & ".join(r2_cells) + r" \\")
    lines.append(r"$n$ (admin2-months) & " + " & ".join(n_cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\parbox{0.95\textwidth}{\footnotesize \textit{Notes.}  "
        r"Coefficients in natural units.  Joint $F$ tests "
        r"$H_0: \beta_{\mathcal{U}} = \beta_H = \beta_{\mathcal{D}} = "
        r"\beta_\kappa = 0$ (cluster-robust).  Note that $\kappa = "
        r"\mathcal{U}/(\mathcal{U}+\mathcal{L})$ is a mechanical "
        r"function of $\mathcal{U}$ and its downside counterpart "
        r"$\mathcal{L}$, so the Pearson correlation between "
        r"$\mathcal{U}$ and $\kappa$ is structurally high "
        r"($\rho \approx 0.67$ on the regression sample); in the joint "
        r"specification $\mathcal{U}$ absorbs most of the directional "
        r"content that $\kappa$ carries in the single-regressor "
        r"specification (Table~\ref{tab:signals_rcsi_leads}).  If "
        r"$H^{(a)}$ and $\mathcal{U}^{(a)}$ retain sign and "
        r"significance here, the paper's information-independence "
        r"claim for those two signals holds (cf.\ "
        r"Table~\ref{tab:signals_corr_vif} for VIF diagnostics).  "
        r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}",
        r"\end{table}",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")

def write_correlation_vif_latex(pear: pd.DataFrame,
                                    spear: pd.DataFrame,
                                    vif: pd.DataFrame,
                                    out_path: Path) -> None:
    """LaTeX: upper = Pearson, lower = Spearman, with VIF column
    (right-most) on the regression sample."""
    pretty_sig = {
        "U_a":     r"$\mathcal{U}^{(a)}$",
        "H_a":     r"$H^{(a)}$",
        "D_a":     r"$\mathcal{D}^{(a)}$",
        "kappa_a": r"$\kappa^{(a)}$",
    }
    cols = list(pear.index)
    vif_map = dict(zip(vif["signal"], vif["VIF"]))
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Pairwise correlation between the four admin2-pooled "
        r"density signals and variance-inflation factors on the "
        r"regression sample (TEST$+$EXTENDED admin2-months with all "
        r"four signals observed).  Upper triangle: Pearson $\rho$.  "
        r"Lower triangle: Spearman $\rho$.  VIF computed on the "
        r"within-transformed regressors (entity + time demeaned), "
        r"mirroring what the joint-FE specification in Table~\ref{"
        r"tab:signals_rcsi_joint} actually sees.}",
        r"\label{tab:signals_corr_vif}",
        r"\begin{tabular}{l" + "r" * len(cols) + r"r}",
        r"\toprule",
        " & " + " & ".join(pretty_sig[c] for c in cols) + r" & VIF \\",
        r"\midrule",
    ]
    for i, a in enumerate(cols):
        cells = []
        for j, b in enumerate(cols):
            if i == j:
                cells.append(r"$1$")
            elif j > i:
                cells.append(f"${pear.loc[a,b]:+.2f}$")
            else:
                cells.append(f"${spear.loc[a,b]:+.2f}$")
        cells.append(f"{vif_map.get(a, float('nan')):.2f}")
        lines.append(f"{pretty_sig[a]} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\parbox{0.95\textwidth}{\footnotesize \textit{Notes.}  "
        r"$\mathcal{U}^{(a)}$: expected upside (log-return units); "
        r"$H^{(a)}$: predictive entropy (nats); "
        r"$\mathcal{D}^{(a)}$: KL from country baseline (nats); "
        r"$\kappa^{(a)}$: crisis tilt (dimensionless).  VIF$_j = "
        r"1 / (1 - R^2_j)$ from regressing signal $j$ on the other "
        r"three, all within-transformed.  VIF $<$ 5 indicates the "
        r"signal is not linearly explained by the others at the "
        r"admin2-month level.}",
        r"\end{table}",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")

def fit_twoway_fe(df: pd.DataFrame, outcome: str,
                    predictor: str,
                    logit_outcome: bool = True) -> dict:
    """Two-way fixed-effects panel regression using
    `linearmodels.panel.PanelOLS`:

        g(outcome)_{a,t} = alpha_a + gamma_t + beta * P_{a,t} + eps

    where g is either the identity (logit_outcome=False) or the logit
    transform for bounded [0,1] prevalence outcomes
    (logit_outcome=True).  Predictor is left in natural units:
    beta is in "outcome units per 1-unit change in predictor" and is
    therefore directly interpretable.  Standard errors clustered at
    admin2 (entity) level with linearmodels' small-sample DoF
    correction.

    Falls back to statsmodels LSDV if linearmodels is not installed.
    """
    need = [predictor, outcome, "admin2_norm", "Year", "Month", "Country"]
    df = df.dropna(subset=need).reset_index(drop=True).copy()
    if len(df) < 30 or df["admin2_norm"].nunique() < 3:
        return {"predictor": predictor, "n": int(len(df)),
                "n_admin2": int(df["admin2_norm"].nunique()),
                "error": "insufficient rows/admin2 groups"}

    df["entity"] = df["admin2_norm"].astype(str)
    df["time"] = pd.to_datetime(dict(year=df["Year"],
                                        month=df["Month"], day=1))
    df = df.drop_duplicates(subset=["entity", "time"], keep="first")

    pdata = df.set_index(["entity", "time"]).sort_index()
    if logit_outcome:
        y_raw = pdata[outcome].to_numpy()
        pdata = pdata.assign(_y=_logit(y_raw))
        y = pdata["_y"]
        outcome_scale = "logit"
    else:
        y = pdata[outcome]
        outcome_scale = "natural"
    X = pdata[[predictor]]   # raw natural units

    if _HAS_LINEARMODELS:
        try:
            mod = PanelOLS(
                y, X,
                entity_effects=True, time_effects=True,
                drop_absorbed=True, check_rank=False,
            )
            fit = mod.fit(cov_type="clustered", cluster_entity=True)
        except Exception as e:
            return {"predictor": predictor, "n": int(len(df)),
                    "error": f"PanelOLS failed: {e}"}
        return {
            "predictor": predictor,
            "n": int(fit.nobs),
            "n_admin2": int(df["entity"].nunique()),
            "beta":    float(fit.params[predictor]),
            "se":      float(fit.std_errors[predictor]),
            "t":       float(fit.tstats[predictor]),
            "p":       float(fit.pvalues[predictor]),
            "r2_within":  float(fit.rsquared_within),
            "r2_between": float(fit.rsquared_between),
            "r2_overall": float(fit.rsquared_overall),
            "outcome_scale": outcome_scale,
            "estimator": "linearmodels.PanelOLS (within, entity+time FE)",
        }

    # --- Fallback: statsmodels LSDV (no standardisation) ---
    df["ym"] = (df["Year"].astype(int) * 100
                 + df["Month"].astype(int)).astype(str)
    dummies = pd.get_dummies(
        df[["entity", "ym"]].astype(str),
        columns=["entity", "ym"],
        drop_first=True, dtype=float,
    )
    y_arr = pdata[outcome].to_numpy(dtype=float) if not logit_outcome \
        else _logit(pdata[outcome].to_numpy())
    X_full = sm.add_constant(np.column_stack(
        [df[predictor].to_numpy(), dummies.to_numpy()]))
    codes = pd.Categorical(df["entity"]).codes
    try:
        fit = sm.OLS(y_arr, X_full).fit(
            cov_type="cluster",
            cov_kwds={"groups": np.asarray(codes)},
        )
        null = sm.OLS(y_arr, sm.add_constant(
            dummies.to_numpy(dtype=float))).fit()
    except Exception as e:
        return {"predictor": predictor, "n": int(len(df)), "error": str(e)}
    return {
        "predictor": predictor,
        "n": int(len(df)),
        "n_admin2": int(df["entity"].nunique()),
        "beta": float(fit.params[1]),
        "se":   float(fit.bse[1]),
        "t":    float(fit.tvalues[1]),
        "p":    float(fit.pvalues[1]),
        "r2_within": float(fit.rsquared - null.rsquared),
        "outcome_scale": outcome_scale,
        "estimator": "statsmodels.OLS (LSDV fallback)",
    }

SIGNAL_LABEL = {
    "U_a":     r"$\mathcal{U}^{(a)}$  (upside)",
    "H_a":     r"$H^{(a)}$  (entropy)",
    "D_a":     r"$\mathcal{D}^{(a)}$  (regime dist.)",
    "kappa_a": r"$\kappa^{(a)}$  (crisis tilt)",
}

SIGNAL_COLOR = {
    "U_a":     "#C44E3F",
    "H_a":     "#205B8F",
    "D_a":     "#8B4F9F",
    "kappa_a": "#2E8B57",
}

SIGNAL_MARKER = {
    "U_a":     "o",
    "H_a":     "s",
    "D_a":     "D",
    "kappa_a": "^",
}

def _binned_mean(x, y, n_bins: int = 10):
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < n_bins * 2:
        return None
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    qs[-1] += 1e-9
    ids = np.digitize(x, qs) - 1
    ids = np.clip(ids, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = ids == b
        if m.sum() < 3:
            continue
        rows.append({
            "bin": b,
            "x_mid": float(np.mean(x[m])),
            "y_mean": float(np.mean(y[m])),
            "y_se": float(np.std(y[m]) / np.sqrt(m.sum())),
            "n": int(m.sum()),
        })
    return pd.DataFrame(rows)

def _load_ambiguity_exposure(out_path: Path) -> dict | None:
    """Read delta_H, delta_D, and the Wald-equality statistic from
    the ambiguity-exposure heterogeneity regression produced by
    ``tableS-ambiguity-exposure`` (sahel_signals.household.exposure).

    Returns ``None`` if the CSV is not present yet; the caller then
    draws a placeholder panel.  Uses the primary AE_cv specification
    (rolling-SD coefficient of variation on the pre-test window).
    """
    csv_path = (out_path.parent.parent / "tables"
                  / "tableS_ambiguity_exposure.csv")
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    spec = df[df["spec"] == "AE_cv"]
    if len(spec) == 0:
        return None

    def _get(term: str):
        r = spec[spec["term"] == term]
        if len(r) == 0:
            return None
        r = r.iloc[0]
        return (float(r["beta"]) if pd.notna(r["beta"]) else np.nan,
                  float(r["se"])   if pd.notna(r["se"])   else np.nan,
                  float(r["t"])    if pd.notna(r["t"])    else np.nan,
                  float(r["p"])    if pd.notna(r["p"])    else np.nan)

    h = _get("H_x_AE")
    d = _get("D_x_AE")
    w = _get("wald_delta_D_eq_H")
    if h is None or d is None or w is None:
        return None
    return {"delta_H": h, "delta_D": d, "wald_eq": w}

def build_figure(matched: pd.DataFrame, results: list[dict],
                   out_path: Path, lead_max: int = 3) -> None:
    """2x2 narrative figure.  Each panel answers one question:
       (a) What are the signs?  H, D positive (uncertainty drives
           coping up); kappa negative (planning absorbs pressure).
           U omitted from this panel -- not significant at h = 1,
           strongly negative only at h >= 2 (step 16 univariate table / panel c).
       (b) Which coping measure responds?  mean / max / min rCSI
           decomposition at h = 1 for H, D, kappa; H and D both
           peak on the baseline (min) prevalence, consistent with
           a precautionary floor effect.
       (c) How far ahead?  Lead-time persistence h = 1..4 for H,
           D, kappa -- different temporal dynamics, different
           channels.
       (d) Are H and D really distinct?  Knightian learnability
           test: delta_H (H x past ambiguity exposure) vs delta_D
           (D x past exposure), from scripts/68.  H habituates
           (delta_H < 0); D does not (delta_D ~ 0).  Wald rejects
           equal scaling.  This is the decisive identification
           result -- H = classical risk, D = Knightian ambiguity.

    Sign pattern (post-shift, HPO-Trial-94 MDN):
        - Positive stress channels (uncertainty + regime shift):
              H (predictive entropy), D (regime distance)
        - Negative planned-adjustment channels (directional):
              U (upside partial expectation, at h >= 2),
              kappa (crisis tilt)
    """
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["font.family"] = "DejaVu Sans"
    if _HAS_SEABORN:
        sns.set_theme(context="paper", style="ticks", font_scale=1.0)

    fig = plt.figure(figsize=(11.8, 8.8), constrained_layout=False)
    gs = fig.add_gridspec(
        2, 2,
        left=0.09, right=0.985, top=0.90, bottom=0.075,
        hspace=0.38, wspace=0.28,
    )

    r_df = pd.DataFrame(results)
    r_df = r_df[r_df["sample"] == "TEST+EXTENDED"].copy()

    def _get(pred: str, stat: str, lead: int):
        sub = r_df[(r_df["predictor"] == pred)
                      & (r_df.get("outcome_stat", "") == stat)
                      & (r_df["lead"] == lead)]
        if len(sub) == 0:
            return np.nan, np.nan
        return (float(sub["beta"].iloc[0]),
                  float(sub["se"].iloc[0]))

    # --------- Panel (a): sign pattern at k=0 and k=1 -------------
    # Post-shift + HPO, D^(a) is strongly positive (same sign as H),
    # joining H in the uncertainty + regime-shift stress channel;
    # kappa sits on the negative (planned-adjustment) side.  U is
    # omitted from this panel: contemporaneously (h = 1) its
    # confidence interval includes zero, while at h >= 2 it becomes
    # strongly negative (beta ~ -2.0, p = 0.012) -- that late-
    # emerging magnitude would otherwise compress H, D, and kappa
    # into a narrow band near zero and make h = 1 vs h = 2 markers
    # visually indistinguishable.  U's full lead-time trajectory
    # is shown in panel (c) and in the univariate table of step 16.
    ax_a = fig.add_subplot(gs[0, 0])
    signals = ["H_a", "D_a", "kappa_a"]
    y_positions = np.arange(len(signals))

    # Larger vertical offset between k=0 and k=1 markers within
    # each signal row so neighbouring markers never overlap even
    # when the coefficient values are nearly identical.
    off = 0.26
    for i, sig in enumerate(signals):
        b0, se0 = _get(sig, "mean", 0)
        b1, se1 = _get(sig, "mean", 1)
        color = SIGNAL_COLOR[sig]
        if np.isfinite(b0):
            ax_a.errorbar(
                b0, i - off, xerr=1.96 * se0,
                fmt="o", color=color, ecolor=color,
                markersize=12, mec="white", mew=1.0,
                elinewidth=1.2, capsize=3,
                # h = 1 month: signal issued at end of month t-1
                # (features are F_{t-1}-measurable) predicting
                # rCSI observed during month t.
                label=r"$h = 1$ month" if i == 0 else None,
            )
        if np.isfinite(b1):
            ax_a.errorbar(
                b1, i + off, xerr=1.96 * se1,
                fmt="D", color=color, ecolor=color,
                markersize=10, mec=color, mew=1.3,
                markerfacecolor="white",
                elinewidth=1.2, capsize=3,
                # h = 2 months: signal at end of t-1 predicting
                # rCSI during month t+1.
                label=r"$h = 2$ months" if i == 0 else None,
            )
    ax_a.axvline(0, color="#1a1a1a", lw=0.8, zorder=1)
    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels([SIGNAL_LABEL[s] for s in signals],
                            fontsize=10.2)
    ax_a.set_ylim(len(signals) - 1 + 0.55, -0.55)
    ax_a.set_xlabel(r"$\hat\beta$  on  "
                       r"$\mathrm{logit}(\mathrm{rCSI}^{\text{mean}}_{a,t+k})$",
                       fontsize=9.8)
    ax_a.grid(axis="x", alpha=0.22)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title(r"(a)  Sign pattern  "
                      r"(horizons $h = 1, 2$ months)",
                      loc="left", fontsize=11.5)
    # Legend moved to upper-right where U's positive-x region is
    # empty -- avoids crowding the kappa row at the bottom.
    ax_a.legend(frameon=False, fontsize=9.4, loc="upper right",
                   handletextpad=0.5, borderpad=0.5,
                   labelspacing=0.45)

    # --------- Panel (b): rCSI-stat decomp for H, D, kappa -------
    # Three signals: H and D on the positive (stress) side, kappa
    # on the negative (planned-adjustment) side.  Each signal shows
    # three filled markers for the three rCSI stats; the legend
    # keys marker-to-stat.  Colours match the signal (H = blue,
    # D = purple, kappa = green).  U is omitted here because it is
    # not significant at h = 1 (see panel (a)); its strong negative
    # coefficient only emerges at h >= 2, which is visible in
    # panel (c).
    ax_b = fig.add_subplot(gs[0, 1])
    sel = ["H_a", "D_a", "kappa_a"]
    # Wider vertical offsets between mean / max / min (±0.38) and
    # larger marker sizes (16) so the circle / triangle-up /
    # triangle-down shapes remain distinguishable when the three
    # beta values are tightly packed (D_a: all three between +0.10
    # and +0.20).
    stat_style = {
        "mean": dict(marker="o", y_off=0.00,  ms=16),
        "max":  dict(marker="^", y_off=-0.38, ms=17),
        "min":  dict(marker="v", y_off=+0.38, ms=17),
    }
    for i, sig in enumerate(sel):
        for stat, style in stat_style.items():
            b, se = _get(sig, stat, 0)
            if not np.isfinite(b):
                continue
            y = i + style["y_off"]
            color = SIGNAL_COLOR[sig]
            ax_b.errorbar(
                b, y, xerr=1.96 * se,
                fmt=style["marker"],
                color=color, ecolor=color,
                markersize=style["ms"],
                mec="white", mew=1.0,
                markerfacecolor=color,
                elinewidth=1.2, capsize=3,
                label=stat if i == 0 else None,
            )
    ax_b.axvline(0, color="#1a1a1a", lw=0.8, zorder=1)
    ax_b.set_yticks(np.arange(len(sel)))
    ax_b.set_yticklabels([SIGNAL_LABEL[s] for s in sel],
                            fontsize=10.0)
    ax_b.set_ylim(len(sel) - 0.35, -0.65)  # invert + pad for ±0.38 offset
    ax_b.set_xlabel(r"$\hat\beta$  on  "
                       r"$\mathrm{logit}(\mathrm{rCSI}^{\text{stat}}_{a,t})$",
                       fontsize=9.8)
    ax_b.grid(axis="x", alpha=0.22)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_title(r"(b)  rCSI stat decomposition  "
                      r"(at $h = 1$ month)",
                      loc="left", fontsize=11.5)
    # Legend in upper-left (H is positive so its left side is
    # empty); padded and using a larger markerscale so each
    # shape is clearly legible in the legend key.
    ax_b.legend(frameon=False, fontsize=9.4, loc="upper left",
                   handletextpad=0.6, borderpad=0.5,
                   labelspacing=0.55, markerscale=1.0,
                   title="rCSI stat", title_fontsize=9.0)

    # --------- Panel (c): lead-time persistence (H, kappa) -------
    ax_c = fig.add_subplot(gs[1, 0])
    for sig in sel:
        sub = r_df[(r_df["predictor"] == sig)
                      & (r_df.get("outcome_stat", "") == "mean")
                      ].sort_values("lead")
        if len(sub) == 0:
            continue
        ks = sub["lead"].to_numpy(dtype=float)
        betas = sub["beta"].to_numpy(dtype=float)
        ses = sub["se"].to_numpy(dtype=float)
        color = SIGNAL_COLOR[sig]
        ax_c.plot(ks, betas, "-o", color=color, lw=2.2, ms=8.0,
                     mec="white", mew=0.9,
                     label=SIGNAL_LABEL[sig])
        ax_c.fill_between(ks,
                             betas - 1.96 * ses,
                             betas + 1.96 * ses,
                             color=color, alpha=0.18)
    ax_c.axhline(0, color="#1a1a1a", lw=0.8, zorder=1)
    # Relabel as forecast horizon h = k + 1 months.  The MDN is
    # trained on features F_{t-1}-measurable (see engineer_features
    # yaml: contemporaneous_price_features = []), so the signal at
    # row t is a ONE-STEP-AHEAD forecast of r_t issued at end of
    # t-1.  Therefore even "lead k = 0" (signal vs. rCSI_t) has
    # 1 month of operational lead baked in: h = k + 1.
    ax_c.set_xticks(range(lead_max + 1))
    ax_c.set_xticklabels(
        [f"{k + 1}" for k in range(lead_max + 1)],
        fontsize=10.0,
    )
    ax_c.set_xlabel(r"forecast horizon  $h$  (months)",
                       fontsize=9.8)
    ax_c.set_ylabel(r"$\hat\beta$  on  "
                       r"$\mathrm{logit}(\mathrm{rCSI}^{\text{mean}}_{a,t+k})$",
                       fontsize=9.8)
    ax_c.grid(alpha=0.22)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_title("(c)  Lead-time persistence",
                      loc="left", fontsize=11.5)
    ax_c.legend(frameon=False, fontsize=9.2, loc="upper right",
                   handletextpad=0.4, borderpad=0.4)

    # --------- Panel (d): Knightian learnability test ------------
    # Horizontal bars for delta_H and delta_D from the ambiguity-
    # exposure heterogeneity regression (sahel_signals.household.exposure).  The
    # Klibanoff-Marinacci-Mukerji / Epstein-Schneider learnability
    # criterion separates classical risk (learnable: past volatility
    # exposure attenuates the response) from Knightian ambiguity
    # (not learnable: response is invariant to past exposure).  The
    # observed delta_H < 0 and delta_D ~ 0, with a Wald test
    # rejecting their equality, identifies H and D as distinct
    # uncertainty primitives -- not two measures of the same thing.
    ax_d = fig.add_subplot(gs[1, 1])
    expo = _load_ambiguity_exposure(out_path)
    if expo is None:
        ax_d.text(0.5, 0.5,
                     "Panel (d) requires the\n"
                     "ambiguity-exposure regression table,\n"
                     "which is not part of this package.",
                     transform=ax_d.transAxes,
                     ha="center", va="center", fontsize=10.0,
                     color="0.35", family="monospace")
        ax_d.set_axis_off()
    else:
        # Colours match panels (a)-(c): blue = H, purple = D.
        # Order: H on top (risk, habituates), D below (ambiguity,
        # persists), so the eye travels from learnable to
        # non-learnable as it descends.
        bH, sH, _, pH = expo["delta_H"]
        bD, sD, _, pD = expo["delta_D"]
        _, _, wald_chi2, wald_p = expo["wald_eq"]

        order = [
            ("H", bH, sH, pH, SIGNAL_COLOR["H_a"],
                 r"$\delta_H$:  $H \times$ past exposure" "\n"
                 r"(risk habituates)"),
            ("D", bD, sD, pD, SIGNAL_COLOR["D_a"],
                 r"$\delta_\mathcal{D}$:  "
                 r"$\mathcal{D} \times$ past exposure" "\n"
                 r"(ambiguity persists)"),
        ]
        y_pos = np.arange(len(order))
        for y, (_, b, se, p, color, _label) in zip(y_pos, order):
            ax_d.barh(y, b, height=0.48, color=color,
                         edgecolor="white", linewidth=0.8,
                         alpha=0.90, zorder=2)
            ax_d.errorbar(b, y, xerr=1.96 * se,
                             fmt="none", ecolor="#222",
                             elinewidth=1.3, capsize=4, zorder=3)
            if p < 0.001:
                sig_tag = r"$^{\ast\ast\ast}$"
            elif p < 0.01:
                sig_tag = r"$^{\ast\ast}$"
            elif p < 0.05:
                sig_tag = r"$^{\ast}$"
            else:
                sig_tag = r"  (n.s.)"
            # Place the text label on the far side of the error bar
            # from zero, so the axis stays uncluttered near x = 0.
            x_label = b + 1.96 * se + 0.008 if b >= 0 else \
                        b - 1.96 * se - 0.008
            ha = "left" if b >= 0 else "right"
            ax_d.text(x_label, y,
                         f"{b:+.3f}{sig_tag}",
                         ha=ha, va="center",
                         fontsize=9.4, color="#222")

        ax_d.axvline(0, color="#1a1a1a", lw=0.9, zorder=1)
        ax_d.set_yticks(y_pos)
        ax_d.set_yticklabels([lbl for _, _, _, _, _, lbl in order],
                                fontsize=9.4)
        ax_d.invert_yaxis()
        ax_d.set_xlabel(r"$\hat\delta$  (interaction with "
                           r"$z$-scored past exposure, AE$_\mathrm{cv}$)",
                           fontsize=9.6)
        ax_d.grid(axis="x", alpha=0.22)
        ax_d.spines["top"].set_visible(False)
        ax_d.spines["right"].set_visible(False)
        # Symmetric x-limits padded enough for the text labels.
        xmax_needed = max(
            abs(bH) + 1.96 * sH, abs(bD) + 1.96 * sD) + 0.055
        ax_d.set_xlim(-xmax_needed, xmax_needed)
        # Wald annotation, bottom-right corner of the panel.
        ax_d.text(0.98, 0.06,
                     r"Wald  $H_0:\ \delta_\mathcal{D} = \delta_H$  "
                     r"rejected  "
                     rf"($\chi^2 = {wald_chi2:.1f}$, "
                     rf" $p = {wald_p:.3f}$)",
                     transform=ax_d.transAxes,
                     ha="right", va="bottom", fontsize=8.6,
                     color="#222", style="italic",
                     bbox=dict(boxstyle="round,pad=0.35",
                                 facecolor="white",
                                 edgecolor="#c0c0c0",
                                 linewidth=0.6))

    ax_d.set_title(
        r"(d)  Knightian identification: risk habituates, "
        r"ambiguity persists",
        loc="left", fontsize=11.5)

    # Figure-level headline.
    fig.text(0.09, 0.955,
                "Density signals predict household coping with a "
                "consumption-smoothing footprint",
                fontsize=12.5, ha="left", va="top")

    _ = matched  # binned scatter moved to SI; matched kept for API
                   # back-compat with callers of build_figure
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    fig.savefig(out_path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

def write_latex_table(results: list[dict], out_path: Path,
                         lead_max: int = 3) -> None:
    order = ["U_a", "H_a", "D_a", "kappa_a"]
    pretty_sig = {
        "U_a":     r"$\mathcal{U}^{(a)}$",
        "H_a":     r"$H^{(a)}$",
        "D_a":     r"$\mathcal{D}^{(a)}$",
        "kappa_a": r"$\kappa^{(a)}$",
    }
    pretty_samp = {
        "TEST":          "Test",
        "EXTENDED":      "Extended",
        "TEST+EXTENDED": "Test $+$ Extended",
    }
    def _stars(p):
        if not np.isfinite(p): return ""
        if p < 0.001: return r"$^{***}$"
        if p < 0.01:  return r"$^{**}$"
        if p < 0.05:  return r"$^{*}$"
        return ""

    lead_cols = " & ".join(f"$k={k}$" for k in range(lead_max + 1))
    pretty_stat = {
        "mean": "mean",
        "max":  "max (peak-day)",
        "min":  "min (baseline)",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Lead-time validation of the admin2-pooled density "
        r"signals against monthly HFID rCSI prevalence (reduced "
        r"Coping Strategy Index, crisis-or-above population share), "
        r"for the three within-month daily aggregations: mean "
        r"(typical stress), max (peak-day stress), min (baseline "
        r"stress).  Two-way fixed-effects panel regression "
        r"($\mathtt{linearmodels.PanelOLS}$) on admin2-month rows: "
        r"$\mathrm{logit}(\mathrm{rCSI}^{stat}_{a,t+k}) = \alpha_a + "
        r"\gamma_{t+k} + \beta\,P_{a,t} + \varepsilon$, with admin2 "
        r"and year-month fixed effects and admin2-clustered standard "
        r"errors.  Predictor $P$ is the admin2-pooled signal at "
        r"month $t$ in NATURAL units (no z-standardisation); "
        r"$\hat\beta$ is the change in $\mathrm{logit}(\mathrm{rCSI})$ "
        r"per 1-unit change in $P$.  Sample: Burkina Faso, Mali, "
        r"Niger admin2 2020-10 to 2023-12, TEST$+$EXTENDED.}",
        r"\label{tab:signals_rcsi_leads}",
        r"\begin{tabular}{llr" + "r" * (lead_max + 1) + r"}",
        r"\toprule",
        r"Signal & rCSI stat & $n$ (min) & " + lead_cols + r" \\",
        r"\midrule",
    ]
    samp = "TEST+EXTENDED"
    for sig in order:
        for stat in ["mean", "max", "min"]:
            rows_k = {}
            n_min = None
            for k in range(lead_max + 1):
                matches = [r for r in results
                            if r.get("predictor") == sig
                            and r.get("lead") == k
                            and r.get("sample") == samp
                            and r.get("outcome_stat") == stat]
                if not matches:
                    rows_k[k] = None
                    continue
                r = matches[0]
                if "error" in r or not np.isfinite(r.get("beta", np.nan)):
                    rows_k[k] = None
                    continue
                rows_k[k] = r
                n_min = r["n"] if n_min is None else min(n_min, r["n"])
            if all(v is None for v in rows_k.values()):
                continue
            cells = []
            for k in range(lead_max + 1):
                r = rows_k[k]
                if r is None:
                    cells.append("---")
                    continue
                cells.append(
                    f"${r['beta']:+.3f}$ ({r['se']:.3f}){_stars(r['p'])}"
                )
            lines.append(
                f"{pretty_sig[sig]} & {pretty_stat[stat]} & "
                f"{n_min if n_min is not None else '---'} & "
                + " & ".join(cells) + r" \\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\parbox{0.95\textwidth}{\footnotesize \textit{Notes.}  "
        r"rCSI is the HFID \texttt{rcsi\_rt\_mean}: monthly admin2 "
        r"prevalence of households at crisis-or-above reduced Coping "
        r"Strategy Index ($\geq 19$), from WFP-mVAM phone surveys "
        r"(Rabier et al.\ 2025).  7-day recall $\Rightarrow$ "
        r"outcome is contemporaneous with the signal month; lead $k$ "
        r"months measures persistence.  "
        r"$\mathcal{U}^{(a)} = \mathbb{E}_{\bar f^{(a)}}[r^+]$ "
        r"(expected upside, log-return units); "
        r"$H^{(a)} = H[\bar f^{(a)}]$ (predictive entropy, nats); "
        r"$\mathcal{D}^{(a)} = \mathrm{KL}(\bar f^{(a)}\|f_0)$ "
        r"(regime distance, nats); "
        r"$\kappa^{(a)} = \mathcal{U}^{(a)}/(\mathcal{U}^{(a)}+"
        r"\mathcal{L}^{(a)})$ (crisis tilt, dimensionless).  "
        r"All computed on the admin2-pooled Laplace mixture "
        r"$\bar f^{(a)}_t(r) = |\mathcal{M}_a|^{-1}\sum_{m} f^{(m)}_t(r)$.  "
        r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}",
        r"\end{table}",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")

def main():
    setup_logging()
    cfg = load_config()
    root = Path(cfg.root)
    out_dir = root / "outputs"
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass

    print("=" * 78)
    print("  Four admin2-pooled signals vs HFID rCSI household coping.")
    print("  Outcome: logit(rcsi_rt_mean) -- prevalence in [0,1] is")
    print("    bounded; logit transform addresses saturation.")
    print("  Predictors in NATURAL UNITS (no z-standardisation): beta")
    print("    reads as 'effect of a 1-unit change in the signal.'")
    print("  Regressions at leads k = 0, 1, 2, 3.")
    print("=" * 78)

    splits = load_splits(cfg)
    art = load_mdn(cfg, h=1)
    print(f"  Splits: {', '.join(splits.keys())}")
    print(f"  MDN loaded: {len(art['features'])} features")

    print("\n  [1/6]  Market-level signals...")
    market_signals, _ = market_level_signals(cfg, splits, art)

    market_csv = out_dir / "tables" / "food_price_signals_market_by_row.csv"
    (market_signals
      .drop(columns=[c for c in market_signals.columns
                      if c.startswith("alpha_") or c.startswith("mu_")
                      or c.startswith("b_")])
      .to_csv(market_csv, index=False, float_format="%.6g"))
    print(f"  saved: {market_csv}")

    print("\n  [2/6]  Admin2 density pooling + pooled signals...")
    market_admin = load_market_admin2(cfg)
    admin2_signals = admin2_pooled_signals(market_signals, market_admin)
    print(f"  admin2-months: {len(admin2_signals):,}")
    admin2_csv = out_dir / "tables" / "food_price_signals_admin2_by_month.csv"
    admin2_signals.to_csv(admin2_csv, index=False, float_format="%.6g")
    print(f"  saved: {admin2_csv}")

    print("\n  [3/6]  Loading outcomes and joining...")
    hfid_out = load_hfid_outcomes(cfg)
    ch_out = load_ch_share35(cfg)
    print(f"  HFID rows:  {len(hfid_out):,}")
    print(f"  CH rows:    {len(ch_out):,}")
    matched = join_outcomes(admin2_signals, hfid_out, ch_out)
    for c in ["fcs_rt_mean", "rcsi_rt_mean", "share35",
              "ipc_phase_ipcch", "ipc_phase_fews"]:
        n = matched[c].notna().sum() if c in matched.columns else 0
        pct = (n / len(matched) * 100) if len(matched) else 0.0
        print(f"    {c:<18}  {n:>5d} non-NA  ({pct:5.1f}%)")

    # Keep only TEST + EXTENDED for regression
    mte = matched[matched["split"].isin(["test", "extended"])].copy()
    print(f"\n  TEST+EXTENDED admin2-months: {len(mte):,}")

    print("\n  [4/6]  Lead-time regressions "
          "(FE OLS on rCSI mean/max/min; admin2-clustered SEs)")
    predictors = ["U_a", "H_a", "D_a", "kappa_a"]
    rcsi_stats = ["mean", "max", "min"]
    lead_max = 3
    leads = list(range(lead_max + 1))
    samples = [
        ("TEST",          mte[mte["split"] == "test"]),
        ("EXTENDED",      mte[mte["split"] == "extended"]),
        ("TEST+EXTENDED", mte),
    ]
    results = []
    for stat in rcsi_stats:
        print(f"\n  @@@@@@  outcome stat = rcsi_{stat}  @@@@@@")
        for k in leads:
            outcome = f"rcsi_{stat}_lead_{k}"
            print(f"\n  ==== {stat.upper()} lead k = {k}  "
                  f"(logit(rcsi_{stat}_{{t+{k}}}))  ====")
            for label, sub in samples:
                if len(sub.dropna(subset=[outcome])) < 30:
                    continue
                for pred in predictors:
                    res = fit_twoway_fe(sub, outcome, pred,
                                         logit_outcome=True)
                    res["outcome"] = outcome
                    res["outcome_stat"] = stat
                    res["sample"] = label
                    res["lead"] = k
                    results.append(res)
                    if "error" in res:
                        continue
                    if label != "TEST+EXTENDED":
                        continue
                    stars = ("***" if res['p'] < 0.001 else "** "
                             if res['p'] < 0.01 else "*  "
                             if res['p'] < 0.05 else "   ")
                    r2w = res.get('r2_within', float('nan'))
                    print(f"    [{label}]  pred={pred:<7}  "
                          f"n={res['n']:>4}  adm2={res['n_admin2']:>3}  "
                          f"beta={res['beta']:+.4f}  SE={res['se']:.4f}  "
                          f"p={res['p']:.2g}{stars}  "
                          f"R2w={r2w:.4f}")

    res_df = pd.DataFrame(results)
    reg_csv = out_dir / "tables" / "food_price_signals_ipc_regression.csv"
    res_df.to_csv(reg_csv, index=False, float_format="%.6g")
    reg_tex = out_dir / "tables" / "food_price_signals_ipc_regression.tex"
    write_latex_table(results, reg_tex, lead_max=lead_max)

    # --- Joint 4-signal specification (orthogonality-in-information) -
    # Signals enter together; a signal that keeps its sign and
    # significance after controlling for the other three carries
    # information the others do not.  Focus on rcsi_mean, TEST+EXTENDED.
    print("\n  [5/6]  Joint 4-signal FE regression on rcsi_mean "
          "(TEST+EXTENDED)")
    joint_results = []
    for k in leads:
        outcome = f"rcsi_mean_lead_{k}"
        sub = mte.dropna(subset=[outcome] + predictors)
        if len(sub) < 50:
            print(f"    k={k}: insufficient rows ({len(sub)}), skipping")
            continue
        jr = fit_twoway_fe_joint(
            sub, outcome, predictors=predictors, logit_outcome=True,
        )
        jr["outcome"] = outcome
        jr["outcome_stat"] = "mean"
        jr["sample"] = "TEST+EXTENDED"
        jr["lead"] = k
        joint_results.append(jr)
        if "error" in jr:
            print(f"    k={k}:  ERROR: {jr['error']}")
            continue
        print(f"    k={k}  n={jr['n']:>4}  adm2={jr['n_admin2']:>3}  "
              f"R2w={jr['r2_within']:.4f}  "
              f"F={jr['f_joint']:.2f} (p={jr['f_joint_p']:.2g})")
        for p in predictors:
            b = jr.get(f"beta_{p}")
            se = jr.get(f"se_{p}")
            pp = jr.get(f"p_{p}")
            if b is None or not np.isfinite(b):
                continue
            stars = ("***" if pp < 0.001 else "** "
                     if pp < 0.01 else "*  "
                     if pp < 0.05 else "   ")
            print(f"         {p:<7}  beta={b:+.4f}  SE={se:.4f}  "
                  f"p={pp:.2g}{stars}")

    joint_df = pd.DataFrame(joint_results)
    joint_csv = (out_dir / "tables"
                   / "food_price_signals_joint_regression.csv")
    joint_df.to_csv(joint_csv, index=False, float_format="%.6g")
    joint_tex = (out_dir / "tables"
                   / "food_price_signals_joint_regression.tex")
    write_joint_latex_table(joint_results, predictors, joint_tex,
                                lead_max=lead_max)
    print(f"\n  Saved joint regression:  {joint_csv}")
    print(f"                             {joint_tex}")

    # --- Correlation matrix + VIF on the regression sample -----------
    print("\n  [6/6]  Signal correlation + VIF (regression sample)")
    corr_sample = mte.dropna(subset=predictors
                              + ["rcsi_mean_lead_0",
                                   "admin2_norm", "Year", "Month"])
    _, pear, spear = compute_signal_correlation(corr_sample, predictors)
    vif = compute_signal_vif(corr_sample, predictors)
    print("  Pearson correlation:")
    for a in predictors:
        line = "    " + f"{a:<8}"
        for b in predictors:
            line += f"  {pear.loc[a,b]:+.3f}"
        print(line)
    print("  VIF (within-transformed):")
    for _, r in vif.iterrows():
        print(f"    {r['signal']:<8}  VIF = {r['VIF']:.2f}  "
              f"(R^2 on others = {r['r2_on_others_within']:.3f})")
    corr_csv = out_dir / "tables" / "food_price_signals_correlation.csv"
    pear.to_csv(corr_csv, float_format="%.6g")
    spear_csv = (out_dir / "tables"
                   / "food_price_signals_correlation_spearman.csv")
    spear.to_csv(spear_csv, float_format="%.6g")
    vif_csv = out_dir / "tables" / "food_price_signals_vif.csv"
    vif.to_csv(vif_csv, index=False, float_format="%.6g")
    corr_tex = (out_dir / "tables"
                  / "food_price_signals_correlation_vif.tex")
    write_correlation_vif_latex(pear, spear, vif, corr_tex)
    print(f"\n  Saved correlation:  {corr_csv}")
    print(f"                      {spear_csv}")
    print(f"                      {vif_csv}")
    print(f"                      {corr_tex}")

    fig_path = out_dir / "figures" / "fig_7_food_price_signals.pdf"
    build_figure(mte, results, fig_path, lead_max=lead_max)

    print(f"\n  Saved figure:  {fig_path}")
    print(f"  Saved tables:  {reg_csv}")
    print(f"                 {reg_tex}  (LaTeX)")

    # Paper-ready takeaway: β by lead, per (signal, outcome_stat)
    # on TEST+EXTENDED.  One block per outcome stat (mean/max/min).
    tag = {"U_a": "U", "H_a": "H", "D_a": "D", "kappa_a": "kappa"}
    for stat in rcsi_stats:
        print(f"\n  Paper-ready: β by lead -- rcsi_{stat}  "
              f"(TEST+EXTENDED):")
        header = "    " + f"{'signal':<8}" + "".join(
            f"  k={k:<5}" for k in leads)
        print(header)
        for pred in predictors:
            line = "    " + f"{tag[pred]:<8}"
            for k in leads:
                sub = res_df[(res_df["predictor"] == pred)
                              & (res_df["lead"] == k)
                              & (res_df.get("outcome_stat", "") == stat)
                              & (res_df["sample"] == "TEST+EXTENDED")]
                if len(sub) == 0 or not np.isfinite(sub["beta"].iloc[0]):
                    line += "   n/a   "
                    continue
                r = sub.iloc[0]
                stars = ("***" if r['p'] < 0.001 else "**"
                         if r['p'] < 0.01 else "*"
                         if r['p'] < 0.05 else "")
                line += f"  {r['beta']:+6.4f}{stars:<3}"
            print(line)

    # Consumption-smoothing interpretation summary:
    #   H predicts stress coping (rCSI up when uncertain) -> positive beta
    #   U, D, kappa are anticipated signals -> households plan, not cope
    #   Effect should be larger on rcsi_max (peak-day stress) than min.
    print("\n  Interpretation summary (lead 0, rcsi_mean, TEST+EXTENDED):")
    print("    Under Deaton (1991) / Dercon (2002) consumption-smoothing:")
    print("    - H (uncertainty)             expected POSITIVE: uncertainty drives stress coping")
    print("    - U, D, kappa (anticipated)   expected NEGATIVE: households adjust via non-rCSI channels")
    for pred in predictors:
        r = res_df[(res_df["predictor"] == pred)
                    & (res_df["lead"] == 0)
                    & (res_df.get("outcome_stat", "") == "mean")
                    & (res_df["sample"] == "TEST+EXTENDED")]
        if len(r) and np.isfinite(r["beta"].iloc[0]):
            rr = r.iloc[0]
            sign = "+" if rr["beta"] > 0 else "-"
            print(f"    {tag[pred]:<8}:  beta = {rr['beta']:+.4f}  "
                  f"(p = {rr['p']:.2g})  sign = {sign}")

if __name__ == "__main__":
    main()
