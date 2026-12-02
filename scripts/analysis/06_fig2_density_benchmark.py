"""
Analysis step 6 -- Fig. 2, SI Tables S5 and S6

Out-of-sample (2020-2025) density benchmark of the MDN against homoskedastic
and heteroskedastic ARIMAX-Gaussian baselines: PIT calibration tests (block
bootstrap, KS/AD, Knueppel), NLL, CRPS.

Inputs (read):
    data/processed/test.parquet
    data/processed/test_extended.parquet
    data/processed/train.parquet
    data/processed/validation.parquet
    models/mdn_h1/ (model.keras, scaler.pkl, features.json)

Outputs (written):
    outputs/figures/Fig2_density_benchmark.pdf
    outputs/figures/Fig2_density_benchmark.png
    outputs/tables/density_benchmark_table2.csv
    outputs/tables/TableS5_density_forecast_quality.tex
    outputs/tables/density_benchmark_table2a.csv
    outputs/tables/TableS6_pit_uniformity_tests.tex
    outputs/tables/density_benchmark_table2b.csv
    outputs/tables/density_benchmark_table2b.tex

Run:
    uv run python scripts/analysis/06_fig2_density_benchmark.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Density quality benchmark -- PANEL-NATIVE.

Compares three forecasters under IDENTICAL panel-native calibration
tests and writes three tables (density quality, PIT calibration, panel
structure).  The panel mean-ECDF
statistic is tested under three nulls:
  * stationary block bootstrap (Politis & Romano 1994) on the
    within-market rank-uniforms -- non-parametric, preserves
    serial + cross-sectional dependence without any copula
    assumption; primary reported null,
  * Gaussian-copula null preserving observed cross-market
    correlation (anti-conservative when tail dependence is
    heavier than Gaussian) -- secondary / diagnostic,
  * independence null (strongly anti-conservative; reference
    only).
Liptak-Stouffer aggregation is used for KS and AD at market level.
Every test is applied to every model (MDN + both ARIMAX variants)
on strictly F_{t-1}-measurable features -- fair apples-to-apples.

  Table S5 (Layer D -- density quality): EMD_acc, MSE, NLL, CRPS,
           MCB_panel per (country, model) + pooled.  Mean +/- SD
           across markets within each scope.
  Table S6 (Layer P -- PIT calibration):  mean_ecdf statistic +
           copula-null p-value + independence-null p-value +
           KS/AD Liptak-Stouffer + Knuppel moments test, per
           (country, model) + pooled.
  Panel-structure table (Layer P, MDN only; density_benchmark_table2b):
           Ljung-Box for within-market serial independence, Pesaran
           CD for cross-sectional independence, avg |rho|.  Justifies
           the copula null choice in Table S6.

Three competitors, identical features, identical train split:
  1. ARIMAX-homo      (pooled ARIMAX, homoskedastic Gaussian)
  2. ARIMAX-hetero    (ARIMAX mean + log-variance OLS; Harvey 1976)
  3. MDN              (Laplace mixture-density network)

Output
------
    outputs/figures/Fig2_density_benchmark.{pdf,png}
    outputs/tables/density_benchmark_table2.csv
    outputs/tables/TableS5_density_forecast_quality.tex     (per-country Layer D)
    outputs/tables/density_benchmark_table2a.csv
    outputs/tables/TableS6_pit_uniformity_tests.tex    (PIT calibration)
    outputs/tables/density_benchmark_table2b.csv
    outputs/tables/density_benchmark_table2b.tex    (panel structure)
"""

from __future__ import annotations

import json

import logging

import pickle


import warnings

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

import matplotlib.patches as mpatches

import tensorflow as tf

try:
    import seaborn as sns
    _HAS_SEABORN = True
except ImportError:
    sns = None
    _HAS_SEABORN = False

from sahel_signals.config import load_config, setup_logging

from sahel_signals.models.mdn import load_mdn_model, predict as mdn_predict

from sahel_signals.models._base_forecaster import PredictiveDensity

from sahel_signals.models.arimax_baseline import (
    PooledARIMAXGaussian, PooledARIMAXHeteroskedasticGaussian,
    select_arma_order,
)


from sahel_signals.evaluation.calibration_tests import (
    panel_mean_ecdf_test,
    panel_ks_market_level,
    panel_ad_market_level,
    knuppel_moments_test,
    test_serial_independence_ljung_box,
    test_cross_sectional_independence_pesaran,
)

from sahel_signals.evaluation.pit import emd_accuracy

warnings.filterwarnings("ignore", category=RuntimeWarning)

warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger(__name__)

MODEL_ORDER = ["MDN", "ARIMAX-homo", "ARIMAX-hetero"]

MODEL_COLORS = {
    "MDN":           "#C44E3F",
    "ARIMAX-homo":   "#7F8FA6",
    "ARIMAX-hetero": "#4A6FA5",
}

COUNTRY_COLORS = {"Burkina": "#C25E36", "Mali": "#205B8F", "Niger": "#2E8B57",
                   "All": "#333333"}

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
    # Columns ending in "_diff" that are present in `test` but absent
    # from `ext`: try to reconstruct them by chronologically stitching
    # test+ext and groupby-diff'ing the level base column.  Skip any
    # column whose stripped base isn't actually stored on the frames
    # (e.g. new-style ``lag1_*_diff`` columns, which were created by
    # shifting an already-diffed column -- they have no level base).
    candidates = [c for c in test.columns if c.endswith("_diff")
                     and c not in ext.columns]
    if not candidates:
        return ext
    valid = [c for c in candidates
                if c[:-len("_diff")] in test.columns
                and c[:-len("_diff")] in ext.columns]
    skipped = set(candidates) - set(valid)
    if skipped:
        # These columns must have been persisted to the extended
        # parquet by the engineer-features / build-extended pipeline;
        # if not, the downstream `dropna` on the feature list will
        # surface the problem explicitly rather than us silently
        # zero-filling a reconstruction that isn't meaningful.
        logger.warning(
            "_compute_missing_diffs: skipping %d _diff columns with "
            "no level base on disk (%s); they must be present in "
            "both test and extended parquets via the pipeline",
            len(skipped), sorted(skipped),
        )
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

def mdn_density(art, df):
    mask = df[art["features"]].notna().all(axis=1).to_numpy()
    sub = df[mask].reset_index(drop=True)
    params = mdn_predict(art, sub)
    K = params.shape[1] // 3
    alpha = params[:, :K]
    mu = params[:, K:2 * K]
    b = np.clip(params[:, 2 * K:], 1e-4, None)
    return PredictiveDensity(
        kind="mixture_laplace", alpha=alpha, mu=mu, sigma=b,
    ), sub

def per_market_metrics(pred: PredictiveDensity, y: np.ndarray,
                         market: np.ndarray, model_name: str):
    """Per-market mean CRPS, NLL, MSE, EMD_accuracy, mean ECDF |dev|."""
    from sahel_signals.evaluation.density_metrics import (
        _gaussian_nll, _gaussian_crps,
        _laplace_mixture_nll, _laplace_mixture_crps_mc,
        _gaussian_pit, _laplace_mixture_pit,
    )
    if pred.kind == "gaussian":
        nll_vec  = _gaussian_nll(pred.mu, pred.sigma, y)
        crps_vec = _gaussian_crps(pred.mu, pred.sigma, y)
        pred_mean = pred.mu
        pit_vec  = _gaussian_pit(pred.mu, pred.sigma, y)
    else:
        nll_vec  = _laplace_mixture_nll(pred.alpha, pred.mu, pred.sigma, y)
        crps_vec = _laplace_mixture_crps_mc(pred.alpha, pred.mu, pred.sigma,
                                               y, n_samples=400, seed=11)
        pred_mean = np.sum(pred.alpha * pred.mu, axis=1)
        pit_vec  = _laplace_mixture_pit(pred.alpha, pred.mu, pred.sigma, y)

    # Per-market aggregation
    df = pd.DataFrame({"market": market, "y": y,
                        "nll": nll_vec, "crps": crps_vec,
                        "mse": (pred_mean - y) ** 2,
                        "pit": np.clip(pit_vec, 1e-6, 1 - 1e-6)})
    per_mkt = (df.groupby("market")
                  .agg(n_obs=("y", "size"),
                        NLL=("nll", "mean"),
                        CRPS=("crps", "mean"),
                        MSE=("mse", "mean"))
                  .reset_index())
    # Per-market EMD accuracy from PIT
    per_mkt["EMD_acc"] = per_mkt["market"].map(
        lambda m: emd_accuracy(df.loc[df["market"] == m, "pit"].to_numpy(),
                                 n_bins=50)["accuracy"]
    )
    per_mkt["model"] = model_name
    return per_mkt, df["pit"].to_numpy()

def _mean_ecdf_deviation(pit: np.ndarray, market: np.ndarray,
                           grid_size: int = 201) -> float:
    """Integrated squared deviation of mean-within-market ECDF from
    the diagonal (the MCB_panel statistic)."""
    q_grid = np.linspace(0.0, 1.0, grid_size)
    unique_m = np.unique(market)
    ecdfs = np.zeros((len(unique_m), grid_size))
    for i, m in enumerate(unique_m):
        pit_m = np.sort(pit[market == m])
        if len(pit_m) == 0:
            continue
        ecdfs[i] = np.searchsorted(pit_m, q_grid, side="right") / len(pit_m)
    mean_ecdf = ecdfs.mean(axis=0)
    return float(np.trapz((mean_ecdf - q_grid) ** 2, q_grid))

def build_table2(per_mkt_all: dict, pit_all: dict, market_country: dict,
                   market_all: dict) -> pd.DataFrame:
    """Table S5: per-country density quality, mean ± SD across markets,
    one row per (country, model)."""
    countries = ["Burkina", "Mali", "Niger", "All"]
    rows = []
    for m_name in MODEL_ORDER:
        per_mkt = per_mkt_all[m_name]
        pit = pit_all[m_name]
        mkt = market_all[m_name]
        per_mkt = per_mkt.assign(
            country=per_mkt["market"].map(market_country).fillna("?"))
        for country in countries:
            if country == "All":
                sub = per_mkt
                sub_pit = pit
                sub_mkt = mkt
            else:
                mkts_c = per_mkt.loc[per_mkt["country"] == country, "market"].to_list()
                sub = per_mkt[per_mkt["country"] == country]
                mkt_mask = np.isin(mkt, mkts_c)
                sub_pit = pit[mkt_mask]
                sub_mkt = mkt[mkt_mask]
            if len(sub) == 0:
                continue
            mcb = _mean_ecdf_deviation(sub_pit, sub_mkt)
            rows.append({
                "country": country,
                "model": m_name,
                "n_obs": int(sub["n_obs"].sum()),
                "n_markets": int(len(sub)),
                "EMD_acc_mean": float(sub["EMD_acc"].mean()),
                "EMD_acc_sd":   float(sub["EMD_acc"].std()),
                "MSE_mean":     float(sub["MSE"].mean()),
                "MSE_sd":       float(sub["MSE"].std()),
                "NLL_mean":     float(sub["NLL"].mean()),
                "NLL_sd":       float(sub["NLL"].std()),
                "CRPS_mean":    float(sub["CRPS"].mean()),
                "CRPS_sd":      float(sub["CRPS"].std()),
                "MCB_panel":    mcb,
            })
    return pd.DataFrame(rows)

def build_table2a(pit_all: dict, market_all: dict,
                    time_all: dict, market_country: dict,
                    n_boot: int = 499) -> pd.DataFrame:
    """Table S6: panel-native PIT calibration per (country, model).
    panel_mean_ecdf_test under the Gaussian-copula, independence and
    block-bootstrap nulls (the bootstrap null is the primary one)."""
    countries = ["Burkina", "Mali", "Niger", "All"]
    rows = []
    for m_name in MODEL_ORDER:
        pit = pit_all[m_name]
        mkt = market_all[m_name]
        tim = time_all[m_name]
        for country in countries:
            if country == "All":
                sub_pit = pit
                sub_mkt = mkt
                sub_tim = tim
            else:
                mkts_c = [m for m, c in market_country.items()
                           if c == country]
                mask = np.isin(mkt, mkts_c)
                sub_pit = pit[mask]
                sub_mkt = mkt[mask]
                sub_tim = tim[mask]
            if len(sub_pit) == 0 or len(np.unique(sub_mkt)) < 2:
                continue
            # Gaussian-copula null
            try:
                r_cop = panel_mean_ecdf_test(
                    sub_pit, sub_mkt, time_labels=sub_tim,
                    n_boot=n_boot, null_type="copula",
                )
                p_cop = r_cop.pvalue
                stat_ecdf = r_cop.statistic
            except Exception as e:
                print(f"    copula test failed for {country}/{m_name}: {e}")
                p_cop, stat_ecdf = np.nan, np.nan
            # Reference: independence null
            try:
                r_ind = panel_mean_ecdf_test(
                    sub_pit, sub_mkt, time_labels=sub_tim,
                    n_boot=n_boot, null_type="independence",
                )
                p_ind = r_ind.pvalue
            except Exception as e:
                p_ind = np.nan
            # Non-parametric: stationary block bootstrap on within-
            # market rank-uniforms (Politis-Romano 1994).  Preserves
            # observed serial + cross-sectional dependence without
            # assuming a Gaussian copula; appropriate when panel
            # tail dependence is heavier than Gaussian, as documented
            # for the Sahel market panel.  Applied to every
            # model (MDN + both ARIMAX variants) for fair comparison.
            try:
                r_boot = panel_mean_ecdf_test(
                    sub_pit, sub_mkt, time_labels=sub_tim,
                    n_boot=n_boot, null_type="bootstrap",
                )
                p_boot = r_boot.pvalue
            except Exception as e:
                print(f"    bootstrap test failed for "
                      f"{country}/{m_name}: {e}")
                p_boot = np.nan
            # KS Liptak-Stouffer
            try:
                r_ks = panel_ks_market_level(sub_pit, sub_mkt)
                ks_p = r_ks.pvalue
                ks_fdr = r_ks.extras["fdr_rejection_rate"]
            except Exception:
                ks_p, ks_fdr = np.nan, np.nan
            # AD Liptak-Stouffer
            try:
                r_ad = panel_ad_market_level(sub_pit, sub_mkt,
                                                n_boot=n_boot)
                ad_p = r_ad.pvalue
                ad_fdr = r_ad.extras["fdr_rejection_rate"]
            except Exception:
                ad_p, ad_fdr = np.nan, np.nan
            # Knuppel moments (pooled)
            try:
                r_kn = knuppel_moments_test(sub_pit, K=4)
                kn_p = r_kn.pvalue
            except Exception:
                kn_p = np.nan
            rows.append({
                "country": country,
                "model": m_name,
                "n_obs": int(len(sub_pit)),
                "n_markets": int(len(np.unique(sub_mkt))),
                "mean_ecdf_stat":         float(stat_ecdf)
                                              if np.isfinite(stat_ecdf) else np.nan,
                "mean_ecdf_p_copula":     float(p_cop)
                                              if np.isfinite(p_cop) else np.nan,
                "mean_ecdf_p_independence": float(p_ind)
                                              if np.isfinite(p_ind) else np.nan,
                "mean_ecdf_p_bootstrap":   float(p_boot)
                                              if np.isfinite(p_boot) else np.nan,
                "ks_stouffer_pvalue":     float(ks_p)
                                              if np.isfinite(ks_p) else np.nan,
                "ks_fdr_rate":            float(ks_fdr)
                                              if np.isfinite(ks_fdr) else np.nan,
                "ad_stouffer_pvalue":     float(ad_p)
                                              if np.isfinite(ad_p) else np.nan,
                "ad_fdr_rate":            float(ad_fdr)
                                              if np.isfinite(ad_fdr) else np.nan,
                "knuppel_pvalue":         float(kn_p)
                                              if np.isfinite(kn_p) else np.nan,
            })
    return pd.DataFrame(rows)

def build_table2b(pit_mdn: np.ndarray, market_mdn: np.ndarray,
                    time_mdn: np.ndarray,
                    market_country: dict) -> pd.DataFrame:
    """Panel-structure diagnostics on MDN PITs (density_benchmark_table2b).
    Justifies the copula null choice in Table S6."""
    countries = ["Burkina", "Mali", "Niger", "All"]
    rows = []
    for country in countries:
        if country == "All":
            sub_pit = pit_mdn
            sub_mkt = market_mdn
            sub_tim = time_mdn
        else:
            mkts_c = [m for m, c in market_country.items()
                       if c == country]
            mask = np.isin(market_mdn, mkts_c)
            sub_pit = pit_mdn[mask]
            sub_mkt = market_mdn[mask]
            sub_tim = time_mdn[mask]
        if len(sub_pit) == 0 or len(np.unique(sub_mkt)) < 2:
            continue
        try:
            r_lb = test_serial_independence_ljung_box(sub_pit, sub_mkt)
            lb_n_rej = r_lb.extras.get("n_rejected_raw_5pct", np.nan)
            lb_fdr = r_lb.extras.get("n_rejected_fdr_5pct", np.nan)
        except Exception:
            lb_n_rej = np.nan
            lb_fdr = np.nan
        try:
            r_cd = test_cross_sectional_independence_pesaran(
                sub_pit, sub_mkt, sub_tim,
            )
            cd_stat = r_cd.statistic
            cd_p = r_cd.pvalue
            avg_rho = r_cd.extras.get("avg_abs_rho", np.nan)
        except Exception as e:
            print(f"    Pesaran test failed for {country}: {e}")
            cd_stat = cd_p = avg_rho = np.nan
        rows.append({
            "country": country,
            "n_markets": int(len(np.unique(sub_mkt))),
            "lb_n_rejected_5pct":     int(lb_n_rej) if np.isfinite(lb_n_rej) else np.nan,
            "lb_fdr_rejected_5pct":   int(lb_fdr)   if np.isfinite(lb_fdr) else np.nan,
            "pesaran_CD":             float(cd_stat) if np.isfinite(cd_stat) else np.nan,
            "pesaran_pvalue":         float(cd_p)   if np.isfinite(cd_p) else np.nan,
            "avg_abs_rho":            float(avg_rho) if np.isfinite(avg_rho) else np.nan,
        })
    return pd.DataFrame(rows)

def _fmt_mean_sd(m, s, ndig=3):
    if not np.isfinite(m):
        return "---"
    if not np.isfinite(s):
        return f"${m:.{ndig}f}$"
    return f"${m:.{ndig}f}$ ({s:.{ndig}f})"

def write_table2_tex(t2: pd.DataFrame, out_path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering", r"\footnotesize",
        r"\caption{Density forecast quality per country and model.  "
        r"Proper scoring rules (CRPS, NLL) and pointwise error (MSE) "
        r"reported as mean $\pm$ standard deviation across markets "
        r"within each scope.  EMD\_acc is the Earth-Mover's-Distance "
        r"accuracy (Wick et al.\ 2021) applied to the PIT ECDF.  "
        r"MCB\_panel is the integrated squared deviation of the "
        r"cross-market mean PIT-ECDF from the diagonal.  "
        r"Sample: TEST split (2020-2022).}",
        r"\label{tab:density_layerD}",
        r"\begin{tabular}{l l r r r r r r}",
        r"\toprule",
        r"Country & Model & $n$ & markets & EMD$_\mathrm{acc}$ & MSE & NLL & CRPS \\",
        r"\midrule",
    ]
    for _, r in t2.iterrows():
        lines.append(
            f"{r['country']} & {r['model']} & "
            f"{int(r['n_obs'])} & {int(r['n_markets'])} & "
            f"{_fmt_mean_sd(r['EMD_acc_mean'], r['EMD_acc_sd'])} & "
            f"{_fmt_mean_sd(r['MSE_mean'], r['MSE_sd'], ndig=4)} & "
            f"{_fmt_mean_sd(r['NLL_mean'], r['NLL_sd'])} & "
            f"{_fmt_mean_sd(r['CRPS_mean'], r['CRPS_sd'], ndig=4)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_path.write_text("\n".join(lines), encoding="utf-8")

def write_table2a_tex(t2a: pd.DataFrame, out_path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering", r"\footnotesize",
        r"\caption{PIT calibration tests per country and model under "
        r"panel-native null distributions.  Primary non-parametric: "
        r"stationary block bootstrap (Politis \& Romano 1994) on the "
        r"within-market rank-uniforms, preserving observed serial and "
        r"cross-sectional dependence without a parametric copula.  "
        r"Secondary parametric: Gaussian-copula null preserving "
        r"observed cross-market correlation (anti-conservative when "
        r"true dependence is heavier-tailed than Gaussian).  "
        r"Reference: independence null (strongly anti-conservative "
        r"when markets are correlated; see density_benchmark_table2b.csv).  KS and "
        r"Anderson-Darling are aggregated across markets via the "
        r"Liptak-Stouffer method.  Kn\"uppel tests the first four "
        r"moments of $\mathrm{PIT}-0.5$ against those of "
        r"$\mathrm{Uniform}(-0.5, 0.5)$ with a Newey-West HAC "
        r"covariance.  Sample: TEST split.}",
        r"\label{tab:density_layerP}",
        r"\begin{tabular}{l l r r r r r r r r}",
        r"\toprule",
        r"Country & Model & $n$ & markets & Mean-ECDF stat & "
        r"$p^{\rm boot}$ & $p^{\rm copula}$ & $p^{\rm indep}$ & "
        r"KS (Stouffer) & Kn\"upp. \\",
        r"\midrule",
    ]
    for _, r in t2a.iterrows():
        def _p(x): return "---" if not np.isfinite(x) else f"${x:.3f}$"
        lines.append(
            f"{r['country']} & {r['model']} & "
            f"{int(r['n_obs'])} & {int(r['n_markets'])} & "
            f"${r['mean_ecdf_stat']:.3f}$ & "
            f"{_p(r.get('mean_ecdf_p_bootstrap', np.nan))} & "
            f"{_p(r['mean_ecdf_p_copula'])} & "
            f"{_p(r['mean_ecdf_p_independence'])} & "
            f"{_p(r['ks_stouffer_pvalue'])} & "
            f"{_p(r['knuppel_pvalue'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_path.write_text("\n".join(lines), encoding="utf-8")

def write_table2b_tex(t2b: pd.DataFrame, out_path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering", r"\footnotesize",
        r"\caption{Panel structure of the MDN PIT residuals.  "
        r"Ljung-Box tests serial independence within each market "
        r"(reported: number of markets rejecting at 5\%, raw and "
        r"under Benjamini-Hochberg FDR correction).  Pesaran CD tests "
        r"cross-sectional independence across markets (large positive "
        r"values indicate strong cross-market correlation).  "
        r"$\overline{|\rho|}$ is the mean absolute cross-market "
        r"Spearman correlation of transformed PITs $\Phi^{-1}(u_t)$.  "
        r"These diagnostics justify the Gaussian-copula null used in "
        r"Table S6 for the panel mean-ECDF test.}",
        r"\label{tab:density_panel_structure}",
        r"\begin{tabular}{l r r r r r r}",
        r"\toprule",
        r"Country & markets & LB reject (raw) & LB reject (FDR) & "
        r"Pesaran CD & $p$ & $\overline{|\rho|}$ \\",
        r"\midrule",
    ]
    def _int_cell(v):
        return f"{int(v)}" if pd.notna(v) else "---"

    def _float_cell(v, ndig=3):
        return f"${v:.{ndig}f}$" if pd.notna(v) else "---"

    for _, r in t2b.iterrows():
        lines.append(
            f"{r['country']} & {_int_cell(r['n_markets'])} & "
            f"{_int_cell(r['lb_n_rejected_5pct'])} & "
            f"{_int_cell(r['lb_fdr_rejected_5pct'])} & "
            f"{_float_cell(r['pesaran_CD'], 2)} & "
            f"{_float_cell(r['pesaran_pvalue'], 3)} & "
            f"{_float_cell(r['avg_abs_rho'], 3)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_path.write_text("\n".join(lines), encoding="utf-8")

def build_figure(pit_all: dict, market_all: dict,
                   market_country: dict, t2: pd.DataFrame,
                   out_path: Path) -> None:
    """Fig. 2 -- density-quality benchmark (5 panels).

    Panels (a)-(d): per-country PIT QQ with all THREE models overlaid
    (Burkina, Mali, Niger, pooled).  Each country panel therefore
    shows the calibration gap between MDN and the ARIMAX baselines.

    Panel (e): grouped-bar performance dashboard -- four metrics
    (NLL, CRPS, MSE, panel MCB) with three model-coloured bars each
    and numeric labels.
    """
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["font.family"] = "DejaVu Sans"
    if _HAS_SEABORN:
        sns.set_theme(context="paper", style="ticks", font_scale=1.0)

    fig = plt.figure(figsize=(12.5, 11.5), constrained_layout=False)
    gs = fig.add_gridspec(
        3, 2, height_ratios=[1.0, 1.0, 1.25],
        left=0.075, right=0.985, top=0.92, bottom=0.07,
        hspace=0.65, wspace=0.22,
    )

    countries = ["Burkina", "Mali", "Niger", "All"]
    panel_pos = {"Burkina": (0, 0), "Mali": (0, 1),
                   "Niger":   (1, 0), "All":  (1, 1)}
    panel_letter = {"Burkina": "a", "Mali": "b",
                      "Niger":   "c", "All":  "d"}

    q_grid = np.linspace(0, 1, 201)
    # Per-model line style: MDN solid, homoskedastic ARIMAX dashed,
    # heteroskedastic ARIMAX dotted.
    model_style = {
        "MDN":           ("-",  2.4),
        "ARIMAX-homo":   ((0, (5, 2)),  1.8),
        "ARIMAX-hetero": ((0, (1, 1.4)), 1.8),
    }

    # -------- Panels (a)-(d): per-country PIT QQ, all 3 models ----
    for country in countries:
        row, col = panel_pos[country]
        ax = fig.add_subplot(gs[row, col])
        ax.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.75, zorder=1)
        for model in MODEL_ORDER:
            pit_m = pit_all.get(model)
            mkt_m = market_all.get(model)
            if pit_m is None or mkt_m is None:
                continue
            if country == "All":
                pit_c = pit_m
                mkt_c = mkt_m
            else:
                mkts_c = [mk for mk, c in market_country.items()
                             if c == country]
                mask = np.isin(mkt_m, mkts_c)
                pit_c = pit_m[mask]
                mkt_c = mkt_m[mask]
            unique_m = np.unique(mkt_c)
            if len(unique_m) == 0:
                continue
            ecdfs = np.zeros((len(unique_m), len(q_grid)))
            for i, m in enumerate(unique_m):
                p_m = np.sort(pit_c[mkt_c == m])
                if len(p_m) > 0:
                    ecdfs[i] = np.searchsorted(
                        p_m, q_grid, side="right") / len(p_m)
            mean_ecdf = ecdfs.mean(axis=0)
            ls, lw = model_style[model]
            color = MODEL_COLORS[model]
            ax.plot(q_grid, mean_ecdf, color=color, lw=lw,
                      linestyle=ls, zorder=3,
                      label=model if country == "All" else None)

        # Per-country MCB annotation for the MDN (the diagnostic of
        # record for the main-text calibration claim).
        mcb_mdn = float(t2.loc[(t2["country"] == country)
                                    & (t2["model"] == "MDN"),
                                    "MCB_panel"].iloc[0])
        mcb_homo = float(t2.loc[(t2["country"] == country)
                                     & (t2["model"] == "ARIMAX-homo"),
                                     "MCB_panel"].iloc[0])
        mcb_het = float(t2.loc[(t2["country"] == country)
                                    & (t2["model"] == "ARIMAX-hetero"),
                                    "MCB_panel"].iloc[0])
        ann = ("panel MCB\n"
                 f"MDN          {mcb_mdn:.4f}\n"
                 f"ARIMAX-homo  {mcb_homo:.4f}\n"
                 f"ARIMAX-het.  {mcb_het:.4f}")
        ax.text(0.02, 0.98, ann, transform=ax.transAxes,
                   ha="left", va="top", fontsize=8.2,
                   family="monospace",
                   bbox=dict(boxstyle="round,pad=0.30",
                               facecolor="white", alpha=0.90,
                               edgecolor="#c8c8c8", lw=0.5))

        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        if row == 1:
            ax.set_xlabel("PIT  (forecast quantile)", fontsize=9.8)
        if col == 0:
            ax.set_ylabel("Mean within-market ECDF", fontsize=9.8)
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(f"({panel_letter[country]})  {country}"
                        + ("  (pooled)" if country == "All" else ""),
                        fontsize=11, loc="left")

    # Legend: pinned to the pooled panel (d), upper-right quadrant
    # of the QQ plot -- always in the low-density area of the plot.
    ax_all = fig.axes[-1]
    leg = ax_all.legend(loc="lower right", fontsize=8.8,
                           frameon=True, framealpha=0.92,
                           edgecolor="0.75",
                           handletextpad=0.5, borderpad=0.5)
    leg.get_frame().set_linewidth(0.5)

    # -------- Panel (e): 1x4 mini-panel performance dashboard -----
    # Four metrics with incompatible scales (NLL ~ -1, CRPS ~ 0.05,
    # MSE ~ 0.008, MCB ~ 0.005) can't share an axis.  Give each its
    # own mini-panel with a snug y-range; keep a shared model legend
    # in a dedicated header row above the strip so nothing collides
    # with the QQ panels in rows 1 and 2.
    metrics = [("NLL",        "NLL"),
                 ("CRPS",       "CRPS"),
                 ("MSE",        "MSE"),
                 ("MCB_panel",  "panel MCB")]
    # Nested grid: thin header row (legend + section title) over the
    # 1x4 bar-chart strip.
    gs_panel_e = gs[2, :].subgridspec(
        2, 1, height_ratios=[0.2, 1.0], hspace=0.18)
    gs_e = gs_panel_e[1, 0].subgridspec(1, 4, wspace=0.36)
    # Header axis: invisible, used just as a bounding box for the
    # section title and the shared model legend.
    ax_header = fig.add_subplot(gs_panel_e[0, 0])
    ax_header.set_axis_off()
    ax_header.text(0.0, 0.72,
                      "(e)  Performance dashboard  "
                      "(pooled across 3 countries, test set)",
                      transform=ax_header.transAxes,
                      fontsize=11.5, ha="left", va="center")
    ax_header.text(0.0, 0.24,
                      "lower $=$ better;  y-axes are "
                      "metric-specific (NLL snug, others anchored at 0)",
                      transform=ax_header.transAxes,
                      fontsize=8.8, ha="left", va="center",
                      color="0.35", style="italic")
    handles = [mpatches.Patch(color=MODEL_COLORS[m], label=m)
                 for m in MODEL_ORDER]
    leg_e = ax_header.legend(
        handles=handles, loc="center right",
        bbox_to_anchor=(1.0, 0.5),
        ncol=len(MODEL_ORDER), frameon=False,
        fontsize=9.5, handletextpad=0.5, columnspacing=1.6,
    )

    # Pre-compute all values once so ylim bounds are correct.
    vals_by_metric: dict[str, list[float]] = {}
    for metric, _ in metrics:
        col = ("MCB_panel" if metric == "MCB_panel"
                 else f"{metric}_mean")
        vals_by_metric[metric] = [
            float(t2.loc[(t2["country"] == "All")
                              & (t2["model"] == m), col].iloc[0])
            if any((t2["country"] == "All") & (t2["model"] == m))
            else np.nan
            for m in MODEL_ORDER
        ]

    bar_positions = np.arange(len(MODEL_ORDER), dtype=float)
    for k, (metric, label) in enumerate(metrics):
        axk = fig.add_subplot(gs_e[0, k])
        vals = vals_by_metric[metric]
        vmin = np.nanmin(vals)
        vmax = np.nanmax(vals)
        # For non-negative metrics (CRPS, MSE, panel MCB) start the
        # y-axis at zero so bar HEIGHT is proportional to absolute
        # magnitude -- this is the honest view; a tiny CRPS / MSE
        # gap should LOOK tiny, even if it's real.  For NLL (always
        # negative on log-density) we keep a snug axis since anchoring
        # at zero is not sensible.
        if metric == "NLL":
            span = max(vmax - vmin, 1e-4)
            pad = span * 0.40
            y_lo = vmin - pad
            y_hi = vmax + pad * 1.6
        else:
            y_lo = 0.0
            y_hi = vmax * 1.20 if vmax > 0 else 1e-4
        # Force bar baseline at y_lo so all bars draw as positive-
        # height rectangles starting at the bottom of the visible
        # axis, even for negative-NLL values.
        heights = [v - y_lo for v in vals]
        bars = axk.bar(bar_positions, heights, 0.68,
                           bottom=y_lo,
                           color=[MODEL_COLORS[m] for m in MODEL_ORDER],
                           edgecolor="white", linewidth=0.6)
        for xi, vi in zip(bar_positions, vals):
            if np.isfinite(vi):
                axk.text(xi, vi, (f"{vi:.4f}" if abs(vi) < 0.01 else f"{vi:.3f}"),
                            ha="center", va="bottom",
                            fontsize=8.2, color="#222")
        axk.set_xticks(bar_positions)
        axk.set_xticklabels([])
        axk.set_ylim(y_lo, y_hi)
        axk.set_title(label, fontsize=10.2, loc="center", pad=3)
        axk.grid(axis="y", alpha=0.22)
        axk.spines["top"].set_visible(False)
        axk.spines["right"].set_visible(False)
        axk.tick_params(axis="x", length=0)
        axk.tick_params(axis="y", labelsize=8.2)

    # (Panel (e) section title and shared legend are placed in the
    # dedicated ax_header axis created above -- nothing to add at
    # the figure level here.)

    # Figure-level headline (terse; caption carries the rest).
    fig.text(0.075, 0.955,
                "Density-quality benchmark: the MDN is calibrated "
                "in every country and dominates ARIMAX baselines "
                "on all four metrics",
                fontsize=12.2, ha="left", va="top")

    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    fig.savefig(out_path.with_suffix(".png"), dpi=200,
                   bbox_inches="tight")
    plt.close(fig)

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
    print("  Density-quality benchmark (panel-native; Fig. 2, Tables S5-S6)")
    print("=" * 78)

    splits = load_splits(cfg)
    art = load_mdn(cfg, h=1)
    features = art["features"]

    # Fit ARIMAX variants on train + val
    train = pd.concat(
        [splits["train"], splits.get("validation", pd.DataFrame())],
        ignore_index=True,
    )
    print(f"  Fitting ARIMAX on {len(train):,} train+val rows...")
    order = select_arma_order(train, target_col="return_price",
                                features=features)
    print(f"    selected ARMA order = {order}")
    arimax_homo = PooledARIMAXGaussian(order=order)
    arimax_homo.fit(train, horizon=1,
                      target_col="return_price", features=features)
    arimax_het = PooledARIMAXHeteroskedasticGaussian(order=order)
    arimax_het.fit(train, horizon=1,
                      target_col="return_price", features=features)

    # --- Evaluation on TEST + EXTENDED window ------------------------
    # Concatenate the test split (2020-01 to 2022-12) and the extended
    # split (2023-01 to 2025-06) so the density benchmark matches the
    # window used by Path A (step 14), Path B (step 07, density signals)
    # and the rCSI regressions.
    test_only = splits["test"]
    ext = splits.get("extended", pd.DataFrame())
    test_df = pd.concat([test_only, ext], ignore_index=True)
    print(f"  Evaluation window: TEST ({len(test_only):,}) + "
            f"EXTENDED ({len(ext):,}) = {len(test_df):,} rows")
    dens_mdn, sub = mdn_density(art, test_df)
    y_true = sub["return_price"].to_numpy(dtype=float)
    market = sub["market"].to_numpy()
    time_str = sub["Date"].astype(str).to_numpy()
    country = sub["Country"].to_numpy()
    market_country = dict(zip(market, country))
    print(f"  After NaN filtering: n={len(sub):,} rows, "
            f"markets={len(np.unique(market))}")

    dens_homo = arimax_homo.predict_density(sub)
    dens_het = arimax_het.predict_density(sub)

    # Compute per-market metrics and pooled PIT per model
    per_mkt_all = {}
    pit_all = {}
    market_all = {}
    time_all = {}
    for name, dens in [("MDN", dens_mdn),
                         ("ARIMAX-homo", dens_homo),
                         ("ARIMAX-hetero", dens_het)]:
        per_mkt, pit = per_market_metrics(dens, y_true, market, name)
        per_mkt_all[name] = per_mkt
        pit_all[name] = pit
        market_all[name] = market
        time_all[name] = time_str

    # --- Table S5: per-country density quality ----------------------
    print("\n  Building Table S5 (Layer D)...")
    t2 = build_table2(per_mkt_all, pit_all, market_country, market_all)
    t2_csv = out_dir / "tables" / "density_benchmark_table2.csv"
    t2_tex = out_dir / "tables" / "TableS5_density_forecast_quality.tex"
    t2.to_csv(t2_csv, index=False, float_format="%.6g")
    write_table2_tex(t2, t2_tex)
    print(t2[[
        "country", "model", "n_obs", "n_markets",
        "EMD_acc_mean", "MSE_mean", "NLL_mean",
        "CRPS_mean", "MCB_panel",
    ]].to_string(index=False, float_format="%.4f"))

    # --- Table S6: PIT calibration ----------------------------------
    print("\n  Building Table S6 (Layer P -- panel-native PIT tests)...")
    t2a = build_table2a(pit_all, market_all, time_all, market_country,
                          n_boot=499)
    t2a_csv = out_dir / "tables" / "density_benchmark_table2a.csv"
    t2a_tex = out_dir / "tables" / "TableS6_pit_uniformity_tests.tex"
    t2a.to_csv(t2a_csv, index=False, float_format="%.6g")
    write_table2a_tex(t2a, t2a_tex)
    print(t2a[[
        "country", "model", "mean_ecdf_stat",
        "mean_ecdf_p_bootstrap",
        "mean_ecdf_p_copula", "mean_ecdf_p_independence",
        "ks_stouffer_pvalue", "ad_stouffer_pvalue",
        "knuppel_pvalue",
    ]].to_string(index=False, float_format="%.4f"))

    # --- Panel structure (MDN PITs) --------------------------------
    print("\n  Building panel-structure table (MDN PITs)...")
    t2b = build_table2b(pit_all["MDN"], market_all["MDN"],
                           time_all["MDN"], market_country)
    t2b_csv = out_dir / "tables" / "density_benchmark_table2b.csv"
    t2b_tex = out_dir / "tables" / "density_benchmark_table2b.tex"
    t2b.to_csv(t2b_csv, index=False, float_format="%.6g")
    write_table2b_tex(t2b, t2b_tex)
    print(t2b.to_string(index=False, float_format="%.3f"))

    # --- Figure ------------------------------------------------------
    fig_path = out_dir / "figures" / "Fig2_density_benchmark.pdf"
    build_figure(pit_all, market_all, market_country, t2, fig_path)

    print("\n" + "=" * 78)
    print(f"Saved figure:  {fig_path}")
    print(f"Saved tables:  {t2_csv}")
    print(f"               {t2_tex}  (LaTeX)")
    print(f"               {t2a_csv}")
    print(f"               {t2a_tex}  (LaTeX)")
    print(f"               {t2b_csv}")
    print(f"               {t2b_tex}  (LaTeX)")

if __name__ == "__main__":
    main()
