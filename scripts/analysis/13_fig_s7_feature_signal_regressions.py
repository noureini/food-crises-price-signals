"""
Analysis step 13 -- SI Fig. S7

Two-way fixed-effects regressions of each density signal on the MDN input
features.

Inputs (read):
    data/processed/test.parquet
    data/processed/test_extended.parquet
    data/processed/train.parquet
    data/processed/validation.parquet
    outputs/tables/food_price_signals_market_by_row.csv

Outputs (written):
    outputs/figures/FigS7_feature_signal_regressions.pdf
    outputs/figures/FigS7_feature_signal_regressions.png
    outputs/tables/feature_signal_regressions.csv
    outputs/tables/feature_signal_regressions.tex

Run:
    uv run python scripts/analysis/13_fig_s7_feature_signal_regressions.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Fig. S7 -- feature -> signal interpretability regressions.

For each of the four MDN density signals at MARKET level
    (U_m, H_m, D_m, kappa_m)
we estimate a two-way fixed-effects panel regression on the 33
features the MDN uses as inputs.  Both sides of the regression
are at market-month resolution.  This is an interpretability
analysis answering: "which input features drive each summary of
the MDN's output density?"

Specification (per signal, per sample):

    X_{m,t} =  alpha_m  +  gamma_{ym}  +
               sum_j  beta_j * std_feat_{j,m,t}  +  eps_{m,t}

with:
  * MARKET entity effects (alpha_m) and year-month time effects
    via linearmodels.PanelOLS
  * Market-clustered standard errors
  * features z-standardised on TRAIN+VAL (frozen, no look-ahead)

Output
------
    outputs/figures/FigS7_feature_signal_regressions.{pdf,png}
    outputs/tables/feature_signal_regressions.csv
    outputs/tables/feature_signal_regressions.tex
"""

from __future__ import annotations

import json


import warnings

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

try:
    import seaborn as sns
    _HAS_SEABORN = True
except ImportError:
    sns = None
    _HAS_SEABORN = False

from sahel_signals.config import load_config, setup_logging


try:
    from linearmodels.panel import PanelOLS
    _HAS_LINEARMODELS = True
except ImportError:
    PanelOLS = None
    _HAS_LINEARMODELS = False

warnings.filterwarnings("ignore", category=RuntimeWarning)

warnings.filterwarnings("ignore", category=FutureWarning)

SIGNAL_COLS = ["U", "H", "D", "kappa"]

SIGNAL_LABELS = {
    "U":     r"$\mathcal{U}_m$",
    "H":     r"$H_m$",
    "D":     r"$\mathcal{D}_m$",
    "kappa": r"$\kappa_m$",
}

SIGNAL_COLORS = {
    "U":     "#C44E3F",
    "H":     "#205B8F",
    "D":     "#8B4F9F",
    "kappa": "#2E8B57",
}

# Features absorbed by market FE (time-invariant within market).
STATIC_FEATURES = {
    "Country_Burkina", "Country_Niger",
    "dist_to_capital_km",
    "slope_buffer_mean_deg",
    "travel_time_to_city_min",
}

def load_market_signals(cfg) -> pd.DataFrame:
    """Load market-level per-row signals (U, L, kappa, H, D) from the
    density-signal step (step 07)."""
    path = Path(cfg.root) / "outputs/tables/food_price_signals_market_by_row.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Run scripts/analysis/07_density_signals.py first."
        )
    return pd.read_csv(path, parse_dates=["Date"])

def load_mdn_features(cfg) -> list[str]:
    root = Path(cfg.root)
    feat_path = Path(cfg.paths.models) / "mdn_h1" / "features.json"
    meta = json.loads(feat_path.read_text())
    return list(meta["features"])

def _compute_missing_diffs(test: pd.DataFrame,
                             ext: pd.DataFrame) -> pd.DataFrame:
    """Regenerate `_diff` features missing from EXTENDED by diffing on
    the concatenated (test + extended) per-market time series.  This
    mirrors the logic used in step 07 (density signals) for consistency with the
    MDN training pipeline.
    """
    missing = [c for c in test.columns
                if c.endswith("_diff") and c not in ext.columns]
    if not missing:
        return ext
    # Skip diffs whose level base is absent from both dataframes
    # (under the F_{t-1} forecast design several level columns enter
    # only as lag1_*, leaving their _diff descendants without a recoverable
    # source).  These columns become NaN in the extended panel.
    bases = [c[:-len("_diff")] for c in missing
             if c[:-len("_diff")] in test.columns
             and c[:-len("_diff")] in ext.columns]
    if not bases:
        ext_out = ext.copy()
        for c in missing:
            ext_out[c] = np.nan
        return ext_out
    test_tag = (test[["Country", "market", "Date"] + bases]
                 .assign(_src="test"))
    ext_tag = (ext[["Country", "market", "Date"] + bases]
                 .assign(_src="ext"))
    combined = (pd.concat([test_tag, ext_tag], ignore_index=True)
                  .sort_values(["Country", "market", "Date"])
                  .reset_index(drop=True))
    for base in bases:
        if base not in combined.columns:
            combined[base + "_diff"] = np.nan
            continue
        combined[base + "_diff"] = (
            combined.groupby(["Country", "market"])[base].diff()
        )
    ext_out = ext.copy()
    merged = (ext_out[["Country", "market", "Date"]]
               .merge(combined[combined["_src"] == "ext"]
                       [["Country", "market", "Date"]
                        + [b + "_diff" for b in bases]],
                       on=["Country", "market", "Date"], how="left"))
    for base in bases:
        ext_out[base + "_diff"] = merged[base + "_diff"].to_numpy()
    # Fill any diffs whose level base was unrecoverable (post F_{t-1}
    # shift) with NaN -- the caller drops or imputes downstream.
    for c in missing:
        if c not in ext_out.columns:
            ext_out[c] = np.nan
    return ext_out

def load_feature_panel(cfg, features: list[str]) -> pd.DataFrame:
    """Load features at MARKET-month resolution across all splits.

    For EXTENDED rows, missing `_diff` features are regenerated from
    the concatenated (test + extended) per-market time series --
    mirrors the MDN evaluation pipeline so feature availability is
    identical across scripts.
    """
    root = Path(cfg.root)
    # Read test and extended first so we can patch in missing diffs
    test_df = pd.read_parquet(cfg.paths.processed.test)
    if "Date" not in test_df.columns:
        test_df["Date"] = pd.to_datetime(
            dict(year=test_df["Year"], month=test_df["Month"], day=1))
    ext_path = root / "data/processed/test_extended.parquet"
    if ext_path.exists():
        ext_df = pd.read_parquet(ext_path)
        if "Date" not in ext_df.columns:
            ext_df["Date"] = pd.to_datetime(
                dict(year=ext_df["Year"], month=ext_df["Month"], day=1))
        ext_df = _compute_missing_diffs(test_df, ext_df)
    else:
        ext_df = None

    paths_iter = [
        ("train",      cfg.paths.processed.train, None),
        ("validation", cfg.paths.processed.validation, None),
        ("test",       cfg.paths.processed.test, test_df),
        ("extended",   ext_path, ext_df),
    ]
    frames = []
    for split_name, p, preloaded in paths_iter:
        if preloaded is not None:
            df = preloaded
        elif Path(p).exists():
            df = pd.read_parquet(p)
            if "Date" not in df.columns:
                df["Date"] = pd.to_datetime(
                    dict(year=df["Year"], month=df["Month"], day=1))
        else:
            continue
        df = df.assign(_src=split_name)
        for f in features:
            if f not in df.columns:
                df[f] = np.nan
        keep = ["Country", "market", "Year", "Month", "Date", "_src"] \
                + features
        frames.append(df[keep])
    return pd.concat(frames, ignore_index=True)

def standardize_features(panel: pd.DataFrame,
                           features: list[str]) -> tuple[pd.DataFrame, dict]:
    """Z-standardize features using TRAIN+VAL (pre-test) moments."""
    pre = panel[panel["_src"].isin(["train", "validation"])]
    stats = {f: {"mean": float(pre[f].mean()),
                 "sd":   float(pre[f].std())}
              for f in features}
    out = panel.copy()
    for f in features:
        s = stats[f]["sd"]
        out[f + "_z"] = ((out[f] - stats[f]["mean"]) / s
                          if s and np.isfinite(s) and s > 0
                          else np.nan)
    return out, stats

def run_panel_regression(df: pd.DataFrame, outcome: str,
                          features_z: list[str],
                          coverage_min: float = 0.80) -> pd.DataFrame:
    """Two-way FE PanelOLS: outcome ~ features_z, entity (market) +
    time (year-month) effects, market-clustered SEs.

    Robustness:
      * Drop features with < `coverage_min` fraction of non-NA values
        in this sample (avoids cascade row-loss via dropna).
      * Drop features with zero within-time variation (absorbed by
        year-month FE); prevents AbsorbingEffectWarning and keeps the
        design matrix clean.
    """
    keep_feats = []
    dropped_low_cov, dropped_absorbed = [], []
    for f in features_z:
        if f not in df.columns:
            continue
        cov = df[f].notna().mean()
        if cov < coverage_min:
            dropped_low_cov.append((f, cov))
            continue
        # Time-absorbed: constant across markets within a year-month
        within_var = (df.dropna(subset=[f])
                        .groupby(["Year", "Month"])[f]
                        .std(ddof=0)
                        .fillna(0.0)
                        .mean())
        if within_var < 1e-10:
            dropped_absorbed.append(f)
            continue
        keep_feats.append(f)

    if dropped_low_cov:
        print(f"      dropped (coverage < {coverage_min}): "
              f"{len(dropped_low_cov)} features "
              f"[{', '.join(f for f, _ in dropped_low_cov[:4])}"
              f"{'...' if len(dropped_low_cov) > 4 else ''}]")
    if dropped_absorbed:
        print(f"      dropped (absorbed by year-month FE): "
              f"{len(dropped_absorbed)} features "
              f"[{', '.join(dropped_absorbed[:4])}"
              f"{'...' if len(dropped_absorbed) > 4 else ''}]")

    if not keep_feats:
        return pd.DataFrame()

    need = [outcome, "market", "Country", "Year", "Month"] + keep_feats
    df = df.dropna(subset=need).reset_index(drop=True).copy()
    if len(df) < 50:
        return pd.DataFrame()
    df["entity"] = (df["Country"].astype(str) + "::" +
                    df["market"].astype(str))
    df["time"] = pd.to_datetime(
        dict(year=df["Year"], month=df["Month"], day=1))
    df = df.drop_duplicates(subset=["entity", "time"], keep="first")
    pdata = df.set_index(["entity", "time"]).sort_index()
    y = pdata[outcome]
    X = pdata[keep_feats]
    try:
        mod = PanelOLS(y, X,
                         entity_effects=True, time_effects=True,
                         drop_absorbed=True, check_rank=False)
        fit = mod.fit(cov_type="clustered", cluster_entity=True)
    except Exception as e:
        print(f"    PanelOLS failed: {e}")
        return pd.DataFrame()
    rows = []
    for f in features_z:
        if f not in fit.params.index:
            rows.append({"feature": f, "beta": np.nan,
                          "se": np.nan, "t": np.nan, "p": np.nan})
            continue
        rows.append({
            "feature": f,
            "beta": float(fit.params[f]),
            "se":   float(fit.std_errors[f]),
            "t":    float(fit.tstats[f]),
            "p":    float(fit.pvalues[f]),
        })
    out = pd.DataFrame(rows)
    out.attrs["n"] = int(fit.nobs)
    out.attrs["r2_within"] = float(fit.rsquared_within)
    return out

SIGNAL_DESC = {
    "U":     "expected upside",
    "H":     "predictive entropy",
    "D":     "regime distance",
    "kappa": "crisis tilt",
}

# Feature families -- colour encodes WHICH KIND of input drives each signal.
FAMILY_COLORS = {
    "Own price dynamics": "#1F4E79",
    "Spatial spillover":  "#2E8B8B",
    "Substitute cereal":  "#8C6D31",
    "Climate":            "#4A9A3F",
    "Conflict":           "#B2182B",
    "Macro / global":     "#7B52A1",
    "Other":              "#9A9A9A",
}

def _family(feat: str) -> str:
    f = feat.lower()
    if "nearest_market" in f:
        return "Spatial spillover"
    if "sorghum" in f:
        return "Substitute cereal"
    if any(k in f for k in ("chirps", "rainfall", "ndvi", "soil_moisture",
                              "precipitation")):
        return "Climate"
    if any(k in f for k in ("fatalities", "demonstration", "conflict")):
        return "Conflict"
    if any(k in f for k in ("cpi", "inflation", "brent", "oil", "fao")):
        return "Macro / global"
    if "return_price" in f:
        return "Own price dynamics"
    return "Other"

_BASE_NAMES = {
    "return_price":                        "Own return",
    "chirps_rainfall":                     "Rainfall",
    "ndvi_anomaly_diff":                   "NDVI anomaly Δ",
    "ndvi_anomaly":                        "NDVI anomaly",
    "precipitation_diff":                  "Precipitation Δ",
    "fldas_soil_moisture_rootzone_diff":   "Soil moisture, rootzone Δ",
    "fldas_soil_moisture_surface_diff":    "Soil moisture, surface Δ",
    "cpi_mom_inflation":                   "CPI inflation",
    "dlog1p_civilian_targeting_fatalities": "Civilian fatalities",
    "dlog1p_demonstration_events":         "Demonstrations",
    "national_sorghum_return":             "Sorghum, national",
    "admin1_sorghum_return":               "Sorghum, admin1",
    "fao_cereal_return":                   "FAO cereal index",
    "brent_return":                        "Brent crude",
}

def _pretty(feat: str) -> str:
    """Machine feature name -> human-readable label with the lag in (t-k)."""
    import re
    f = feat.replace("_z", "")
    lag = None
    m = re.match(r"^lag(\d)_(.*)$", f)
    if m:
        lag, base = m.group(1), m.group(2)
    else:
        m2 = re.match(r"^(.*)_lag(\d)$", f)
        if m2:
            base, lag = m2.group(1), m2.group(2)
        else:
            base = f
    mm = re.match(r"^return_price_nearest_market_(\d)$", base.lower())
    if mm:
        label = f"Nearest market {mm.group(1)}"
    else:
        label = _BASE_NAMES.get(base.lower(), base.replace("_", " "))
    return f"{label}  (t−{lag})" if lag else label

def build_figure(results: dict, out_path: Path, top_n: int = 10) -> None:
    """Publication-quality forest plot: top-N features by |t| per signal.

    Colour encodes the feature family; a filled marker is significant at
    5% and a hollow marker is not.  Panels use independent x-scales
    because the signals differ in magnitude by an order of magnitude.
    """
    import matplotlib as mpl
    from matplotlib.lines import Line2D
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.5,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.4),
                               constrained_layout=True)
    used: list[str] = []
    for ax, sig in zip(axes.ravel(), SIGNAL_COLS):
        df = results.get((sig, "TEST+EXTENDED"), pd.DataFrame())
        if len(df) == 0:
            ax.set_visible(False)
            continue
        df = df.dropna(subset=["beta", "se"]).copy()
        df["abs_t"] = np.abs(df["beta"] / df["se"])
        df = (df.sort_values("abs_t", ascending=False).head(top_n)
                .sort_values("beta").reset_index(drop=True))

        ax.axvline(0, color="#333333", lw=0.9, zorder=1)
        for i, (_, r) in enumerate(df.iterrows()):
            fam = _family(str(r["feature"]))
            used.append(fam)
            col = FAMILY_COLORS[fam]
            is_sig = bool(r["p"] < 0.05)
            ax.errorbar(r["beta"], i, xerr=1.96 * r["se"], fmt="none",
                          ecolor=col, elinewidth=1.5, alpha=0.55, zorder=2)
            ax.plot(r["beta"], i, "o", markersize=6.5, zorder=3,
                      color=col if is_sig else "white",
                      markeredgecolor=col, markeredgewidth=1.5)

        ax.set_yticks(np.arange(len(df)))
        ax.set_yticklabels([_pretty(str(f)) for f in df["feature"]],
                             fontsize=9)
        ax.set_xlabel(r"Standardized $\hat\beta$   (95% CI)", fontsize=9.5)
        ax.set_title(rf"{SIGNAL_LABELS[sig]}   {SIGNAL_DESC[sig]}",
                       fontsize=11.5, loc="left", pad=7)
        ax.grid(axis="x", alpha=0.18, lw=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.margins(y=0.07)

    order = [f for f in FAMILY_COLORS if f in set(used)]
    handles = [Line2D([], [], marker="o", linestyle="", markersize=6.5,
                        color=FAMILY_COLORS[f], label=f) for f in order]
    handles.append(Line2D([], [], marker="o", linestyle="", markersize=6.5,
                            color="white", markeredgecolor="#555555",
                            markeredgewidth=1.5, label="not significant (p ≥ 0.05)"))
    fig.legend(handles=handles, loc="outside lower center",
                 ncol=min(4, len(handles)), frameon=False, fontsize=9.5)
    fig.suptitle("Which MDN inputs drive which density signal?",
                   fontsize=13.5)

    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=400, bbox_inches="tight")
    plt.close(fig)

def write_latex(results: dict, features: list[str],
                 out_path: Path) -> None:
    """LaTeX table: features x signals, TEST+EXTENDED.  Each cell:
    standardized beta (SE) with significance stars."""
    def _stars(p):
        if p is None or not np.isfinite(p): return ""
        if p < 0.001: return r"$^{***}$"
        if p < 0.01:  return r"$^{**}$"
        if p < 0.05:  return r"$^{*}$"
        return ""
    samp = "TEST+EXTENDED"
    lines = [
        r"\begin{table}[htbp]",
        r"\centering", r"\tiny",
        r"\caption{Feature-to-signal interpretability regressions. "
        r"Two-way fixed-effects panel OLS: each market-level density "
        r"signal ($\mathcal{U}_m, H_m, \mathcal{D}_m, \kappa_m$) "
        r"regressed on the 33 MDN input features (z-standardized on "
        r"TRAIN+VAL), with market and year-month fixed effects and "
        r"market-clustered SEs.  Sample: TEST $+$ EXTENDED market-"
        r"months.  Features absorbed by market FE (time-invariant "
        r"characteristics) or by year-month FE (no within-month "
        r"cross-market variation; e.g., seasonality flags, global "
        r"FAO cereal / Brent oil returns) are omitted.}",
        r"\label{tab:feature_signal}",
        r"\begin{tabular}{l r r r r}",
        r"\toprule",
        r"Feature & $\mathcal{U}^{(a)}$ & $H^{(a)}$ & "
        r"$\mathcal{D}^{(a)}$ & $\kappa^{(a)}$ \\",
        r"\midrule",
    ]
    for f in features:
        f_z = f + "_z"
        row_cells = []
        any_valid = False
        for sig in SIGNAL_COLS:
            df = results.get((sig, samp), pd.DataFrame())
            match = df[df["feature"] == f_z] if len(df) else pd.DataFrame()
            if len(match) == 0 or not np.isfinite(match["beta"].iloc[0]):
                row_cells.append("---")
                continue
            r = match.iloc[0]
            row_cells.append(
                f"${r['beta']:+.3f}$ ({r['se']:.3f}){_stars(r['p'])}"
            )
            any_valid = True
        if not any_valid:
            continue
        feat_name = f.replace("_", r"\_")
        lines.append(
            f"\\texttt{{{feat_name}}} & " + " & ".join(row_cells) + r" \\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\parbox{0.85\textwidth}{\footnotesize \textit{Notes.} "
        r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.  "
        r"Each coefficient is the effect of a 1-SD change in the "
        r"standardized feature on the signal (both in raw natural "
        r"units: signals in nats for $H,\mathcal{D}$; log-return "
        r"units for $\mathcal{U}$; ratio for $\kappa$).}",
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

    print("=" * 78)
    print("  Feature -> signal interpretability regressions")
    print("  Two-way FE PanelOLS on market-level signals")
    print("  Entity: country x market;  Time: year-month;  "
          "SEs: market-clustered")
    print("=" * 78)

    if not _HAS_LINEARMODELS:
        print("ERROR: linearmodels is required. `uv add linearmodels`")
        return

    # Load market-level signals and features
    signals = load_market_signals(cfg)
    features = load_mdn_features(cfg)
    features_used = [f for f in features if f not in STATIC_FEATURES]
    print(f"  features: {len(features)} (time-varying: {len(features_used)})")
    print(f"  market-months in signals table: {len(signals):,}")

    feat_panel = load_feature_panel(cfg, features)
    feat_panel, _ = standardize_features(feat_panel, features_used)
    features_z = [f + "_z" for f in features_used]
    print(f"  feature panel (market-month): {len(feat_panel):,}")

    # Join signals + features at (Country, market, Year, Month)
    keep_from_feat = (["Country", "market", "Year", "Month"]
                       + features_z)
    merged = signals.merge(
        feat_panel[keep_from_feat].drop_duplicates(
            subset=["Country", "market", "Year", "Month"]),
        on=["Country", "market", "Year", "Month"], how="inner",
    )
    print(f"  joined rows: {len(merged):,}")

    # Samples
    samples = {
        "TEST":          merged[merged["split"] == "test"],
        "EXTENDED":      merged[merged["split"] == "extended"],
        "TEST+EXTENDED": merged[merged["split"].isin(["test", "extended"])],
    }

    # Regressions
    results = {}
    for samp_name, samp_df in samples.items():
        print(f"\n  === Sample: {samp_name}  (n={len(samp_df):,}) ===")
        for sig in SIGNAL_COLS:
            print(f"    {sig}:")
            df = run_panel_regression(samp_df, sig, features_z)
            results[(sig, samp_name)] = df
            if len(df) == 0:
                continue
            df_signif = (df.dropna(subset=["beta"])
                           .assign(abs_t=lambda d: np.abs(d["beta"] / d["se"]))
                           .sort_values("abs_t", ascending=False)
                           .head(5))
            for _, r in df_signif.iterrows():
                stars = ("***" if r["p"] < 0.001 else "**"
                         if r["p"] < 0.01 else "*"
                         if r["p"] < 0.05 else "")
                print(f"        {r['feature']:<40}  "
                      f"beta={r['beta']:+.4f}  SE={r['se']:.4f}  "
                      f"p={r['p']:.2g}{stars}")

    # Save raw CSV
    rows = []
    for (sig, samp), df in results.items():
        if len(df) == 0:
            continue
        d = df.copy()
        d["signal"] = sig
        d["sample"] = samp
        rows.append(d)
    full = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    csv_path = out_dir / "tables" / "feature_signal_regressions.csv"
    full.to_csv(csv_path, index=False, float_format="%.6g")

    # LaTeX
    tex_path = out_dir / "tables" / "feature_signal_regressions.tex"
    write_latex(results, features_used, tex_path)

    # Figure
    fig_path = out_dir / "figures" / "FigS7_feature_signal_regressions.pdf"
    build_figure(results, fig_path)

    print("\n" + "=" * 78)
    print(f"Saved figure:  {fig_path}")
    print(f"Saved tables:  {csv_path}")
    print(f"               {tex_path}  (LaTeX)")

if __name__ == "__main__":
    main()
