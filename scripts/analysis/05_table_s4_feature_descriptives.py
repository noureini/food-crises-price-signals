"""
Analysis step 5 -- SI Table S4

Descriptive statistics and stationarity tests for the 33 MDN input features.

Inputs (read):
    data/processed/test.parquet
    data/processed/test_extended.parquet
    data/processed/train.parquet
    data/processed/validation.parquet

Outputs (written):
    outputs/tables/tab_descstats_33_features.csv
    outputs/tables/TableS4_feature_descriptives.tex

Run:
    uv run python scripts/analysis/05_table_s4_feature_descriptives.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Generate the descriptive-statistics table for the modelling features
used in the mixture-density network.  Pools observations across the
four temporal splits (train + validation + test + extended) and
produces a LaTeX ``sidewaystable`` (SI Table S4) with the statistical
columns:

   Mean, Median, Min, Max, SD, Skewness, Kurtosis,
   AC(1), AC(2), Ljung-Box(3), Ljung-Box(6),
   Augmented Dickey-Fuller, KPSS, N.

Variables are reported on the BASE underlying series (not on each
individual lag); lags share the autocorrelation and stationarity
properties of their base series.

Output
------
    outputs/tables/TableS4_feature_descriptives.tex   (LaTeX sidewaystable)
    outputs/tables/tab_descstats_33_features.csv   (raw numerical values)
"""

from __future__ import annotations


import warnings

from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np

import pandas as pd

from scipy import stats

from statsmodels.stats.diagnostic import acorr_ljungbox

from statsmodels.tools.sm_exceptions import InterpolationWarning

from statsmodels.tsa.stattools import adfuller, kpss

# Suppress the benign KPSS InterpolationWarning: it just means the test
# statistic is outside the look-up table, so the reported p-value is the
# boundary value (the actual p is more extreme).
warnings.simplefilter("ignore", InterpolationWarning)

from sahel_signals.config import load_config

# (label, column, kind)
# kind in {"continuous", "dummy", "static"}
#   continuous : full stats incl. time-series tests on pooled series
#   dummy      : binary indicator; report share (= mean) and N only
#   static     : one value per market; describe across markets, no TS tests
VARIABLES = [
    # ---- 1. Price dynamics (8 features) ---------------------------------
    ("$y_{m,t-1}$, own-market log-return, lag 1",
        "lag1_return_price", "continuous"),
    ("$y_{m,t-2}$, own-market log-return, lag 2",
        "lag2_return_price", "continuous"),
    ("Nearest market 1, return lag 1",
        "lag1_return_price_nearest_market_1", "continuous"),
    ("Nearest market 1, return lag 2",
        "lag2_return_price_nearest_market_1", "continuous"),
    ("Nearest market 2, return lag 1",
        "lag1_return_price_nearest_market_2", "continuous"),
    ("Nearest market 2, return lag 2",
        "lag2_return_price_nearest_market_2", "continuous"),
    ("Nearest market 3, return lag 1",
        "lag1_return_price_nearest_market_3", "continuous"),
    ("Nearest market 3, return lag 2",
        "lag2_return_price_nearest_market_3", "continuous"),

    # ---- 2. Country dummies (2, Mali reference) -------------------------
    ("Country = Burkina Faso", "Country_Burkina", "dummy"),
    ("Country = Niger", "Country_Niger", "dummy"),

    # ---- 3. Local precipitation (1) -------------------------------------
    ("Precipitation first-difference, lag 1",
        "lag1_Precipitation_diff", "continuous"),

    # ---- 4. Calendar seasonality (4) ------------------------------------
    ("$\\mathbf{1}\\{\\text{Ramadan}\\}$",
        "is_ramadan", "dummy"),
    ("$\\mathbf{1}\\{\\text{lean season, Jun-Aug}\\}$",
        "is_lean", "dummy"),
    ("$\\mathbf{1}\\{\\text{harvest, Oct}\\}$",
        "is_harvest", "dummy"),
    ("$\\mathbf{1}\\{\\text{post-harvest, Nov-Jan}\\}$",
        "is_post_harvest", "dummy"),

    # ---- 5. Global macro signals (3, all lag-1) -------------------------
    ("FAO Cereal Price Index return, lag 1",
        "lag1_fao_cereal_index_return", "continuous"),
    ("Brent crude oil return, lag 1",
        "lag1_oil_brent_return", "continuous"),
    ("Country CPI month-on-month inflation, lag 1",
        "lag1_cpi_mom_inflation", "continuous"),

    # ---- 6. Substitute cereals (4) --------------------------------------
    ("National sorghum return, lag 1",
        "national_sorghum_return_lag1", "continuous"),
    ("National sorghum return, lag 2",
        "national_sorghum_return_lag2", "continuous"),
    ("Admin1 sorghum return, lag 1",
        "admin1_sorghum_return_lag1", "continuous"),
    ("Admin1 sorghum return, lag 2",
        "admin1_sorghum_return_lag2", "continuous"),

    # ---- 7. Conflict (HAPI three-channel, 3 features) -------------------
    (r"$\Delta\log(1+\cdot)$ civ.-targeting fatalities, lag 1",
        "lag1_dlog1p_civilian_targeting_fatalities", "continuous"),
    (r"$\Delta\log(1+\cdot)$ civ.-targeting fatalities, lag 2",
        "lag2_dlog1p_civilian_targeting_fatalities", "continuous"),
    (r"$\Delta\log(1+\cdot)$ demonstration events, lag 2",
        "lag2_dlog1p_demonstration_events", "continuous"),

    # ---- 8. Earth-observation supply signals (5) ------------------------
    ("CHIRPS rainfall $z$-score, lag 1",
        "lag1_chirps_rainfall_z", "continuous"),
    ("$\\Delta$ MODIS NDVI anomaly $z$-score, lag 1",
        "lag1_ndvi_anomaly_z_diff", "continuous"),
    ("$\\Delta$ FLDAS surface SM $z$-score, lag 1",
        "lag1_fldas_soil_moisture_surface_z_diff", "continuous"),
    ("$\\Delta$ FLDAS rootzone SM $z$-score, lag 1",
        "lag1_fldas_soil_moisture_rootzone_z_diff", "continuous"),
    ("$\\Delta$ Previous-season NDVI (Jul-Oct) $z$-score",
        "previous_season_ndvi_anomaly_z_diff", "continuous"),

    # ---- 9. Static market attributes (3) --------------------------------
    ("Distance to country capital (km)",
        "dist_to_capital_km", "static"),
    ("Mean slope, 50-km buffer (deg)",
        "slope_buffer_mean_deg", "static"),
    ("Motorised travel time to city (min)",
        "travel_time_to_city_min", "static"),
]

GROUPS = [
    ("Price dynamics",                                    list(range(0, 8))),
    ("Country dummies (Mali = reference)",                list(range(8, 10))),
    ("Local precipitation",                               [10]),
    ("Calendar seasonality (planting = reference)",       list(range(11, 15))),
    ("Global macro signals",                              list(range(15, 18))),
    ("Substitute cereals",                                list(range(18, 22))),
    ("Conflict (HAPI three-channel)",                     list(range(22, 25))),
    ("Earth-observation supply signals",                  list(range(25, 30))),
    ("Static market attributes",                          list(range(30, 33))),
]

def _pstars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return r"$^{***}$"
    if p < 0.01:
        return r"$^{**}$"
    if p < 0.05:
        return r"$^{*}$"
    return ""

def _compute_stats(df: pd.DataFrame, col: str,
                       kind: str) -> dict | None:
    """Compute the row of statistics for one variable.

    kind in {"continuous", "dummy", "static"} controls which statistics
    are computed and which are returned as NaN (rendered "--" in LaTeX).
    """
    if col not in df.columns:
        return None
    if kind == "static":
        s = df.groupby("market")[col].first().dropna()
    else:
        s = df[col].dropna()

    if len(s) < 10:
        return None

    # Initialise all stat fields to NaN; selectively populate by kind.
    row: dict[str, float | int] = {
        "mean": np.nan, "median": np.nan, "min": np.nan, "max": np.nan,
        "sd":   np.nan, "skew":   np.nan, "kurt": np.nan,
        "ac1":  np.nan, "ac2":    np.nan,
        "lb3":  np.nan, "lb3_p":  np.nan, "lb6":  np.nan, "lb6_p": np.nan,
        "adf":  np.nan, "adf_p":  np.nan, "kpss": np.nan, "kpss_p": np.nan,
        "n":    int(len(s)),
    }

    if kind == "dummy":
        # Binary indicator: report share (mean) and N only.
        row["mean"] = float(s.mean())
        row["sd"]   = float(s.std(ddof=1))
        return row

    # Continuous (full) or static (full minus time-series tests).
    row["mean"]   = float(s.mean())
    row["median"] = float(s.median())
    row["min"]    = float(s.min())
    row["max"]    = float(s.max())
    row["sd"]     = float(s.std(ddof=1))
    row["skew"]   = float(stats.skew(s))
    row["kurt"]   = float(stats.kurtosis(s))

    if kind == "static":
        return row

    # Time-series diagnostics on the pooled series.
    try:
        lb = acorr_ljungbox(s, lags=[3, 6], return_df=True)
        row["lb3"]   = float(lb["lb_stat"].iloc[0])
        row["lb3_p"] = float(lb["lb_pvalue"].iloc[0])
        row["lb6"]   = float(lb["lb_stat"].iloc[1])
        row["lb6_p"] = float(lb["lb_pvalue"].iloc[1])
    except Exception:
        pass

    if len(s) > 2:
        row["ac1"] = float(s.autocorr(lag=1))
    if len(s) > 3:
        row["ac2"] = float(s.autocorr(lag=2))

    try:
        adf_res = adfuller(s, maxlag=3, autolag=None)
        row["adf"]   = float(adf_res[0])
        row["adf_p"] = float(adf_res[1])
    except Exception:
        pass

    try:
        kpss_res = kpss(s, regression="c", nlags=3)
        row["kpss"]   = float(kpss_res[0])
        row["kpss_p"] = float(kpss_res[1])
    except Exception:
        pass

    return row

def _fmt(v, decimals: int = 3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return f"{v:.{decimals}f}"

def _fmt_stars(stat: float, p: float, decimals: int = 2) -> str:
    if stat is None or not np.isfinite(stat):
        return "--"
    return f"{stat:.{decimals}f}{_pstars(p)}"

def main() -> int:
    cfg = load_config()
    root = Path(cfg.root)

    dfs = []
    for split_name in ("train", "validation", "test", "test_extended"):
        path = root / "data" / "processed" / f"{split_name}.parquet"
        if path.exists():
            dfs.append(pd.read_parquet(path))
            print(f"  Loaded {split_name}: {path.name}")
        else:
            print(f"  WARNING: {path} not found")

    if not dfs:
        print("ERROR: no panels loaded")
        return 1

    df = pd.concat(dfs, ignore_index=True)
    print(f"  Pooled panel: {len(df):,} market-month rows, "
            f"{df.shape[1]} columns")

    # Compute stats
    stat_rows = []
    for i, (label, col, kind) in enumerate(VARIABLES):
        r = _compute_stats(df, col, kind)
        if r is None:
            print(f"  WARNING: '{col}' missing or insufficient")
            r = {k: np.nan for k in ("mean", "median", "min", "max", "sd",
                                          "skew", "kurt", "ac1", "ac2",
                                          "lb3", "lb3_p", "lb6", "lb6_p",
                                          "adf", "adf_p", "kpss", "kpss_p",
                                          "n")}
        r["label"]  = label
        r["index"]  = i
        r["kind"]   = kind
        r["column"] = col
        stat_rows.append(r)
    df_stats = pd.DataFrame(stat_rows)

    # Build LaTeX
    out_lines = []
    out_lines.append(r"\begin{sidewaystable}[!ht]")
    out_lines.append(r"\centering")
    out_lines.append(r"\scriptsize")
    out_lines.append(
        r"\caption{\textbf{Descriptive statistics for the 33 features "
        r"used in the mixture-density network.}}")
    out_lines.append(r"\label{tab:DESCSTATS}")
    out_lines.append(r"\begin{tabular}{l " + "r " * 14 + "}")
    out_lines.append(r"\toprule")
    out_lines.append(
        r"\textbf{Variable} & "
        r"\textbf{Mean} & \textbf{Median} & \textbf{Min} & \textbf{Max} & "
        r"\textbf{SD} & \textbf{Skew} & \textbf{Kurt} & "
        r"\textbf{AC(1)} & \textbf{AC(2)} & "
        r"\textbf{LB(3)} & \textbf{LB(6)} & "
        r"\textbf{ADF} & \textbf{KPSS} & "
        r"$\boldsymbol{N}$ \\")
    out_lines.append(r"\midrule")

    for group_label, indices in GROUPS:
        out_lines.append(r"\addlinespace[0.2em]")
        out_lines.append(
            rf"\multicolumn{{15}}{{l}}{{\textit{{{group_label}}}}} \\")
        for idx in indices:
            r = df_stats[df_stats["index"] == idx].iloc[0]
            kind = r["kind"]
            cells = [r["label"], _fmt(r["mean"])]
            if kind == "dummy":
                # Binary indicator: report share and N only.
                cells += [
                    "--", "--", "--",   # median, min, max
                    _fmt(r["sd"]),
                    "--", "--",          # skew, kurt
                    "--", "--",          # AC(1), AC(2)
                    "--", "--",          # LB(3), LB(6)
                    "--", "--",          # ADF, KPSS
                    f"{int(r['n']):,}" if np.isfinite(r["n"]) else "--",
                ]
            elif kind == "static":
                # Static market attribute: full descriptive, no TS tests.
                cells += [
                    _fmt(r["median"]),
                    _fmt(r["min"], 3),
                    _fmt(r["max"], 3),
                    _fmt(r["sd"]),
                    _fmt(r["skew"], 2),
                    _fmt(r["kurt"], 2),
                    "--", "--",          # AC(1), AC(2)
                    "--", "--",          # LB(3), LB(6)
                    "--", "--",          # ADF, KPSS
                    f"{int(r['n']):,}" if np.isfinite(r["n"]) else "--",
                ]
            else:  # continuous
                cells += [
                    _fmt(r["median"]),
                    _fmt(r["min"], 3),
                    _fmt(r["max"], 3),
                    _fmt(r["sd"]),
                    _fmt(r["skew"], 2),
                    _fmt(r["kurt"], 2),
                    # AC(1)/AC(2) are point estimates and are NOT starred:
                    # the Ljung-Box p tests joint serial dependence over 3 or
                    # 6 lags, not the individual coefficient. The Ljung-Box
                    # columns carry that test.
                    f"{r['ac1']:.3f}" if np.isfinite(r["ac1"]) else "--",
                    f"{r['ac2']:.3f}" if np.isfinite(r["ac2"]) else "--",
                    _fmt_stars(r["lb3"], r["lb3_p"], 1),
                    _fmt_stars(r["lb6"], r["lb6_p"], 1),
                    _fmt_stars(r["adf"], r["adf_p"], 2),
                    _fmt(r["kpss"], 3),
                    f"{int(r['n']):,}" if np.isfinite(r["n"]) else "--",
                ]
            out_lines.append(" & ".join(cells) + r" \\")
        out_lines.append(r"\addlinespace[0.3em]")

    out_lines.append(r"\bottomrule")
    out_lines.append(r"\end{tabular}")
    out_lines.append(r"\begin{minipage}{\linewidth}\footnotesize")
    out_lines.append(
        r"\textbf{Notes.}  Summary statistics for the thirty-three "
        r"features entering the mixture-density network, reported on "
        r"the pooled panel spanning January 2003 to June 2025 and "
        r"combining the training, validation, test, and extended "
        r"windows.  Each row corresponds to one feature as it enters "
        r"the model.  For continuous features, the Mean, Median, "
        r"Minimum, Maximum, and Standard Deviation describe the "
        r"unconditional distribution; Skewness and Kurtosis (excess) "
        r"are the third and fourth standardised moments; AC($k$) is "
        r"the $k$-th order autocorrelation on the pooled series; "
        r"LB($k$) the Ljung-Box $Q$-statistic at lag $k$; ADF the "
        r"Augmented Dickey-Fuller test statistic with three lags "
        r"under the null of a unit root; KPSS the Kwiatkowski-"
        r"Phillips-Schmidt-Shin test statistic with three lags under "
        r"the null of stationarity.  For country and calendar dummy "
        r"indicators, the Mean column reports the in-sample share "
        r"(fraction of observations with the indicator equal to one); "
        r"all other columns are not applicable.  For static "
        r"market-level attributes (distance to capital, 50-km slope, "
        r"travel time), descriptive statistics are computed across "
        r"the cross-section of 57 markets and time-series diagnostics "
        r"do not apply.  Significance: $^{*}\,p<0.05$; $^{**}\,p<0.01$; "
        r"$^{***}\,p<0.001$.")
    out_lines.append(r"\end{minipage}")
    out_lines.append(r"\end{sidewaystable}")

    out_tex = root / "outputs" / "tables" / "TableS4_feature_descriptives.tex"
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(out_lines), encoding="utf-8")
    print(f"\n  Wrote {out_tex}")

    out_csv = out_tex.with_suffix(".csv")
    df_stats.drop(columns=["index"]).to_csv(
        out_csv, index=False, float_format="%.6g")
    print(f"  Wrote {out_csv}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
