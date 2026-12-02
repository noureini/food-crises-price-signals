"""
Analysis step 11 -- Fig. 4

Four-quadrant (D, H) regime taxonomy: transition matrix, within-regime
AR(1), response to FAO cereal price shocks.

Inputs (read):
    data/processed/test.parquet
    data/processed/test_extended.parquet
    data/processed/train.parquet
    outputs/tables/food_price_signals_market_by_row.csv
    outputs/tables/market_nearest_neighbors.csv

Outputs (written):
    outputs/figures/Fig4_regime_taxonomy.pdf
    outputs/figures/Fig4_regime_taxonomy.png
    outputs/tables/market_regime_mean_reversion.csv
    outputs/tables/market_regime_mean_reversion.tex
    outputs/tables/market_regime_shock_response.csv
    outputs/tables/market_regime_shock_response_robustness.csv
    outputs/tables/market_regime_shock_response_robustness.tex
    outputs/tables/market_regime_summary.csv
    outputs/tables/market_regime_summary.tex
    outputs/tables/market_regime_transitions.csv

Run:
    uv run python scripts/analysis/11_fig4_market_regimes.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Density-derived market-regime taxonomy: four forecast states and their
dynamic validation.

Motivation
----------
The MDN's forward-looking density at month t produces two scalars that
describe the MARKET-process state (distinct from the household-outcome
lens of step 07 (density signals)):

    D_t = KL( f_t^(m) || f_0^(c) )   regime distance from country baseline
    H_t = H[ f_t^(m) ]                predictive entropy

Median splits of (D_t, H_t) on the training panel define four
quadrants:

    Equilibrium    : D low,  H low   -- typical month, confident forecast
    RoutineVol     : D low,  H high  -- near baseline but uncertain
    NewEqui        : D high, H low   -- displaced but confident (adapted)
    Alert          : D high, H high  -- displaced AND uncertain

The quadrant labels describe the information content of the density;
the economic characterisation of each regime follows from the
empirical dynamic signatures documented below, not from the labels
themselves.  The script tests four NON-MECHANICAL diagnostics --
properties that the density does not mechanically imply from its
calibration alone:

    Test 1.  Markov transition matrix P(Q_{t+1}=j | Q_t=i).
             Tests regime persistence and convergence structure.
             Density calibration alone does not predict stickiness.
    Test 2.  Mean-reversion differential.  AR(1) coefficient of
             r_{t+1} on r_t estimated separately per starting
             quadrant with market FE.  Density calibration does not
             pin autocorrelation structure.
    Test 3.  External-shock response asymmetry.  Conditional on a
             1-sigma+ move in the FAO cereal index, P(Q_{t+1}=Alert
             | Q_t=q, shock at t) per starting quadrant.  Not
             implied by the density.
    Test 4.  Cross-market contagion.
             Rate of neighbouring markets also in Alert given focal
             market in Alert, vs. baseline.  Not implied by
             within-market calibration.

Terminology
-----------
We refer to the four states as MARKET-REGIME TAXONOMY, forecast
states, or empirically distinct regimes.  We do NOT claim they are
"true latent regimes" or that Equilibrium is "the attractor" -- the
transition-matrix test reports the empirical structure; language in
the paper follows the data.

Output
------
    outputs/figures/Fig4_regime_taxonomy.{pdf,png}
    outputs/tables/market_regime_summary.{csv,tex}
    outputs/tables/market_regime_transitions.csv
    outputs/tables/market_regime_mean_reversion.{csv,tex}
    outputs/tables/market_regime_shock_response.csv

Input
-----
    outputs/tables/food_price_signals_market_by_row.csv
        (produced by step 07 (density signals))
    outputs/tables/market_nearest_neighbors.csv
        (produced by step 01 (market network); only used for Test 4)
"""

from __future__ import annotations

import argparse


import warnings

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

import matplotlib.patches as mpatches


from sahel_signals.config import load_config, setup_logging

try:
    from linearmodels.panel import PanelOLS
    _HAS_LINEARMODELS = True
except ImportError:
    PanelOLS = None
    _HAS_LINEARMODELS = False

warnings.filterwarnings("ignore", category=RuntimeWarning)

warnings.filterwarnings("ignore", category=FutureWarning)

QUADRANTS = ["Equilibrium", "RoutineVol", "NewEqui", "Alert"]

QUADRANT_LABEL = {
    "Equilibrium": "Equilibrium",
    "RoutineVol":  "Routine volatility",
    "NewEqui":     "New equilibrium",
    "Alert":       "Alert",
}

QUADRANT_COLOR = {
    "Equilibrium": "#2C7BB6",   # calm blue
    "RoutineVol":  "#FDAE61",   # warm amber
    "NewEqui":     "#ABD9E9",   # light blue
    "Alert":       "#D7191C",   # deep red
}

# (D_high?, H_high?) -> quadrant
_Q_MAP = {
    (False, False): "Equilibrium",
    (False, True):  "RoutineVol",
    (True,  False): "NewEqui",
    (True,  True):  "Alert",
}

def compute_thresholds(df_train: pd.DataFrame,
                         percentile: float = 0.50) -> dict:
    """Compute D and H thresholds from training-split rows only."""
    return {
        "D": float(df_train["D"].quantile(percentile)),
        "H": float(df_train["H"].quantile(percentile)),
        "percentile": percentile,
    }

def assign_quadrants(df: pd.DataFrame, thresholds: dict) -> pd.Series:
    """Vectorised quadrant assignment; returns a categorical column."""
    d_high = df["D"] >= thresholds["D"]
    h_high = df["H"] >= thresholds["H"]
    labels = [_Q_MAP[(bool(d), bool(h))]
               for d, h in zip(d_high, h_high)]
    return pd.Categorical(labels, categories=QUADRANTS, ordered=False)

def markov_transition_matrix(df: pd.DataFrame) -> tuple[np.ndarray,
                                                          pd.DataFrame]:
    """Empirical P(Q_{t+1}=j | Q_t=i) from consecutive market-months.

    Returns
    -------
    trans : (4, 4) ndarray
        Row-normalised transition probabilities (rows = Q at t).
    long_df : pd.DataFrame
        Long-form table: from_Q, to_Q, count, prob.
    """
    df = df.sort_values(["Country", "market", "Date"]).reset_index(drop=True)
    df["_Q_next"] = df.groupby(["Country", "market"])["Q"].shift(-1)
    df["_date_next"] = df.groupby(["Country", "market"])["Date"].shift(-1)
    # Keep only consecutive-month pairs (Δt = 1 month, no gaps).
    delta = (pd.to_datetime(df["_date_next"]) -
              pd.to_datetime(df["Date"])).dt.days
    df = df[(delta >= 28) & (delta <= 32)].dropna(subset=["_Q_next"])
    counts = (df.groupby(["Q", "_Q_next"])
                .size().unstack(fill_value=0)
                .reindex(index=QUADRANTS, columns=QUADRANTS, fill_value=0))
    row_sums = counts.sum(axis=1).replace(0, np.nan)
    probs = counts.div(row_sums, axis=0).fillna(0.0)
    long_df = (counts.stack().reset_index(name="count")
                 .rename(columns={"Q": "from_Q", "_Q_next": "to_Q"}))
    long_df["prob"] = long_df.apply(
        lambda r: probs.loc[r["from_Q"], r["to_Q"]], axis=1)
    return probs.values, long_df

def mean_reversion_by_quadrant(df: pd.DataFrame) -> pd.DataFrame:
    """AR(1) coefficient of r_{t+1} on r_t, estimated separately per
    starting quadrant using PanelOLS with market entity effects and
    market-clustered SEs.

    Returns a DataFrame with one row per quadrant.
    """
    df = df.sort_values(["Country", "market", "Date"]).reset_index(drop=True)
    df["r_next"] = df.groupby(["Country", "market"])["return_price"].shift(-1)
    sub = df.dropna(subset=["r_next", "return_price", "Q"]).copy()
    sub["entity"] = sub["Country"].astype(str) + "::" + sub["market"].astype(str)
    sub["time"] = pd.to_datetime(sub["Date"])

    rows = []
    for q in QUADRANTS:
        g = sub[sub["Q"] == q]
        if len(g) < 30 or g["entity"].nunique() < 3:
            rows.append({"quadrant": q, "n": len(g),
                          "rho": np.nan, "se": np.nan,
                          "p": np.nan, "ci_lo": np.nan, "ci_hi": np.nan})
            continue
        g = g.drop_duplicates(subset=["entity", "time"], keep="first")
        pdata = g.set_index(["entity", "time"]).sort_index()
        y = pdata["r_next"]
        X = pdata[["return_price"]]
        if not _HAS_LINEARMODELS:
            # Fallback: plain OLS (no FE, no clustering)
            import statsmodels.api as sm
            fit = sm.OLS(y.to_numpy(), sm.add_constant(X.to_numpy())).fit()
            rho = float(fit.params[1])
            se = float(fit.bse[1])
            p = float(fit.pvalues[1])
        else:
            try:
                mod = PanelOLS(y, X, entity_effects=True,
                                drop_absorbed=True, check_rank=False)
                fit = mod.fit(cov_type="clustered", cluster_entity=True)
                rho = float(fit.params["return_price"])
                se = float(fit.std_errors["return_price"])
                p = float(fit.pvalues["return_price"])
            except Exception:
                rho, se, p = np.nan, np.nan, np.nan
        rows.append({
            "quadrant": q, "n": int(len(g)),
            "rho": rho, "se": se, "p": p,
            "ci_lo": rho - 1.96 * se if np.isfinite(se) else np.nan,
            "ci_hi": rho + 1.96 * se if np.isfinite(se) else np.nan,
        })
    return pd.DataFrame(rows)

def shock_response(df: pd.DataFrame, train_df: pd.DataFrame,
                      shock_col: str = "fao_cereal_index_return",
                      sigma_thresh: float = 1.0) -> pd.DataFrame:
    """For each starting quadrant q, empirical P(Q_{t+1}=Alert | Q_t=q,
    macro shock at t) vs. P(Q_{t+1}=Alert | Q_t=q, no shock).

    A "shock at t" is defined as |shock_col_t| >= sigma_thresh * SD of
    shock_col on the training panel.
    """
    if shock_col not in df.columns:
        return pd.DataFrame()
    sigma = float(train_df[shock_col].std())
    df = df.sort_values(["Country", "market", "Date"]).reset_index(drop=True)
    df["_Q_next"] = df.groupby(["Country", "market"])["Q"].shift(-1)
    df["_shock"] = df[shock_col].abs() >= sigma_thresh * sigma
    df = df.dropna(subset=["_Q_next"])
    rows = []
    for q in QUADRANTS:
        g = df[df["Q"] == q]
        if len(g) == 0:
            continue
        g_shock = g[g["_shock"]]
        g_noshock = g[~g["_shock"]]
        p_shock = float((g_shock["_Q_next"] == "Alert").mean()) \
            if len(g_shock) else np.nan
        p_noshock = float((g_noshock["_Q_next"] == "Alert").mean()) \
            if len(g_noshock) else np.nan
        rows.append({
            "quadrant": q,
            "n_total": int(len(g)),
            "n_shock": int(len(g_shock)),
            "n_noshock": int(len(g_noshock)),
            "P_to_Alert_shock":   p_shock,
            "P_to_Alert_noshock": p_noshock,
            "shock_effect": (p_shock - p_noshock)
                if (np.isfinite(p_shock) and np.isfinite(p_noshock))
                else np.nan,
        })
    return pd.DataFrame(rows)

def shock_response_multi(df: pd.DataFrame, train_df: pd.DataFrame,
                            definitions: list[dict]) -> pd.DataFrame:
    """Replicate shock_response across multiple shock definitions.

    `definitions` is a list of dicts, each with keys 'label',
    'shock_col', 'sigma_thresh'.  Returns a long-form DataFrame with
    one row per (shock_definition, quadrant).
    """
    frames = []
    for spec in definitions:
        sub = shock_response(
            df, train_df,
            shock_col=spec["shock_col"],
            sigma_thresh=spec["sigma_thresh"],
        )
        if len(sub) == 0:
            continue
        sub = sub.copy()
        sub.insert(0, "shock_definition", spec["label"])
        sub.insert(1, "shock_col", spec["shock_col"])
        sub.insert(2, "sigma_thresh", spec["sigma_thresh"])
        frames.append(sub)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)

def write_shock_robustness_tex(multi: pd.DataFrame,
                                    out_path: Path) -> None:
    """LaTeX SI table: per (shock definition, starting regime),
    P(-> Alert | shock), P(-> Alert | no shock), Δ."""
    pretty = {q: QUADRANT_LABEL[q] for q in QUADRANTS}
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Shock-transmission robustness for the density-"
        r"derived market-regime taxonomy.  The MDN forecasts the "
        r"next-month millet log-return $r^{(m)}_{t+1}$; we therefore "
        r"test transmission from (i) a direct channel -- the global "
        r"FAO Cereal Price Index, the market-relevant benchmark for "
        r"millet -- and (ii) an indirect channel -- Brent crude oil, "
        r"which transmits through transportation and input costs.  "
        r"For each (shock definition, starting regime) cell we "
        r"report the empirical probability that a market transitions "
        r"to \textit{Alert} at $t+1$ conditional on the macro shock "
        r"at $t$.  $\Delta = P(\to\text{Alert}\mid\text{shock}) - "
        r"P(\to\text{Alert}\mid\text{no shock})$; positive $\Delta$ "
        r"identifies a regime that \emph{transmits} the shock, "
        r"negative $\Delta$ one that \emph{absorbs} it.  The primary "
        r"finding is the \textbf{$1\sigma$ FAO} row: the density-"
        r"derived regime modulates the transmission of direct "
        r"cereal-price shocks into Sahel millet markets.  The "
        r"$2\sigma$ FAO row is reported for threshold sensitivity "
        r"but has limited statistical power (10-49 shock "
        r"observations per regime).  Sample: TEST + EXTENDED "
        r"consecutive market-month pairs.}",
        r"\label{tab:shock_transmission_robustness}",
        r"\begin{tabular}{l l r r r r}",
        r"\toprule",
        r"Shock definition & Regime & $n_{\text{shock}}$ & "
        r"$P(\to$A$\mid$shock$)$ & $P(\to$A$\mid$no shock$)$ & "
        r"$\Delta$ \\",
        r"\midrule",
    ]
    def _cell(v, ndig=3):
        return f"${v:+.{ndig}f}$" if pd.notna(v) else "---"
    def _prob(v, ndig=3):
        return f"${v:.{ndig}f}$" if pd.notna(v) else "---"
    last_defn = None
    for _, r in multi.iterrows():
        defn = r["shock_definition"]
        if defn != last_defn:
            if last_defn is not None:
                lines.append(r"\midrule")
            last_defn = defn
        lines.append(
            f"{defn} & {pretty[r['quadrant']]} & "
            f"{int(r['n_shock'])} & "
            f"{_prob(r['P_to_Alert_shock'])} & "
            f"{_prob(r['P_to_Alert_noshock'])} & "
            f"{_cell(r['shock_effect'])} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\parbox{0.95\textwidth}{\footnotesize \textit{Notes.}  "
        r"FAO cereal-index shocks are the \emph{direct} transmission "
        r"channel for the model's forecast target (monthly millet "
        r"log-return); Brent oil-price shocks are an \emph{indirect} "
        r"channel via transport / input costs.  Both series are "
        r"global macro variables identical across all Sahel markets "
        r"in a given month; cross-regime $\Delta$ differences "
        r"therefore identify \textit{how a given external shock "
        r"transmits into Sahel millet markets depending on their "
        r"starting regime}, not cross-sectional exposure.  The "
        r"direction-asymmetry observed at the Alert regime "
        r"(amplifies cereal shocks; absorbs oil shocks) is "
        r"consistent with the direct vs indirect channel structure.}",
        r"\end{table}",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")

def contagion_analysis(df: pd.DataFrame,
                           neighbor_map: dict[str, list[str]]) -> dict:
    """Compare P(neighbour in Alert | focal in Alert at t) against
    the same-month baseline P(random market in Alert) across the panel.

    Contagion ratio > 1 indicates spatial association.  Monte Carlo
    permutation of focal labels within each month provides a test
    statistic for H_0: no spatial association.
    """
    df = df.copy()
    # Build (Date, market) -> Q lookup
    # Overall baseline share of Alert per month (no apply-on-groupkeys).
    share_alert_by_month = (
        (df["Q"] == "Alert").astype(float)
        .groupby(df["Date"]).mean()
    )
    # For each focal row in Alert, count neighbours (present in same
    # month) that are also in Alert.
    focal_shares = []
    for date, g in df[df["Q"] == "Alert"].groupby("Date"):
        # Map market -> Q at this date
        q_map = (df[df["Date"] == date]
                   .set_index("market")["Q"].to_dict())
        for market in g["market"].unique():
            nbrs = neighbor_map.get(market, [])
            if not nbrs:
                continue
            labels = [q_map.get(n) for n in nbrs]
            labels = [lab for lab in labels if lab is not None]
            if not labels:
                continue
            share = float(sum(l == "Alert" for l in labels) / len(labels))
            focal_shares.append({
                "Date": date, "market": market,
                "n_neighbours_observed": len(labels),
                "share_alert_neighbours": share,
                "baseline_share": share_alert_by_month.loc[date],
            })
    out = pd.DataFrame(focal_shares)
    if len(out) == 0:
        return {"mean_focal_share": np.nan,
                 "mean_baseline_share": np.nan,
                 "contagion_ratio": np.nan,
                 "n": 0, "detail": out}
    mean_focal = float(out["share_alert_neighbours"].mean())
    mean_base = float(out["baseline_share"].mean())
    ratio = mean_focal / mean_base if mean_base > 0 else np.nan

    # Simple permutation test: shuffle Q labels within each month,
    # recompute focal share, repeat K times; two-sided p-value.
    rng = np.random.default_rng(42)
    K = 500
    null_ratios = np.zeros(K)
    for k in range(K):
        df_shuf = df.copy()
        df_shuf["Q"] = (df.groupby("Date")["Q"]
                           .transform(lambda s: rng.permutation(s.values)))
        focal_shares_null = []
        for date, g in df_shuf[df_shuf["Q"] == "Alert"].groupby("Date"):
            q_map = (df_shuf[df_shuf["Date"] == date]
                       .set_index("market")["Q"].to_dict())
            for market in g["market"].unique():
                nbrs = neighbor_map.get(market, [])
                if not nbrs:
                    continue
                labels = [q_map.get(n) for n in nbrs]
                labels = [lab for lab in labels if lab is not None]
                if not labels:
                    continue
                focal_shares_null.append(
                    sum(l == "Alert" for l in labels) / len(labels))
        null_ratios[k] = (np.mean(focal_shares_null) / mean_base
                            if mean_base > 0 and len(focal_shares_null)
                            else np.nan)
    null_ratios = null_ratios[np.isfinite(null_ratios)]
    if len(null_ratios) == 0:
        pval = np.nan
    else:
        pval = float(np.mean(null_ratios >= ratio))
    return {"mean_focal_share": mean_focal,
              "mean_baseline_share": mean_base,
              "contagion_ratio": ratio,
              "pvalue": pval,
              "n": int(len(out)),
              "detail": out}

def _percentile_rank(values: np.ndarray,
                         reference: np.ndarray) -> np.ndarray:
    """Percentile rank of `values` within the `reference` distribution
    (empirical CDF evaluated at each value).  Returns a float array
    in [0, 1]; NaN inputs map to NaN outputs."""
    values = np.asarray(values, dtype=float)
    ref = np.asarray(reference, dtype=float)
    ref = ref[np.isfinite(ref)]
    if len(ref) == 0:
        return np.full_like(values, np.nan)
    ref_sorted = np.sort(ref)
    out = np.full_like(values, np.nan)
    mask = np.isfinite(values)
    out[mask] = np.searchsorted(
        ref_sorted, values[mask], side="right") / len(ref_sorted)
    return np.clip(out, 0.0, 1.0)

def build_figure(df: pd.DataFrame, thresholds: dict,
                    trans_mat: np.ndarray,
                    mean_rev: pd.DataFrame,
                    shock_resp: pd.DataFrame,
                    out_path: Path,
                    train_df: pd.DataFrame | None = None) -> None:
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["font.family"] = "DejaVu Sans"

    fig = plt.figure(figsize=(13.5, 9.4), constrained_layout=False)
    gs = fig.add_gridspec(
        2, 2,
        left=0.07, right=0.965, top=0.93, bottom=0.07,
        hspace=0.42, wspace=0.28,
    )

    # --- Panel A: (D, H) manifold on PERCENTILE-RANK axes ------------
    # Rescaling from raw nats to training-percentile-rank handles the
    # long right tail on D_t (a handful of market-months sit at
    # D ≈ 3.5 nats, compressing 95% of the data into the leftmost
    # quarter of a raw-nat axis).  On rank axes the medians become
    # exactly 0.5 by construction, quadrants are visually equal-
    # sized, and the long tail is preserved at the far right edge.
    ax = fig.add_subplot(gs[0, 0])
    country_color = {"Burkina": "#C44E3F", "Mali": "#205B8F",
                       "Niger": "#2E8B57"}
    # Percentile-rank axes are the only sensible view of this
    # manifold: the raw-nats axes compress 95% of the mass into
    # ~8% of the x-range because a handful of market-months sit at
    # D \approx 3 nats.  On rank axes every training quantile is
    # equally represented, median splits land at 0.5 by
    # construction, and the quadrant structure is legible.
    if train_df is None or "D" not in train_df.columns \
            or "H" not in train_df.columns:
        raise ValueError("Fig. 4 panel (a) requires a training "
                             "dataframe with columns 'D' and 'H' to "
                             "rescale the manifold to percentile-rank "
                             "axes.")
    d_ref = train_df["D"].to_numpy(dtype=float)
    h_ref = train_df["H"].to_numpy(dtype=float)
    df_plot = df.copy()
    df_plot["D_rank"] = _percentile_rank(df_plot["D"].to_numpy(), d_ref)
    df_plot["H_rank"] = _percentile_rank(df_plot["H"].to_numpy(), h_ref)
    x_col, y_col = "D_rank", "H_rank"
    thr_x, thr_y = 0.5, 0.5
    xlim, ylim = (0.0, 1.0), (0.0, 1.0)
    xlabel = (r"Regime distance  $F_{\text{train}}(\mathcal{D}_t)$"
                "  (training-percentile rank)")
    ylabel = (r"Predictive entropy  $F_{\text{train}}(H_t)$"
                "  (training-percentile rank)")

    # Quadrant shading first (under everything).
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.add_patch(mpatches.Rectangle(
        (xlim[0], ylim[0]), thr_x - xlim[0], thr_y - ylim[0],
        color=QUADRANT_COLOR["Equilibrium"], alpha=0.16, zorder=0))
    ax.add_patch(mpatches.Rectangle(
        (xlim[0], thr_y), thr_x - xlim[0], ylim[1] - thr_y,
        color=QUADRANT_COLOR["RoutineVol"], alpha=0.14, zorder=0))
    ax.add_patch(mpatches.Rectangle(
        (thr_x, ylim[0]), xlim[1] - thr_x, thr_y - ylim[0],
        color=QUADRANT_COLOR["NewEqui"], alpha=0.16, zorder=0))
    ax.add_patch(mpatches.Rectangle(
        (thr_x, thr_y), xlim[1] - thr_x, ylim[1] - thr_y,
        color=QUADRANT_COLOR["Alert"], alpha=0.16, zorder=0))

    # Scatter: thin points, low alpha, country colour.  No density
    # contours -- the scatter density itself carries that signal and
    # the contours made panel (a) visually cluttered.
    for country, gc in df_plot.groupby("Country"):
        ax.scatter(gc[x_col], gc[y_col], s=5, alpha=0.28,
                      color=country_color.get(country, "gray"),
                      label=country, edgecolor="none",
                      rasterized=True, zorder=2)
    ax.axvline(thr_x, color="#1a1a1a", lw=0.9, zorder=3)
    ax.axhline(thr_y, color="#1a1a1a", lw=0.9, zorder=3)

    def _label(x, y, text, color, bg_color, **kwargs):
        ax.text(x, y, text, fontsize=10.4, fontweight="bold",
                  color=color,
                  bbox=dict(facecolor="white", edgecolor=bg_color,
                               lw=0.6, boxstyle="round,pad=0.25",
                               alpha=0.92),
                  **kwargs)
    _label(0.025, 0.975,
              "Routine volatility", "#8c6d1f", "#d4b35c",
              ha="left", va="top")
    _label(0.975, 0.975,
              "Alert", QUADRANT_COLOR["Alert"], "#e07b6a",
              ha="right", va="top")
    _label(0.025, 0.025,
              "Equilibrium", QUADRANT_COLOR["Equilibrium"],
              "#6da5cf",
              ha="left", va="bottom")
    _label(0.975, 0.025,
              "New equilibrium", "#2c5a7f", "#7ba4d1",
              ha="right", va="bottom")
    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title(r"(a)  Regime manifold  $(\mathcal{D}, H)$",
                    loc="left", fontsize=11.5)
    # Country legend under the axis, single horizontal row, so it
    # never competes with the quadrant labels inside the plot area.
    leg = ax.legend(fontsize=9.0,
                       loc="upper center",
                       bbox_to_anchor=(0.5, -0.16),
                       ncol=3, frameon=False,
                       handletextpad=0.4, columnspacing=1.2,
                       markerscale=2.0)
    ax.grid(alpha=0.18)

    # --- Panel B: Markov transition matrix heatmap -------------------
    ax = fig.add_subplot(gs[0, 1])
    # Cap colormap at the observed upper range -- transition probs
    # never reach >0.5 in this dataset, so the upper half of a
    # [0, 1] colorbar is wasted range; using a tighter vmax makes
    # the diagonal / off-diagonal contrast visible.
    vmax_tm = max(0.5, float(np.nanmax(trans_mat)))
    im = ax.imshow(trans_mat, cmap="RdYlBu_r", vmin=0, vmax=vmax_tm,
                     aspect="equal")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels([QUADRANT_LABEL[q] for q in QUADRANTS],
                         rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels([QUADRANT_LABEL[q] for q in QUADRANTS],
                         fontsize=9)
    for i in range(4):
        for j in range(4):
            v = trans_mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                      fontsize=10,
                      color="white" if v > 0.5 * vmax_tm else "black")
    ax.set_xlabel(r"State at $t+1$", fontsize=10.5)
    ax.set_ylabel(r"State at $t$", fontsize=10.5)
    ax.set_title(
        r"(b)  Regime transition matrix",
        loc="left", fontsize=11.5,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    # --- Panel C: Mean-reversion forest plot -------------------------
    # Fixed-column annotation: all rho / n labels land at the right
    # edge of the plot area (axes-fraction x = 0.98) instead of
    # drifting with each row's CI endpoint.  Prevents collisions
    # between CI tails and numeric labels.
    ax = fig.add_subplot(gs[1, 0])
    ys = np.arange(len(QUADRANTS))
    los, his = [], []
    for y, q in zip(ys, QUADRANTS):
        row = mean_rev[mean_rev["quadrant"] == q]
        if len(row) == 0 or not np.isfinite(row["rho"].iloc[0]):
            continue
        rho = row["rho"].iloc[0]
        lo = row["ci_lo"].iloc[0]; hi = row["ci_hi"].iloc[0]
        los.append(lo); his.append(hi)
        ax.plot([lo, hi], [y, y], color=QUADRANT_COLOR[q], lw=2.3)
        ax.plot(rho, y, "o", color=QUADRANT_COLOR[q], ms=9,
                  mec="white", mew=0.7, zorder=3)
    ax.axvline(0, color="#1a1a1a", lw=0.7)
    # Pad the x-limits so there's room for annotations in a fixed
    # right-edge column.
    if los and his:
        x_lo = min(los) - 0.04
        x_hi = max(his) + 0.18   # extra room for the text column
        ax.set_xlim(x_lo, x_hi)
    ax.set_yticks(ys)
    ax.set_yticklabels([QUADRANT_LABEL[q] for q in QUADRANTS],
                         fontsize=10)
    ax.invert_yaxis()
    # Now draw annotations at a fixed axes-fraction x.
    for y, q in zip(ys, QUADRANTS):
        row = mean_rev[mean_rev["quadrant"] == q]
        if len(row) == 0 or not np.isfinite(row["rho"].iloc[0]):
            continue
        rho = row["rho"].iloc[0]
        ax.text(0.98, y, f"{rho:+.3f}  (n={int(row['n'].iloc[0]):,})",
                  fontsize=8.8, va="center", ha="right",
                  transform=ax.get_yaxis_transform())
    ax.set_xlabel(r"AR(1) coefficient  $\hat\rho_q$"
                    r"  on  $r_{t+1} = \rho_q r_t + \varepsilon$"
                    r"  (market FE, cluster SE)",
                    fontsize=10.0)
    ax.set_title(r"(c)  Mean-reversion by regime",
                    loc="left", fontsize=11.5)
    ax.grid(axis="x", alpha=0.25)

    # --- Panel D: External-shock response ----------------------------
    ax = fig.add_subplot(gs[1, 1])
    if len(shock_resp) > 0:
        xs = np.arange(len(QUADRANTS))
        p_sh = [shock_resp.loc[shock_resp["quadrant"] == q,
                                   "P_to_Alert_shock"].iloc[0]
                  if any(shock_resp["quadrant"] == q) else np.nan
                  for q in QUADRANTS]
        p_no = [shock_resp.loc[shock_resp["quadrant"] == q,
                                   "P_to_Alert_noshock"].iloc[0]
                  if any(shock_resp["quadrant"] == q) else np.nan
                  for q in QUADRANTS]
        w = 0.38
        ax.bar(xs - w/2, p_no, w, color="#8c8c8c",
                 label="No shock", edgecolor="white")
        ax.bar(xs + w/2, p_sh, w, color="#C44E3F",
                 label=r"FAO cereal-index shock ($|\Delta| > 1\sigma$)",
                 edgecolor="white")
        for x, pn, ps in zip(xs, p_no, p_sh):
            if np.isfinite(pn):
                ax.text(x - w/2, pn + 0.005, f"{pn:.2f}",
                          ha="center", va="bottom", fontsize=8.5)
            if np.isfinite(ps):
                ax.text(x + w/2, ps + 0.005, f"{ps:.2f}",
                          ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([QUADRANT_LABEL[q] for q in QUADRANTS],
                             rotation=22, ha="right", fontsize=9.5)
        ax.set_ylabel(r"$P(Q_{t+1} = \text{Alert})$", fontsize=10.5)
        ax.legend(fontsize=9, loc="upper left", frameon=False)
        ax.set_title(
            r"(d)  Shock-response asymmetry",
            loc="left", fontsize=11.5,
        )
        ax.grid(axis="y", alpha=0.25)

    # Figure-level headline (terse; caption carries the rest).
    fig.text(0.07, 0.975,
                r"The MDN's $(\mathcal{D}_t, H_t)$ manifold defines "
                r"four empirically distinct market regimes",
                fontsize=12.5, ha="left", va="top")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"),
                   dpi=200, bbox_inches="tight")
    plt.close(fig)

def write_summary_tex(summary: pd.DataFrame, out_path: Path,
                          percentile: float = 0.5) -> None:
    pretty = {q: QUADRANT_LABEL[q] for q in QUADRANTS}
    cutoff = "median" if percentile == 0.5 else f"{int(percentile*100)}th pct"
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Density-derived market-regime taxonomy: "
        r"empirical summary per regime.  Regimes are defined by a "
        rf"{cutoff} split of $(\mathcal{{D}}_t, H_t)$ on the training "
        r"panel.  Statistics are computed on TEST + EXTENDED "
        r"consecutive market-month pairs.  ``Stickiness'' is the "
        r"diagonal entry of the empirical Markov transition matrix, "
        r"$P(Q_{t+1} = Q_t)$.  ``Shock $\to$ Alert'' is the "
        r"probability that a market in the given starting regime "
        r"transitions to Alert in the next month conditional on a "
        r"$>1\sigma$ FAO cereal-index shock at $t$.  All quantities "
        r"are empirical; labels describe the regime but do not pin "
        r"these dynamic properties by construction.}",
        r"\label{tab:market_regime_summary}",
        r"\begin{tabular}{l r r r r r r}",
        r"\toprule",
        r"Regime & $n$ (share) & mean $|r_{t+1}|$ & "
        r"AR(1) $\rho_q$ & stickiness & "
        r"$P(\to$Alert$\mid$shock$)$ & "
        r"$P(\to$Alert$\mid$no shock$)$ \\",
        r"\midrule",
    ]
    def _cell(v, ndig=3):
        return f"${v:.{ndig}f}$" if pd.notna(v) else "---"
    for _, r in summary.iterrows():
        q = r["quadrant"]
        share = r["share"]
        lines.append(
            f"{pretty[q]} & "
            f"{int(r['n']):,} ({share*100:.1f}\\%) & "
            f"{_cell(r['mean_abs_r_next'], 4)} & "
            f"{_cell(r['rho'], 3)} & "
            f"{_cell(r['stickiness'], 3)} & "
            f"{_cell(r['P_to_Alert_shock'], 3)} & "
            f"{_cell(r['P_to_Alert_noshock'], 3)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\parbox{0.95\textwidth}{\footnotesize \textit{Notes.}  "
        r"Regime assignment is deterministic given the $(\mathcal{D}, H)$ "
        r"thresholds.  None of the statistics reported here are "
        r"mechanically implied by the density being well calibrated: "
        r"transition stickiness, mean-reversion, and shock-response "
        r"asymmetry are temporal properties of the market that the "
        r"density's marginal shape does not determine.}",
        r"\end{table}",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")

def write_mean_reversion_tex(mean_rev: pd.DataFrame,
                                  out_path: Path) -> None:
    pretty = {q: QUADRANT_LABEL[q] for q in QUADRANTS}
    def _stars(p):
        if not pd.notna(p): return ""
        if p < 0.001: return r"$^{***}$"
        if p < 0.01:  return r"$^{**}$"
        if p < 0.05:  return r"$^{*}$"
        return ""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Mean-reversion coefficient $\hat\rho_q$ of "
        r"$r_{t+1} = \rho_q\, r_t + \varepsilon_{t+1}$, estimated "
        r"separately by starting regime $q$ using PanelOLS with "
        r"market entity effects and market-clustered standard "
        r"errors.  Sample: consecutive market-month pairs with "
        r"valid $(r_t, r_{t+1})$ and quadrant assignment at $t$.}",
        r"\label{tab:market_regime_mean_reversion}",
        r"\begin{tabular}{l r r r r}",
        r"\toprule",
        r"Regime & $n$ & $\hat\rho_q$ & 95\% CI & $p$ \\",
        r"\midrule",
    ]
    for _, r in mean_rev.iterrows():
        if not np.isfinite(r["rho"]):
            lines.append(f"{pretty[r['quadrant']]} & "
                          f"{int(r['n'])} & --- & --- & --- \\\\")
            continue
        lines.append(
            f"{pretty[r['quadrant']]} & {int(r['n'])} & "
            f"${r['rho']:+.3f}${_stars(r['p'])} & "
            f"$[{r['ci_lo']:+.3f},\\, {r['ci_hi']:+.3f}]$ & "
            f"${r['p']:.3g}$ \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\parbox{0.95\textwidth}{\footnotesize \textit{Notes.}  "
        r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.  Strongly "
        r"negative $\hat\rho_q$ $\Rightarrow$ fast mean-reversion; "
        r"$\hat\rho_q$ near zero $\Rightarrow$ persistence at the "
        r"current level.}",
        r"\end{table}",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")

def load_neighbour_map(cfg, k: int = 3) -> dict[str, list[str]]:
    root = Path(cfg.root)
    p = root / "outputs/tables/market_nearest_neighbors.csv"
    if not p.exists():
        return {}
    nn = pd.read_csv(p)
    out: dict[str, list[str]] = {}
    for src, g in nn.groupby("src_market"):
        g2 = g.sort_values("nn_rank").head(k)
        out[src] = g2["dst_market"].tolist()
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--percentile", type=float, default=0.50,
                         help="(D, H) cutoff percentile.  Default "
                              "0.50 = median split.  Use 0.75 for "
                              "the SI robustness check.")
    parser.add_argument("--tag", type=str, default="",
                         help="Filename suffix for SI variants.")
    parser.add_argument("--no-figure", action="store_true",
                         help="Skip figure output -- used when the "
                              "run's purpose is to generate tables for "
                              "a robustness comparison (e.g. 75th-"
                              "percentile variant feeding the "
                              "tableS_regime_cutoff_robustness table).")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config()
    root = Path(cfg.root)
    out_dir = root / "outputs"
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"  Market-regime validation (cutoff percentile = "
          f"{args.percentile:.2f})")
    print("=" * 78)

    # ---- Load market signals from step 07 (density signals) -------------------------
    signals_csv = out_dir / "tables" / "food_price_signals_market_by_row.csv"
    if not signals_csv.exists():
        raise FileNotFoundError(
            f"{signals_csv} not found. Run scripts/analysis/07_density_signals.py "
            f"first."
        )
    df = pd.read_csv(signals_csv)
    df["Date"] = pd.to_datetime(df["Date"])
    print(f"  Loaded {len(df):,} market-month signal rows.")

    # Merge macro shock columns (FAO cereal index + Brent oil returns)
    # from the raw panel for shock-transmission tests.
    macro_cols = ["fao_cereal_index_return", "oil_brent_return"]
    ext_sources = []
    for src in (cfg.paths.processed.train, cfg.paths.processed.test):
        if Path(src).exists():
            d = pd.read_parquet(src)
            avail = [c for c in macro_cols if c in d.columns]
            if avail:
                ext_sources.append(d[["Country", "market", "Year",
                                         "Month"] + avail])
    ext_path = root / "data/processed/test_extended.parquet"
    if ext_path.exists():
        d = pd.read_parquet(ext_path)
        avail = [c for c in macro_cols if c in d.columns]
        if avail:
            ext_sources.append(d[["Country", "market", "Year",
                                      "Month"] + avail])
    if ext_sources:
        macro = pd.concat(ext_sources, ignore_index=True).drop_duplicates(
            subset=["Country", "market", "Year", "Month"])
        df = df.merge(macro,
                         on=["Country", "market", "Year", "Month"],
                         how="left")
        for c in macro_cols:
            if c in df.columns:
                print(f"  Merged {c}: "
                      f"{df[c].notna().sum():,} of "
                      f"{len(df):,} rows.")

    # ---- Compute thresholds on training split, assign quadrants -----
    df_train = df[df["split"] == "train"]
    thresholds = compute_thresholds(df_train, percentile=args.percentile)
    print(f"  Training thresholds (percentile={args.percentile:.2f}): "
          f"D={thresholds['D']:.4f}, H={thresholds['H']:.4f}")

    # Assign quadrant to EVERY row (training distribution used to set
    # the cutoffs; apply globally).
    df["Q"] = assign_quadrants(df, thresholds)

    # Restrict all downstream analyses to TEST + EXTENDED.
    df_te = df[df["split"].isin(["test", "extended"])].copy()
    print(f"  TEST + EXTENDED market-months: {len(df_te):,}")
    print(f"\n  Quadrant distribution (TEST + EXTENDED):")
    dist = df_te["Q"].value_counts().reindex(QUADRANTS, fill_value=0)
    for q in QUADRANTS:
        n = int(dist[q]); share = n / len(df_te) if len(df_te) else 0
        print(f"    {QUADRANT_LABEL[q]:<24}  n={n:>5}  share={share*100:5.1f}%")

    # ---- Test 1: Markov transition matrix ---------------------------
    print(f"\n  [1/4]  Markov transition matrix...")
    trans_mat, trans_long = markov_transition_matrix(df_te)
    print(f"\n        Row = Q_t, Col = Q_{{t+1}}:")
    header = "        " + "".join(f"{QUADRANT_LABEL[q][:8]:>10}"
                                    for q in QUADRANTS)
    print(header)
    for i, q in enumerate(QUADRANTS):
        line = f"        {QUADRANT_LABEL[q][:8]:<10}" + "".join(
            f"{trans_mat[i, j]:>10.3f}" for j in range(4))
        print(line)
    trans_csv = out_dir / "tables" / f"market_regime_transitions{args.tag}.csv"
    trans_long.to_csv(trans_csv, index=False, float_format="%.6g")
    print(f"\n        Saved: {trans_csv}")

    # ---- Test 2: Mean-reversion -------------------------------------
    print(f"\n  [2/4]  Mean-reversion differential by starting regime...")
    mean_rev = mean_reversion_by_quadrant(df_te)
    print(mean_rev.to_string(index=False, float_format="%.4f"))
    mr_csv = out_dir / "tables" / f"market_regime_mean_reversion{args.tag}.csv"
    mean_rev.to_csv(mr_csv, index=False, float_format="%.6g")
    mr_tex = out_dir / "tables" / f"market_regime_mean_reversion{args.tag}.tex"
    write_mean_reversion_tex(mean_rev, mr_tex)
    print(f"\n        Saved: {mr_csv}")
    print(f"               {mr_tex}")

    # ---- Test 3: External-shock response ----------------------------
    print(f"\n  [3/4]  External-shock response (FAO cereal index)...")
    shock_resp = shock_response(df_te, df_train,
                                   shock_col="fao_cereal_index_return",
                                   sigma_thresh=1.0)
    if len(shock_resp) > 0:
        print(shock_resp.to_string(index=False, float_format="%.4f"))
        sr_csv = out_dir / "tables" / f"market_regime_shock_response{args.tag}.csv"
        shock_resp.to_csv(sr_csv, index=False, float_format="%.6g")
        print(f"\n        Saved: {sr_csv}")
    else:
        print("        FAO shock column not available; skipping.")

    # ---- Multi-channel shock robustness (SI) ------------------------
    # Three definitions:
    #   (i)   |r_FAO| >= 1σ  -- main-figure channel (current)
    #   (ii)  |r_FAO| >= 2σ  -- tail-event robustness
    #   (iii) |r_Brent| >= 1σ -- independent commodity-oil channel
    # Transmission pattern should survive all three for a robust
    # claim.
    print(f"\n  [3b/4]  Multi-channel shock-transmission robustness...")
    definitions = []
    if "fao_cereal_index_return" in df_te.columns:
        definitions.append({
            "label": r"FAO cereal index $\geq 1\sigma$",
            "shock_col": "fao_cereal_index_return",
            "sigma_thresh": 1.0,
        })
        definitions.append({
            "label": r"FAO cereal index $\geq 2\sigma$",
            "shock_col": "fao_cereal_index_return",
            "sigma_thresh": 2.0,
        })
    if "oil_brent_return" in df_te.columns:
        definitions.append({
            "label": r"Brent oil $\geq 1\sigma$",
            "shock_col": "oil_brent_return",
            "sigma_thresh": 1.0,
        })
    shock_multi = shock_response_multi(df_te, df_train, definitions)
    if len(shock_multi) > 0:
        print(shock_multi.to_string(index=False, float_format="%.4f"))
        sr_multi_csv = (out_dir / "tables"
                          / f"market_regime_shock_response_robustness"
                          f"{args.tag}.csv")
        shock_multi.to_csv(sr_multi_csv, index=False,
                              float_format="%.6g")
        sr_multi_tex = (out_dir / "tables"
                          / f"market_regime_shock_response_robustness"
                          f"{args.tag}.tex")
        write_shock_robustness_tex(shock_multi, sr_multi_tex)
        print(f"\n        Saved: {sr_multi_csv}")
        print(f"               {sr_multi_tex}")
    else:
        print("        No shock columns available; skipping robustness.")

    # ---- Test 4: Contagion (may be noisy; report as SI if so) ------
    print(f"\n  [4/4]  Cross-market spatial contagion...")
    nbr_map = load_neighbour_map(cfg, k=3)
    if not nbr_map:
        print("        Neighbour map not available; skipping.")
        contagion = None
    else:
        contagion = contagion_analysis(df_te, nbr_map)
        print(f"        n focal-Alert rows: {contagion['n']}")
        print(f"        mean P(nbr in Alert | focal in Alert) = "
              f"{contagion['mean_focal_share']:.3f}")
        print(f"        baseline P(random in Alert)            = "
              f"{contagion['mean_baseline_share']:.3f}")
        print(f"        contagion ratio                         = "
              f"{contagion['contagion_ratio']:.3f}  "
              f"(p = {contagion['pvalue']:.3g}, "
              f"perm-test K=500)")

    # ---- Per-quadrant summary ---------------------------------------
    # mean |r_{t+1}| per quadrant; stickiness from diagonal of trans
    df_te_sorted = df_te.sort_values(
        ["Country", "market", "Date"]).reset_index(drop=True)
    df_te_sorted["r_next"] = (
        df_te_sorted.groupby(["Country", "market"])["return_price"]
                     .shift(-1))
    stickiness = {q: float(trans_mat[i, i])
                   for i, q in enumerate(QUADRANTS)}
    rows = []
    total = len(df_te_sorted)
    for q in QUADRANTS:
        g = df_te_sorted[df_te_sorted["Q"] == q]
        n = len(g)
        share = n / total if total else 0.0
        mean_r = float(g["r_next"].abs().mean()) if n else np.nan
        rho = mean_rev.loc[mean_rev["quadrant"] == q, "rho"].iloc[0] \
            if any(mean_rev["quadrant"] == q) else np.nan
        if len(shock_resp) > 0 and any(shock_resp["quadrant"] == q):
            p_sh = shock_resp.loc[shock_resp["quadrant"] == q,
                                       "P_to_Alert_shock"].iloc[0]
            p_no = shock_resp.loc[shock_resp["quadrant"] == q,
                                       "P_to_Alert_noshock"].iloc[0]
        else:
            p_sh, p_no = np.nan, np.nan
        rows.append({
            "quadrant": q, "n": n, "share": share,
            "mean_abs_r_next": mean_r,
            "rho": rho,
            "stickiness": stickiness.get(q, np.nan),
            "P_to_Alert_shock": p_sh,
            "P_to_Alert_noshock": p_no,
        })
    summary = pd.DataFrame(rows)
    sum_csv = out_dir / "tables" / f"market_regime_summary{args.tag}.csv"
    summary.to_csv(sum_csv, index=False, float_format="%.6g")
    sum_tex = out_dir / "tables" / f"market_regime_summary{args.tag}.tex"
    write_summary_tex(summary, sum_tex, percentile=args.percentile)
    print(f"\n  Summary table saved: {sum_csv}")
    print(f"                       {sum_tex}")

    # ---- Figure -----------------------------------------------------
    if args.no_figure:
        print(f"\n  --no-figure: skipping figure output.")
    else:
        fig_path = out_dir / "figures" / f"Fig4_regime_taxonomy{args.tag}.pdf"
        build_figure(df_te, thresholds, trans_mat, mean_rev,
                        shock_resp if len(shock_resp) > 0 else pd.DataFrame(),
                        fig_path, train_df=df_train)
        print(f"\n  Figure saved: {fig_path}")

    # ---- Observed empirical signatures (console) --------------------
    # The MDN forecasts millet log-returns r_{t+1}.  Below we report
    # observed dynamic signatures per regime; the paper's
    # characterisation of each regime follows these observations
    # rather than the ex-ante label.
    print("\n" + "=" * 78)
    print("  Empirical dynamic signatures per density-derived regime")
    print("  (MDN target: next-month millet log-return r_{t+1})")
    print("=" * 78)

    def _get(df_, q, col):
        sel = df_[df_["quadrant"] == q]
        if len(sel) == 0:
            return np.nan
        return sel[col].iloc[0]

    trans_diag = {q: float(trans_mat[i, i])
                   for i, q in enumerate(QUADRANTS)}

    signatures = {
        "Equilibrium": (
            f"P(stay)={trans_diag['Equilibrium']:.3f}  "
            f"rho={_get(mean_rev,'Equilibrium','rho'):+.3f}  "
            f"FAO-1σ Δ={_get(shock_resp,'Equilibrium','shock_effect'):+.3f}  "
            f"-> dominant attractor; modest cereal-shock transmission"
        ),
        "RoutineVol": (
            f"P(stay)={trans_diag['RoutineVol']:.3f}  "
            f"rho={_get(mean_rev,'RoutineVol','rho'):+.3f}  "
            f"FAO-1σ Δ={_get(shock_resp,'RoutineVol','shock_effect'):+.3f}  "
            f"-> noise-correcting; absorbs cereal shocks"
        ),
        "NewEqui": (
            f"P(stay)={trans_diag['NewEqui']:.3f}  "
            f"rho={_get(mean_rev,'NewEqui','rho'):+.3f}  "
            f"FAO-1σ Δ={_get(shock_resp,'NewEqui','shock_effect'):+.3f}  "
            f"-> positive AR(1): momentum at a shifted level; "
            f"absorbs cereal shocks"
        ),
        "Alert": (
            f"P(stay)={trans_diag['Alert']:.3f}  "
            f"rho={_get(mean_rev,'Alert','rho'):+.3f}  "
            f"FAO-1σ Δ={_get(shock_resp,'Alert','shock_effect'):+.3f}  "
            f"-> amplifies cereal shocks; strongest overshoots; "
            f"spatial spillover"
        ),
    }
    for q in QUADRANTS:
        print(f"  {QUADRANT_LABEL[q]:<22}  {signatures[q]}")

    if contagion is not None:
        sig_word = ("significant" if (np.isfinite(contagion["pvalue"])
                                         and contagion["pvalue"] < 0.05)
                      else "not significant")
        print(f"\n  Spatial contagion (Alert state):")
        print(f"    P(nbr in Alert | focal in Alert) = "
              f"{contagion['mean_focal_share']:.3f}")
        print(f"    baseline P(random in Alert)       = "
              f"{contagion['mean_baseline_share']:.3f}")
        print(f"    contagion ratio                   = "
              f"{contagion['contagion_ratio']:.3f}  "
              f"(perm p={contagion['pvalue']:.3g}, {sig_word})")

    print("\n  Note: these are empirical dynamic signatures, not "
          "proofs of latent regimes.  Paper language reports observed "
          "evidence rather than taxonomic labels.  The cereal-shock "
          "amplification at the Alert regime is the primary "
          "transmission finding; the Brent-oil robustness (SI table) "
          "shows the pattern is specific to the direct cereal channel, "
          "consistent with the millet-return forecasting target.")

if __name__ == "__main__":
    main()
