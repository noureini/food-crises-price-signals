"""
Analysis step 8 -- crisis-window distribution summaries

Return distributions during the five documented crises vs the non-crisis
baseline (input to step 9).

Inputs (read):
    data/processed/test.parquet
    data/processed/test_extended.parquet
    data/processed/train.parquet
    data/processed/validation.parquet

Outputs (written):
    outputs/figures/fig_2_crisis_heterogeneity.pdf
    outputs/figures/fig_2_crisis_heterogeneity.png
    outputs/tables/crisis_distributional_signatures.csv
    outputs/tables/crisis_optimal_thresholds.csv

Run:
    uv run python scripts/analysis/08_crisis_heterogeneity.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Crisis heterogeneity (statistics used by Figs. 1 and 3):
Documented Sahel food-price crises activate different distributional
channels -- there is no single threshold that is uniformly optimal.

This is the empirical expression of the paper's theoretical argument:
threshold alarms are DECISION RULES, not forecasting objects.  A
decision rule must be chosen ex ante (before the distributional form
of the next crisis is known), but the optimal cutoff depends on
which distributional channel -- location, dispersion, asymmetry,
tail mass -- a crisis activates.  Because documented crises
activate these channels differently, no fixed tau can be expected
to remain uniformly informative.  The conditional density is the
minimal forecasting object that remains agnostic to the decision
rule:  it encodes all channels simultaneously, and any alarm
definition can be derived from it post hoc.

Two-panel figure:

  Panel (a) -- distributional signature per crisis
    Rows: 5 documented crises
    Cols: five distributional channels
       standardised mean shift  (Delta mu / sigma_baseline)
       dispersion ratio         (sigma_crisis / sigma_baseline)
       right-tail mass excess   (P(r > mu+2sigma) in crisis - in baseline)
       skewness shift           (skew_crisis - skew_baseline)
       excess kurtosis shift    (kurt_crisis - kurt_baseline)
    Cells: raw magnitudes; colors standardised per column (z-score
    relative to cross-crisis std) for comparability.

  Panel (b) -- Youden-optimal threshold per crisis
    For each crisis, find tau* that maximises TPR(tau) - FPR(tau) on
    primary-affected markets, separating in-window from out-of-window
    returns (baseline = 2003-04 to 2017-01 training window).  Plot
    tau* per crisis with policy-convention reference lines overlaid.

    Shows: tau* varies across crises -- empirically demonstrating
    the forecasting impossibility built into threshold-based alarms.

Output
------
  outputs/figures/fig_2_crisis_heterogeneity.{pdf,png}
  outputs/tables/crisis_distributional_signatures.csv
  outputs/tables/crisis_optimal_thresholds.csv
"""

from __future__ import annotations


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

from scipy import stats

from sahel_signals.config import load_config, setup_logging

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
CRISES = [
    {"id": "2005_niger",    "name": "2005 Niger food crisis",
     "start": "2005-03", "end": "2005-11",  "primary": ["Niger"]},
    {"id": "2008_global",   "name": "2007-08 global food crisis",
     "start": "2007-06", "end": "2008-09",
     "primary": ["Burkina", "Mali", "Niger"]},
    {"id": "2012_sahel",    "name": "2010-12 Sahel drought",
     "start": "2011-06", "end": "2012-09",
     "primary": ["Burkina", "Mali", "Niger"]},
    {"id": "2018_regional", "name": "2017-18 regional insecurity",
     "start": "2017-03", "end": "2018-12",
     "primary": ["Burkina", "Mali"]},
    {"id": "2022_compound", "name": "2020-22 compound crisis",
     "start": "2020-06", "end": "2022-12",
     "primary": ["Burkina", "Mali", "Niger"]},
]

BASELINE_START = "2003-04"

BASELINE_END   = "2017-01"

CHANNEL_LABELS = [
    r"Mean shift  $\Delta\mu / \sigma_0$",
    r"Dispersion ratio  $\sigma / \sigma_0$",
    "Upper-tail mass excess\n(pp above baseline)",
    r"Skewness shift  $\Delta\gamma$",
    r"Excess-kurtosis shift  $\Delta\kappa$",
]

CHANNEL_KEYS = ["d_mu_std", "sigma_ratio", "tail_excess",
                "d_skew", "d_kurt"]

def load_full_panel(cfg) -> pd.DataFrame:
    """Concatenate train + val + test + test_extended."""
    root = Path(cfg.root)
    paths = [
        cfg.paths.processed.train,
        cfg.paths.processed.validation,
        cfg.paths.processed.test,
        root / "data/processed/test_extended.parquet",
    ]
    needed = ["Country", "market", "Year", "Month", "return_price"]
    frames = []
    for p in paths:
        if not Path(p).exists():
            continue
        df = pd.read_parquet(p)
        if not all(c in df.columns for c in needed):
            continue
        frames.append(df[needed])
    panel = pd.concat(frames, ignore_index=True)
    panel["Date"] = pd.to_datetime(
        dict(year=panel["Year"], month=panel["Month"], day=1)
    )
    return (panel.sort_values(["Country", "market", "Date"])
                 .reset_index(drop=True))

def compute_crisis_signature(panel: pd.DataFrame, crisis: dict) -> dict:
    """Return five distributional-channel shifts of crisis returns
    relative to the training-window baseline on the same primary-
    affected countries.
    """
    start = pd.to_datetime(crisis["start"])
    end = pd.to_datetime(crisis["end"])
    base_start = pd.to_datetime(BASELINE_START)
    base_end = pd.to_datetime(BASELINE_END)

    in_primary = panel["Country"].isin(crisis["primary"])

    mask_crisis = (panel["Date"] >= start) & (panel["Date"] <= end) & in_primary
    mask_baseline = (panel["Date"] >= base_start) \
                    & (panel["Date"] <= base_end) \
                    & in_primary

    r_c = panel.loc[mask_crisis, "return_price"].dropna().to_numpy()
    r_b = panel.loc[mask_baseline, "return_price"].dropna().to_numpy()

    if len(r_c) == 0 or len(r_b) < 30:
        return {k: np.nan for k in CHANNEL_KEYS} | {"n_crisis": 0,
                                                     "n_baseline": 0}

    mu_b = float(np.mean(r_b))
    sd_b = float(np.std(r_b, ddof=1))
    mu_c = float(np.mean(r_c))
    sd_c = float(np.std(r_c, ddof=1))

    # Upper-tail mass = fraction above mu_baseline + 2 sigma_baseline
    upper_edge = mu_b + 2.0 * sd_b
    tail_c = float(np.mean(r_c > upper_edge))
    tail_b = float(np.mean(r_b > upper_edge))

    return {
        "n_crisis": int(len(r_c)),
        "n_baseline": int(len(r_b)),
        "d_mu_std":    (mu_c - mu_b) / sd_b,
        "sigma_ratio": sd_c / sd_b,
        "tail_excess": tail_c - tail_b,
        "d_skew": float(stats.skew(r_c, bias=False)
                          - stats.skew(r_b, bias=False)),
        "d_kurt": float(stats.kurtosis(r_c, bias=False)
                          - stats.kurtosis(r_b, bias=False)),
    }

def compute_optimal_tau(panel: pd.DataFrame, crisis: dict,
                         tau_grid: np.ndarray | None = None
                         ) -> dict:
    """Youden-J-optimal cutoff tau* separating in-window vs out-of-
    window returns (on primary-affected countries) for this crisis.

    Out-of-window baseline: training window (2003-04 to 2017-01) on
    the same primary countries, EXCLUDING any overlap with the crisis
    window itself.
    """
    start = pd.to_datetime(crisis["start"])
    end = pd.to_datetime(crisis["end"])
    base_start = pd.to_datetime(BASELINE_START)
    base_end = pd.to_datetime(BASELINE_END)

    in_primary = panel["Country"].isin(crisis["primary"])

    mask_in = (panel["Date"] >= start) & (panel["Date"] <= end) & in_primary
    mask_out = (panel["Date"] >= base_start) \
               & (panel["Date"] <= base_end) \
               & in_primary \
               & ~((panel["Date"] >= start) & (panel["Date"] <= end))

    r_in = panel.loc[mask_in, "return_price"].dropna().to_numpy()
    r_out = panel.loc[mask_out, "return_price"].dropna().to_numpy()

    if len(r_in) < 30 or len(r_out) < 30:
        return {"tau_star": np.nan, "youden_j": np.nan,
                "tpr_star": np.nan, "fpr_star": np.nan,
                "auc": np.nan, "n_in": len(r_in), "n_out": len(r_out)}

    if tau_grid is None:
        tau_grid = np.linspace(-0.10, 0.30, 801)

    best_tau = np.nan
    best_j = -np.inf
    best_tpr = np.nan
    best_fpr = np.nan
    for tau in tau_grid:
        tpr = float(np.mean(r_in > tau))
        fpr = float(np.mean(r_out > tau))
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_tau = float(tau)
            best_tpr = tpr
            best_fpr = fpr

    from sklearn.metrics import roc_auc_score
    y = np.concatenate([np.ones(len(r_in)), np.zeros(len(r_out))])
    rs = np.concatenate([r_in, r_out])
    try:
        auc = float(roc_auc_score(y, rs))
    except ValueError:
        auc = np.nan

    return {
        "tau_star": best_tau, "youden_j": best_j,
        "tpr_star": best_tpr, "fpr_star": best_fpr,
        "auc": auc,
        "n_in": int(len(r_in)), "n_out": int(len(r_out)),
    }

def build_figure(sigs: pd.DataFrame, taus: pd.DataFrame,
                 out_path: Path) -> None:
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["font.family"] = "DejaVu Sans"
    if _HAS_SEABORN:
        sns.set_theme(context="paper", style="ticks", font_scale=1.05)

    fig = plt.figure(figsize=(13.8, 5.4), constrained_layout=False)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0],
                           left=0.065, right=0.98, top=0.83, bottom=0.20,
                           wspace=0.30)
    ax_heat = fig.add_subplot(gs[0, 0])
    ax_tau = fig.add_subplot(gs[0, 1])

    # --- Panel (a) -- distributional-channel heatmap ------------------
    crisis_order = [c["name"] for c in CRISES]
    M = sigs.set_index("crisis_name").reindex(crisis_order)[CHANNEL_KEYS]

    # Standardise each column by cross-crisis std so colors are
    # comparable across channels (raw magnitudes stay in the cell text)
    Mstd = M.copy().astype(float)
    for col in CHANNEL_KEYS:
        s = Mstd[col].std()
        Mstd[col] = Mstd[col] / s if s > 0 else 0.0

    # Annotated matrix: cell text = raw magnitude with sensible units
    def _fmt_cell(col_key: str, v: float) -> str:
        if np.isnan(v):
            return ""
        if col_key == "tail_excess":
            return f"{v*100:+.1f}pp"
        return f"{v:+.2f}"

    annot = np.array([[_fmt_cell(col, M.values[i, j])
                        for j, col in enumerate(CHANNEL_KEYS)]
                       for i in range(M.shape[0])])

    if _HAS_SEABORN:
        sns.heatmap(
            Mstd.values,
            ax=ax_heat,
            cmap="RdBu_r", vmin=-2.5, vmax=2.5, center=0.0,
            annot=annot, fmt="",
            linewidths=0.6, linecolor="white",
            cbar_kws={"label": "channel z-score  (vs cross-crisis std)",
                       "shrink": 0.80, "pad": 0.02},
            annot_kws={"fontsize": 10, "fontweight": "semibold"},
        )
        ax_heat.set_xticks(np.arange(len(CHANNEL_LABELS)) + 0.5)
        ax_heat.set_xticklabels(CHANNEL_LABELS, rotation=20, ha="right",
                                  fontsize=9.5)
        ax_heat.set_yticks(np.arange(len(crisis_order)) + 0.5)
        ax_heat.set_yticklabels(crisis_order, rotation=0, fontsize=9.5)
    else:
        im = ax_heat.imshow(Mstd.values, cmap="RdBu_r",
                             vmin=-2.5, vmax=2.5, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax_heat.text(j, i, annot[i, j], ha="center", va="center",
                             fontsize=10, fontweight="semibold",
                             color="white" if abs(Mstd.values[i, j]) > 1.7
                                           else "black")
        ax_heat.set_xticks(range(len(CHANNEL_LABELS)))
        ax_heat.set_xticklabels(CHANNEL_LABELS, rotation=20, ha="right",
                                  fontsize=9.5)
        ax_heat.set_yticks(range(len(crisis_order)))
        ax_heat.set_yticklabels(crisis_order, rotation=0, fontsize=9.5)
        cbar = plt.colorbar(im, ax=ax_heat, shrink=0.80, pad=0.02)
        cbar.set_label("channel z-score  (vs cross-crisis std)",
                        fontsize=9)
    ax_heat.set_title(r"(a)  Channel z-lift by crisis",
                         fontsize=11, loc="left")

    # --- Panel (b) -- Youden-optimal threshold per crisis -------------
    taus = taus.copy()
    taus["crisis_name"] = pd.Categorical(taus["crisis_name"],
                                           categories=crisis_order,
                                           ordered=True)
    taus = taus.sort_values("crisis_name").reset_index(drop=True)

    # Convert tau* from log-return space to % price change
    tau_vals = taus["tau_star"].to_numpy(dtype=float)
    delta_pct = (np.exp(tau_vals) - 1) * 100

    # Colored horizontal bars
    if _HAS_SEABORN:
        palette = sns.color_palette("viridis", n_colors=len(taus))
    else:
        palette = plt.cm.viridis(np.linspace(0.15, 0.85, len(taus)))
    y_positions = np.arange(len(taus))[::-1]  # top crisis first

    for yi, (tp, c) in enumerate(zip(delta_pct, palette)):
        ax_tau.barh(y_positions[yi], tp, height=0.62,
                    color=c, alpha=0.9,
                    edgecolor="white", linewidth=0.8)

    # Annotate each bar with delta% and AUC
    for yi, (t, tp, auc) in enumerate(zip(
        tau_vals, delta_pct, taus["auc"].to_numpy()
    )):
        x_text = tp + 0.3
        ax_tau.text(x_text, y_positions[yi],
                    f"  {tp:+4.1f}%   (AUC = {auc:.2f})",
                    va="center", ha="left", fontsize=9.5, color="#222222")

    # Policy-convention reference lines (citations in caption)
    for delta, lbl, col in [(0.10, r"$\delta=10\%$", "#8B0000"),
                              (0.20, r"$\delta=20\%$", "#8B3A2F"),
                              (0.30, r"$\delta=30\%$", "#505050")]:
        ax_tau.axvline(delta * 100, color=col, lw=1.0, alpha=0.7,
                        ls="--", label=lbl)

    ax_tau.set_yticks(y_positions)
    ax_tau.set_yticklabels(taus["crisis_name"].tolist(), fontsize=9.5)
    ax_tau.set_xlabel(r"Youden-optimal $\tau^{\star}$  "
                       r"(% monthly price change)")
    ax_tau.set_xlim(
        min(delta_pct.min(), -1.0) - 3,
        max(delta_pct.max(), 30) + 16,
    )
    ax_tau.axvline(0.0, color="#888888", lw=0.6, alpha=0.4)
    ax_tau.grid(alpha=0.22, axis="x")
    ax_tau.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax_tau.set_title(r"(b)  Youden-optimal $\tau^\star$ per crisis",
                        fontsize=11, loc="left")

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

    print("=" * 78)
    print("  Crisis heterogeneity across distributional channels")
    print("=" * 78)

    panel = load_full_panel(cfg)
    print(f"  Panel: {len(panel):,} market-months "
          f"({panel['Country'].nunique()} countries, "
          f"{panel['market'].nunique()} markets, "
          f"{panel['Date'].min():%Y-%m} to {panel['Date'].max():%Y-%m})")

    # --- Distributional signatures -----------------------------------
    sig_rows = []
    for c in CRISES:
        sig = compute_crisis_signature(panel, c)
        sig["crisis_id"] = c["id"]
        sig["crisis_name"] = c["name"]
        sig_rows.append(sig)
    sigs = pd.DataFrame(sig_rows)

    print("\n  Distributional signature per crisis:")
    print(f"    {'Crisis':<32} {'d_mu/sd':>8} {'sd_ratio':>9} "
          f"{'tail_pp':>9} {'d_skew':>8} {'d_kurt':>8}")
    print("    " + "-" * 76)
    for _, r in sigs.iterrows():
        print(f"    {r['crisis_name']:<32} "
              f"{r['d_mu_std']:>+7.2f} "
              f"{r['sigma_ratio']:>+7.2f} "
              f"{r['tail_excess']*100:>+8.1f}% "
              f"{r['d_skew']:>+7.2f} "
              f"{r['d_kurt']:>+7.2f}")

    # --- Youden-optimal thresholds ------------------------------------
    tau_rows = []
    for c in CRISES:
        t = compute_optimal_tau(panel, c)
        t["crisis_id"] = c["id"]
        t["crisis_name"] = c["name"]
        tau_rows.append(t)
    taus = pd.DataFrame(tau_rows)

    print("\n  Youden-optimal threshold per crisis:")
    print(f"    {'Crisis':<32} {'tau*':>8} "
          f"{'delta*':>8} {'J*':>6} {'TPR*':>6} "
          f"{'FPR*':>6} {'AUC':>6}")
    print("    " + "-" * 72)
    for _, r in taus.iterrows():
        tau = r["tau_star"]
        delta_pct = (np.exp(tau) - 1) * 100 if not np.isnan(tau) else np.nan
        print(f"    {r['crisis_name']:<32} "
              f"{tau:>+8.4f} {delta_pct:>+7.1f}% "
              f"{r['youden_j']:>6.3f} {r['tpr_star']:>6.3f} "
              f"{r['fpr_star']:>6.3f} {r['auc']:>6.3f}")

    # --- Save tables + figure ----------------------------------------
    tab_sig = out_dir / "tables" / "crisis_distributional_signatures.csv"
    tab_tau = out_dir / "tables" / "crisis_optimal_thresholds.csv"
    sigs.to_csv(tab_sig, index=False, float_format="%.6g")
    taus.to_csv(tab_tau, index=False, float_format="%.6g")

    fig_path = out_dir / "figures" / "fig_2_crisis_heterogeneity.pdf"
    build_figure(sigs, taus, fig_path)

    print("\n" + "=" * 78)
    print(f"Saved figure:  {fig_path}")
    print(f"Saved tables:  {tab_sig}")
    print(f"               {tab_tau}")
    print()
    # Paper-ready summary
    tau_values = (np.exp(taus["tau_star"]) - 1) * 100
    print("  Paper-ready takeaway:")
    print(f"    * Across five documented Sahel crises, the Youden-optimal")
    print(f"      threshold spans {tau_values.min():+.1f}% to "
          f"{tau_values.max():+.1f}% "
          f"(a range of {tau_values.max() - tau_values.min():.1f} "
          f"percentage points).")
    print(f"      No single fixed tau is optimal across all five.")
    print(f"    * Distributional channels activated differ across crises:")
    for _, r in sigs.iterrows():
        drivers = []
        if abs(r["d_mu_std"]) > 0.5:
            drivers.append(f"mean ({r['d_mu_std']:+.2f})")
        if r["sigma_ratio"] > 1.25 or r["sigma_ratio"] < 0.80:
            drivers.append(f"variance ({r['sigma_ratio']:.2f}x)")
        if abs(r["tail_excess"]) > 0.02:
            drivers.append(f"tail ({r['tail_excess']*100:+.1f}pp)")
        if abs(r["d_skew"]) > 0.3:
            drivers.append(f"skew ({r['d_skew']:+.2f})")
        if abs(r["d_kurt"]) > 1.0:
            drivers.append(f"kurt ({r['d_kurt']:+.2f})")
        print(f"      - {r['crisis_name']}: "
              + (", ".join(drivers) if drivers
                 else "no dominant channel -- broad, modest shift"))
    print(f"    * Threshold alarms are decision rules:  they pre-commit to")
    print(f"      a cutoff before knowing which distributional channel the")
    print(f"      next crisis will activate.  The conditional density is")
    print(f"      the minimal forecasting object that remains agnostic to")
    print(f"      the decision rule -- any alarm definition can be derived")
    print(f"      from f(r|x) post hoc without re-training.")

if __name__ == "__main__":
    main()
