"""
Analysis step 12 -- SI Fig. S8

Market-by-month heatmap of regime classifications, 2020-2025.

Inputs (read):
    outputs/tables/food_price_signals_market_by_row.csv

Outputs (written):
    outputs/figures/FigS8_regime_heatmap.pdf
    outputs/figures/FigS8_regime_heatmap.png
    outputs/figures/fig_regime_taxonomy_timeseries.pdf
    outputs/figures/fig_regime_taxonomy_timeseries.png
    outputs/tables/regime_taxonomy_market_panel.csv

Run:
    uv run python scripts/analysis/12_fig_s8_regime_heatmap.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Path B regime-taxonomy visualisations: operational maps of the
density-derived signal space.

For policymakers / operators: the continuous (D, H) coordinates
extracted from the MDN density (Path B) are
discretised at within-country training-period medians into four
substantively-distinct regime quadrants -- the same partition
that produces the regime taxonomy in Fig. 4 with its non-mechanical
dynamic validation.  The discretisation is a *communication device*,
not the analysis: continuous (U, H, D, kappa) drive the regression
results in Tables 1-3.

Two figures, in the familiar "Warning Level by
Market" and "Proportion of Markets by Warning Level" formats but
using the four operationally-named regimes:

    Equilibrium       low D, low H   -- stable, monitor only
    Routine volatility low D, high H -- wide but familiar
    New equilibrium   high D, low H  -- adapted to shifted level
                                          (chronic crisis state -- the
                                          policy-relevant addition over
                                          a 3-level warning system)
    Alert             high D, high H -- unfamiliar AND uncertain

Outputs
-------
    outputs/figures/FigS8_regime_heatmap.{pdf,png}
    outputs/figures/fig_regime_taxonomy_timeseries.{pdf,png}
    outputs/tables/regime_taxonomy_market_panel.csv
"""

from __future__ import annotations


from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib as mpl

import matplotlib.pyplot as plt

import matplotlib.patches as mpatches

from matplotlib.colors import ListedColormap, BoundaryNorm

from sahel_signals.config import load_config

REGIME_ORDER = ["Equilibrium", "Routine volatility",
                "New equilibrium", "Alert"]

REGIME_COLORS = {
    "Equilibrium":        "#7FBF7F",   # calm green
    "Routine volatility": "#F6C85F",   # warning yellow
    "New equilibrium":    "#5A8FB6",   # blue (chronic-shift -- the new state)
    "Alert":              "#C44E3F",   # alarm red
}

REGIME_INT = {r: i for i, r in enumerate(REGIME_ORDER)}

# Test+extended window for the visualisation (the paper's
# operational evaluation horizon).
WINDOW_START = pd.Timestamp("2020-01-01")

WINDOW_END   = pd.Timestamp("2025-06-30")

COUNTRY_ORDER = ["Burkina", "Mali", "Niger"]

def classify_quadrants(panel: pd.DataFrame) -> pd.DataFrame:
    """Add D_high, H_high, regime columns to a market-month panel.

    Medians are computed on TRAINING+VALIDATION rows only, per country
    -- consistent with the market-regime taxonomy of Fig. 4."""
    train = panel[panel["split"].isin(["train", "validation"])]
    medians = (train.dropna(subset=["D", "H"])
                       .groupby("Country")[["D", "H"]]
                       .median()
                       .rename(columns={"D": "D_med", "H": "H_med"})
                       .reset_index())
    out = panel.merge(medians, on="Country", how="left").copy()
    out["D_high"] = (out["D"] >= out["D_med"]).astype(int)
    out["H_high"] = (out["H"] >= out["H_med"]).astype(int)

    def _name(row):
        if pd.isna(row["D"]) or pd.isna(row["H"]):
            return np.nan
        if row["D_high"] == 0 and row["H_high"] == 0:
            return "Equilibrium"
        if row["D_high"] == 0 and row["H_high"] == 1:
            return "Routine volatility"
        if row["D_high"] == 1 and row["H_high"] == 0:
            return "New equilibrium"
        return "Alert"

    out["regime"] = out.apply(_name, axis=1)
    out["regime_int"] = out["regime"].map(REGIME_INT)
    return out

def build_heatmap_figure(panel: pd.DataFrame, out_path: Path) -> None:
    """3 panels stacked vertically (one per country); each is a
    market-by-month heatmap of regime."""
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["font.family"] = "DejaVu Sans"

    sub = panel[(panel["Date"] >= WINDOW_START)
                  & (panel["Date"] <= WINDOW_END)].copy()
    sub = sub.dropna(subset=["regime_int"])

    # Per-country panel sizes: market count varies (BFA 13, MLI 19, NER 25)
    market_counts = {c: sub[sub["Country"] == c]["market"].nunique()
                       for c in COUNTRY_ORDER}
    total_markets = sum(market_counts.values())

    fig = plt.figure(figsize=(12.5, 11.6), constrained_layout=False)
    # Reserve top 8% for the suptitle (above) + legend (below the
    # title); panels start at y=0.92 to give the legend + per-panel
    # country title comfortable vertical space.
    gs = fig.add_gridspec(
        len(COUNTRY_ORDER), 1,
        height_ratios=[market_counts[c] for c in COUNTRY_ORDER],
        left=0.135, right=0.93, top=0.905, bottom=0.06,
        hspace=0.42,
    )

    cmap = ListedColormap([REGIME_COLORS[r] for r in REGIME_ORDER])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm = BoundaryNorm(bounds, cmap.N)

    for i, country in enumerate(COUNTRY_ORDER):
        ax = fig.add_subplot(gs[i, 0])
        c_data = sub[sub["Country"] == country].copy()
        if c_data.empty:
            continue
        # Pivot: markets x months
        c_data["ym"] = c_data["Date"].dt.to_period("M").astype(str)
        pivot = (c_data.pivot_table(
                       index="market", columns="ym",
                       values="regime_int", aggfunc="first")
                      .sort_index())
        ax.imshow(pivot.values, aspect="auto", cmap=cmap, norm=norm,
                     interpolation="nearest")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=7.5)
        # X-ticks: every 6 months
        n_cols = len(pivot.columns)
        tick_step = max(1, n_cols // 12)
        ax.set_xticks(range(0, n_cols, tick_step))
        ax.set_xticklabels([pivot.columns[k] for k in range(0, n_cols, tick_step)],
                              rotation=45, fontsize=7.5, ha="right")
        ax.set_title(f"{country}", fontsize=12.0, loc="left", pad=10,
                       fontweight="bold")
        ax.tick_params(axis="x", which="both", length=2)
        ax.tick_params(axis="y", which="both", length=2)
        if i == len(COUNTRY_ORDER) - 1:
            ax.set_xlabel("Month", fontsize=10.0)
        ax.set_ylabel("Market", fontsize=9.5)

    # Suptitle at the very top; legend on a clearly separated row
    # just below the suptitle.  Panels start at top=0.905 so neither
    # element overlaps the first panel's country-title.
    fig.suptitle(
        "Regime taxonomy by market and month  "
        "(post-shift MDN density, TEST + EXTENDED window)",
        fontsize=13.0, y=0.985, x=0.5,
    )
    handles = [mpatches.Patch(color=REGIME_COLORS[r], label=r)
                 for r in REGIME_ORDER]
    fig.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, 0.945),
                  ncol=4, frameon=False, fontsize=10.6,
                  handletextpad=0.5, columnspacing=2.4)

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

def build_timeseries_figure(panel: pd.DataFrame, out_path: Path) -> None:
    """3 panels stacked vertically (one per country); each is a
    stacked-area showing the proportion of markets in each regime
    each month."""
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["font.family"] = "DejaVu Sans"

    sub = panel[(panel["Date"] >= WINDOW_START)
                  & (panel["Date"] <= WINDOW_END)].copy()
    sub = sub.dropna(subset=["regime"])

    fig, axes = plt.subplots(len(COUNTRY_ORDER), 1,
                                 figsize=(12.5, 8.6), sharex=True)
    # Top 11% reserved: suptitle ~ 0.985, legend ~ 0.94, panels
    # start at 0.90 so neither overlaps the first country header.
    fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.075,
                          hspace=0.32)

    for i, country in enumerate(COUNTRY_ORDER):
        ax = axes[i]
        c_data = sub[sub["Country"] == country].copy()
        # Build (Date x regime) proportion table
        c_data["ym"] = c_data["Date"].dt.to_period("M").dt.to_timestamp()
        prop = (c_data.groupby(["ym", "regime"]).size()
                       .unstack(fill_value=0))
        # Reindex to ensure all 4 regimes present, in order
        for r in REGIME_ORDER:
            if r not in prop.columns:
                prop[r] = 0
        prop = prop[REGIME_ORDER]
        # Convert to fractions
        prop_frac = prop.div(prop.sum(axis=1), axis=0)
        # Stacked area
        ax.stackplot(
            prop_frac.index, prop_frac.values.T,
            labels=REGIME_ORDER,
            colors=[REGIME_COLORS[r] for r in REGIME_ORDER],
            alpha=0.92, edgecolor="white", linewidth=0.4,
        )
        ax.set_xlim(prop_frac.index.min(), prop_frac.index.max())
        ax.set_ylim(0, 1)
        ax.set_ylabel("Proportion of markets", fontsize=9.6)
        ax.grid(alpha=0.18, linestyle=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(country, fontsize=11.6, loc="left",
                       fontweight="bold", pad=4)

    axes[-1].set_xlabel("Month", fontsize=10.6)
    # Suptitle at top; legend on a clearly separated row below.
    fig.suptitle(
        "Proportion of markets in each regime, by country and month  "
        "(TEST + EXTENDED window)",
        fontsize=13.0, y=0.985, x=0.5,
    )
    handles = [mpatches.Patch(color=REGIME_COLORS[r], label=r)
                 for r in REGIME_ORDER]
    fig.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, 0.945),
                  ncol=4, frameon=False, fontsize=10.6,
                  handletextpad=0.5, columnspacing=2.4)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

def main() -> int:
    cfg = load_config()
    root = Path(cfg.root)
    out_fig = root / "outputs/figures"
    out_tab = root / "outputs/tables"
    out_fig.mkdir(parents=True, exist_ok=True)
    out_tab.mkdir(parents=True, exist_ok=True)

    csv_in = root / "outputs/tables/food_price_signals_market_by_row.csv"
    if not csv_in.exists():
        raise SystemExit(f"Missing {csv_in}; run "
                            f"scripts/analysis/07_density_signals.py first.")

    print("=" * 78)
    print("  Regime-taxonomy visualisations (Path B operational presentation)")
    print("=" * 78)

    df = pd.read_csv(csv_in, parse_dates=["Date"])
    df = df.sort_values(["Country", "market", "Date"]).reset_index(drop=True)
    print(f"  Loaded {len(df):,} market-month rows")

    out = classify_quadrants(df)
    test_ext = out[(out["Date"] >= WINDOW_START)
                       & (out["Date"] <= WINDOW_END)
                       & (out["regime"].notna())]
    print(f"\n  Within-country medians (training+validation):")
    medians = (out[out["split"].isin(["train", "validation"])]
                  .dropna(subset=["D", "H"])
                  .groupby("Country")[["D", "H"]]
                  .median())
    print(medians.to_string())
    print(f"\n  Quadrant counts on TEST + EXTENDED:")
    print(test_ext["regime"].value_counts().reindex(REGIME_ORDER)
              .to_string())

    out.to_csv(out_tab / "regime_taxonomy_market_panel.csv",
                  index=False, float_format="%.6g")
    print(f"\n  Wrote market-month classifications: "
            f"{out_tab / 'regime_taxonomy_market_panel.csv'}")

    fig1 = out_fig / "FigS8_regime_heatmap.pdf"
    build_heatmap_figure(out, fig1)
    print(f"  Wrote heatmap: {fig1}")

    fig2 = out_fig / "fig_regime_taxonomy_timeseries.pdf"
    build_timeseries_figure(out, fig2)
    print(f"  Wrote stacked-area: {fig2}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
