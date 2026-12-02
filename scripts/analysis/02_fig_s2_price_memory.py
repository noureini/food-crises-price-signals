"""
Analysis step 2 -- SI Fig. S2 (price memory)

Per-market ACF and PACF of monthly log-returns, aggregated by country.

Inputs (read):
    data/processed/train.parquet
    data/processed/validation.parquet

Outputs (written):
    outputs/figures/FigS2_price_memory.pdf
    outputs/figures/FigS2_price_memory.png
    outputs/tables/price_memory_acf_pacf.csv

Run:
    uv run python scripts/analysis/02_fig_s2_price_memory.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Memory (autocorrelation) of millet log-return series, per market.

Computes the sample ACF and PACF of return_price for each of the 57
markets (on the train+val pool, 2003-04 to 2019-12), then aggregates
by country as median ± interquartile band across markets.

Two-panel figure
----------------
Left  : Autocorrelation function (ACF) — total memory including any
        indirect (transitive) effects through intermediate lags.
Right : Partial autocorrelation function (PACF) — direct memory at
        each lag after controlling for shorter lags.  A PACF that
        dies off after lag p suggests an AR(p) structure; an ACF that
        decays geometrically with a significant lag-12 spike suggests
        annual seasonality layered on top of short AR dynamics.

White-noise critical bands ±1.96/√T are overlaid.  If |ACF(k)| sits
inside the band, the market's return is indistinguishable from white
noise at that lag.

Outputs
-------
    outputs/figures/FigS2_price_memory.png  (+ pdf)
    outputs/tables/price_memory_acf_pacf.csv
"""

from __future__ import annotations


from pathlib import Path

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

from statsmodels.tsa.stattools import acf, pacf

from sahel_signals.config import load_config, setup_logging

from sahel_signals.visualization.style import set_pnas_style

COUNTRY_COLOR = {
    "Burkina": "#1f77b4",
    "Mali":    "#d62728",
    "Niger":   "#2ca02c",
}

MAX_LAG = 18

def _series_acf_pacf(y: np.ndarray, max_lag: int):
    """Return (acf_values, pacf_values), both length (max_lag + 1)."""
    y = y[np.isfinite(y)]
    if len(y) < max_lag + 4:
        return np.full(max_lag + 1, np.nan), np.full(max_lag + 1, np.nan)
    try:
        a = acf(y, nlags=max_lag, fft=True)
    except Exception:
        a = np.full(max_lag + 1, np.nan)
    try:
        p = pacf(y, nlags=max_lag, method="ywmle")
    except Exception:
        p = np.full(max_lag + 1, np.nan)
    return a, p

def _compute_table(df: pd.DataFrame, max_lag: int) -> pd.DataFrame:
    """Per-market ACF and PACF table."""
    # Sort so the series is strictly chronological per market
    df = df.sort_values(["Country", "market", "Year", "Month"])
    rows = []
    for (country, market), grp in df.groupby(["Country", "market"]):
        y = grp["return_price"].to_numpy(dtype=np.float64)
        a, p = _series_acf_pacf(y, max_lag)
        for k in range(max_lag + 1):
            rows.append({
                "Country": country,
                "market": market,
                "lag": k,
                "acf": float(a[k]),
                "pacf": float(p[k]),
                "n_obs": int(np.isfinite(y).sum()),
            })
    return pd.DataFrame(rows)

def _plot_panel(ax, tbl: pd.DataFrame, stat_col: str, title: str,
                max_lag: int, n_median: float):
    """Median + IQR across markets per country, plus individual market
    thin lines behind the medians."""
    lags = np.arange(1, max_lag + 1)  # drop lag 0 (always 1)

    # Per-country aggregates
    for country, color in COUNTRY_COLOR.items():
        sub = tbl[(tbl["Country"] == country) & (tbl["lag"] > 0)]
        # Thin line per market
        for mkt, g in sub.groupby("market"):
            g = g.sort_values("lag")
            ax.plot(g["lag"], g[stat_col],
                    color=color, linewidth=0.3, alpha=0.2, zorder=1)
        # Median + IQR band
        agg = (sub.groupby("lag")[stat_col]
                  .agg(median="median",
                       q25=lambda s: s.quantile(0.25),
                       q75=lambda s: s.quantile(0.75))
                  .reindex(lags))
        ax.fill_between(lags, agg["q25"], agg["q75"],
                        color=color, alpha=0.18, zorder=2,
                        label=f"{country} IQR")
        ax.plot(lags, agg["median"],
                color=color, linewidth=1.8, zorder=3,
                label=f"{country} median")

    # White-noise 95% band: ±1.96 / sqrt(T_median) as reference
    crit = 1.96 / np.sqrt(n_median)
    ax.axhspan(-crit, crit, color="#cccccc", alpha=0.3, zorder=0,
               label=f"95% white-noise band (T={int(n_median)})")
    ax.axhline(0, color="#666666", linewidth=0.6, linestyle="--",
               zorder=0)

    ax.set_xlim(0.5, max_lag + 0.5)
    ax.set_xticks(list(range(1, max_lag + 1, 2)))
    ax.set_xlabel("Lag (months)")
    ax.set_ylabel(stat_col.upper())
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.25)

def main():
    setup_logging()
    cfg = load_config()
    root = Path(cfg.root)

    # Use the train+val pool so the autocorrelations reflect the
    # "learnable" memory structure, unaffected by the regime shift.
    train = pd.read_parquet(cfg.paths.processed.train)
    valid = pd.read_parquet(cfg.paths.processed.validation)
    df = pd.concat([train, valid], ignore_index=True)
    df = df.dropna(subset=["return_price"]).copy()
    print(f"Computing ACF/PACF for {df['market'].nunique()} markets, "
          f"{len(df):,} observations total.")

    tbl = _compute_table(df, MAX_LAG)
    n_median = float(tbl.loc[tbl["lag"] == 1, "n_obs"].median())

    set_pnas_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)

    _plot_panel(axes[0], tbl, "acf",
                "(a) Autocorrelation  ρ(y_t, y_{t−k})",
                MAX_LAG, n_median)
    _plot_panel(axes[1], tbl, "pacf",
                "(b) Partial autocorrelation  (direct effect only)",
                MAX_LAG, n_median)

    # Single figure-level legend
    handles, labels = axes[0].get_legend_handles_labels()
    # De-duplicate while preserving order
    seen = set()
    keep = [(h, l) for h, l in zip(handles, labels)
             if not (l in seen or seen.add(l))]
    fig.legend([h for h, _ in keep], [l for _, l in keep],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02),
               frameon=False, fontsize=8)

    fig.suptitle("Memory structure of millet log-returns — "
                  "per-market ACF / PACF, aggregated by country",
                  fontsize=11, fontweight="bold", y=1.00)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.16, top=0.90)

    out_dir = root / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        fig.savefig(out_dir / f"FigS2_price_memory.{fmt}",
                    dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {out_dir / 'FigS2_price_memory.png'}")

    # Save raw table for the SI data supplement
    out_csv = root / "outputs" / "tables" / "price_memory_acf_pacf.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tbl.to_csv(out_csv, index=False, float_format="%.5f")
    print(f"Table saved:  {out_csv}")

    # ----- Summary stats for the paper -----
    print("\n" + "=" * 72)
    print("Key memory statistics (per-country median across markets)")
    print("=" * 72)
    for lag in (1, 2, 3, 6, 12):
        print(f"\nLag {lag}:")
        for country in ["Burkina", "Mali", "Niger"]:
            sub = tbl[(tbl["Country"] == country) & (tbl["lag"] == lag)]
            if len(sub) > 0:
                print(f"  {country:<8}  "
                      f"ACF median = {sub['acf'].median():+.3f}  "
                      f"(IQR {sub['acf'].quantile(0.25):+.3f} .. "
                      f"{sub['acf'].quantile(0.75):+.3f})    "
                      f"PACF median = {sub['pacf'].median():+.3f}")

if __name__ == "__main__":
    main()
