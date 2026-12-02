"""
Analysis step 3 -- SI Fig. S3 (target distribution)

Gaussian vs Laplace fit, QQ plots and mean-excess plots of monthly log-
returns.

Inputs (read):
    data/processed/test.parquet
    data/processed/train.parquet
    data/processed/validation.parquet

Outputs (written):
    outputs/figures/FigS3_target_distribution.pdf
    outputs/figures/FigS3_target_distribution.png
    outputs/tables/target_distribution_stats.csv

Run:
    uv run python scripts/analysis/03_fig_s3_target_distribution.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Target distribution diagnostic: is ``return_price`` actually heavy-tailed?

Before committing to Hybrid Pareto / Laplace / Student-t mixture components,
we need empirical evidence that Gaussian tails are inadequate.  Produces:

  (1) Descriptive statistics per country + pooled:
      n, mean, sd, skewness, excess kurtosis, min, 1% / 5% / 50% / 95% /
      99% quantiles, max, Jarque-Bera statistic + p-value, Anderson-Darling
      (vs Normal), Shapiro-Wilk.  Excess kurtosis > 0 means fatter than
      Gaussian; Laplace has excess kurtosis = 3; t with v=4 has = 3; t
      with v=3 has infinite.

  (2) One figure per country (and pooled) with three panels:
      (a) Empirical density histogram + fitted Normal + fitted Laplace
          (same mean/scale as data) overlaid.  Shows tail-fit visually.
      (b) QQ plot of empirical vs Normal theoretical quantiles.
          Heavy tails show as an S-shape flaring at the extremes.
      (c) Mean-excess plot (canonical EVT diagnostic): for each
          threshold u, plot the mean of (y - u | y > u) against u.
          A LINEAR mean-excess curve with positive slope indicates a
          GPD-like upper tail (exponential or heavier); a FLAT curve
          indicates exponential.  Slope tells us the tail shape ``xi``:
          linear-increasing -> heavy (xi > 0); linear-decreasing -> bounded
          (xi < 0); flat -> exponential (xi = 0, i.e. Gumbel).
"""

from __future__ import annotations


from pathlib import Path

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

from scipy import stats

from sahel_signals.config import load_config, setup_logging

COUNTRY_COLOR = {
    "Burkina": "#1f77b4",
    "Mali":    "#d62728",
    "Niger":   "#2ca02c",
    "Pooled":  "#7f7f7f",
}

def _add_country_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "country_label" in df.columns:
        return df
    b = np.asarray(df.get("Country_Burkina", 0))
    n = np.asarray(df.get("Country_Niger", 0))
    df["country_label"] = np.where(
        b == 1, "Burkina", np.where(n == 1, "Niger", "Mali")
    )
    return df

def _descriptive_stats(y: np.ndarray) -> dict:
    """Full descriptive stats with tail-thickness diagnostics."""
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 10:
        return {"n": n}
    mean = float(np.mean(y))
    sd = float(np.std(y, ddof=1))
    skew = float(stats.skew(y))
    xkurt = float(stats.kurtosis(y, fisher=True))  # Fisher = excess (Gaussian = 0)
    qs = np.quantile(y, [0.01, 0.05, 0.50, 0.95, 0.99])
    jb = stats.jarque_bera(y)
    try:
        ad = stats.anderson(y, dist="norm")
        ad_stat = float(ad.statistic)
    except Exception:
        ad_stat = float("nan")
    # Shapiro-Wilk has an n <= 5000 limit in SciPy
    if n <= 5000:
        sw = stats.shapiro(y)
        sw_stat, sw_p = float(sw.statistic), float(sw.pvalue)
    else:
        # sub-sample to 5000 for SW
        idx = np.random.default_rng(42).choice(n, 5000, replace=False)
        sw = stats.shapiro(y[idx])
        sw_stat, sw_p = float(sw.statistic), float(sw.pvalue)
    return {
        "n":    n,
        "mean": mean,
        "sd":   sd,
        "skew": skew,
        "excess_kurt": xkurt,
        "min":  float(np.min(y)),
        "q01":  float(qs[0]),
        "q05":  float(qs[1]),
        "q50":  float(qs[2]),
        "q95":  float(qs[3]),
        "q99":  float(qs[4]),
        "max":  float(np.max(y)),
        "JB_stat":   float(jb.statistic),
        "JB_p":      float(jb.pvalue),
        "AD_stat":   ad_stat,
        "SW_stat":   sw_stat,
        "SW_p":      sw_p,
    }

def _fit_normal(y: np.ndarray):
    return float(np.mean(y)), float(np.std(y, ddof=1))

def _fit_laplace(y: np.ndarray):
    """MLE for Laplace(loc, scale): loc = median, scale = mean |y - median|."""
    loc = float(np.median(y))
    scale = float(np.mean(np.abs(y - loc)))
    return loc, scale

def _mean_excess(y: np.ndarray, u_grid: np.ndarray):
    """e(u) = E[y - u | y > u] on the grid.  Returns (u_grid_used, mx)."""
    mx = np.full_like(u_grid, np.nan, dtype=float)
    for i, u in enumerate(u_grid):
        above = y[y > u]
        if len(above) >= 20:
            mx[i] = float(np.mean(above - u))
    return u_grid, mx

def _plot_country(ax_hist, ax_qq, ax_me, y, country):
    color = COUNTRY_COLOR[country]
    n_loc, n_scale = _fit_normal(y)
    lap_loc, lap_scale = _fit_laplace(y)

    # (a) Histogram + Normal + Laplace overlay
    ax_hist.hist(y, bins=60, density=True, alpha=0.55, color=color,
                 edgecolor="#333", linewidth=0.3,
                 label=f"{country} (n={len(y):,})")
    grid = np.linspace(y.min(), y.max(), 400)
    ax_hist.plot(grid, stats.norm.pdf(grid, n_loc, n_scale),
                 color="#111", linewidth=1.4, linestyle="-",
                 label=f"Normal({n_loc:+.3f}, {n_scale:.3f})")
    ax_hist.plot(grid, stats.laplace.pdf(grid, lap_loc, lap_scale),
                 color="#e377c2", linewidth=1.4, linestyle="--",
                 label=f"Laplace({lap_loc:+.3f}, {lap_scale:.3f})")
    ax_hist.axvline(0, color="#888", linewidth=0.6, linestyle=":")
    ax_hist.set_xlabel("return_price")
    ax_hist.set_ylabel("density")
    ax_hist.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    ax_hist.set_title(f"(a) {country} — density + Gaussian/Laplace fits",
                      fontweight="bold")

    # (b) QQ plot vs Normal
    sorted_y = np.sort(y)
    th = stats.norm.ppf((np.arange(1, len(y) + 1) - 0.5) / len(y),
                        loc=n_loc, scale=n_scale)
    ax_qq.scatter(th, sorted_y, s=3, color=color, alpha=0.45)
    lim = [min(th.min(), sorted_y.min()), max(th.max(), sorted_y.max())]
    ax_qq.plot(lim, lim, color="#111", linewidth=0.8, linestyle="--")
    ax_qq.set_xlabel("Normal theoretical quantiles")
    ax_qq.set_ylabel("Empirical quantiles")
    xk = stats.kurtosis(y, fisher=True)
    ax_qq.set_title(
        f"(b) {country} — QQ vs Normal  (excess kurt = {xk:+.2f})",
        fontweight="bold")
    ax_qq.grid(True, alpha=0.25)

    # (c) Mean-excess plot (upper tail)
    u_grid = np.quantile(y, np.linspace(0.5, 0.98, 40))
    us, mx = _mean_excess(y, u_grid)
    valid = np.isfinite(mx)
    ax_me.plot(us[valid], mx[valid],
               color=color, marker="o", markersize=3.5,
               linewidth=1.3, label=f"{country}")
    # Reference: Gaussian mean-excess (exponential decay)
    x = np.linspace(us[valid].min(), us[valid].max(), 100)
    gauss_me = stats.norm.pdf((x - n_loc) / n_scale) / \
        (1 - stats.norm.cdf((x - n_loc) / n_scale) + 1e-12) * n_scale - (x - n_loc)
    # Simpler: Gaussian inverse-Mills ratio. Keep on plot as reference curve.
    ax_me.plot(x, gauss_me, color="#111", linewidth=0.8, linestyle=":",
               label="Gaussian reference")
    ax_me.axhline(y[y > 0].mean() if (y > 0).any() else 0,
                  color="#888", linewidth=0.4, linestyle=":")
    ax_me.set_xlabel("Threshold u")
    ax_me.set_ylabel("Mean excess  E[y - u | y > u]")
    ax_me.set_title(f"(c) {country} — mean-excess plot (upper tail)",
                    fontweight="bold")
    ax_me.legend(fontsize=7.5)
    ax_me.grid(True, alpha=0.25)

def main():
    setup_logging()
    cfg = load_config()
    root = Path(cfg.root)

    # Load all splits, concatenate — we want the whole target distribution
    frames = []
    for split in ("train", "validation", "test"):
        p = getattr(cfg.paths.processed, split)
        if p.exists():
            df = pd.read_parquet(p)
            df["split"] = split
            frames.append(df[["return_price", "Country_Burkina",
                               "Country_Niger", "split"]])
    if not frames:
        raise SystemExit("No processed splits found.  Run python reproduce.py --stage data first.")
    df = pd.concat(frames, ignore_index=True).dropna(subset=["return_price"])
    df = _add_country_label(df)

    # ----- Descriptive stats per country + pooled (all splits combined) -----
    rows = []
    for country in ["Burkina", "Mali", "Niger", "Pooled"]:
        if country == "Pooled":
            y = df["return_price"].to_numpy()
        else:
            y = df.loc[df["country_label"] == country, "return_price"].to_numpy()
        stats_d = _descriptive_stats(y)
        stats_d["group"] = country
        rows.append(stats_d)
    stats_df = pd.DataFrame(rows).set_index("group")

    print("=" * 92)
    print("Target distribution — descriptive statistics (all splits combined)")
    print("=" * 92)
    cols = ["n", "mean", "sd", "skew", "excess_kurt",
            "min", "q01", "q05", "q50", "q95", "q99", "max",
            "JB_stat", "JB_p", "SW_stat", "SW_p"]
    print(stats_df[cols].to_string(
        float_format=lambda x: f"{x:+.4f}" if abs(x) > 1e-4
        and abs(x) < 100 else f"{x:.2e}"))

    out_csv = root / "outputs" / "tables" / "target_distribution_stats.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    stats_df.to_csv(out_csv, float_format="%.6g")
    print(f"\nSaved table: {out_csv}")

    # ----- Per-split summary (quick sanity check) -----
    print("\n" + "=" * 92)
    print("Excess kurtosis per country x split (Gaussian = 0.00; Laplace = 3.00)")
    print("=" * 92)
    pivot_rows = []
    for country in ["Burkina", "Mali", "Niger"]:
        for split in ("train", "validation", "test"):
            mask = (df["country_label"] == country) & (df["split"] == split)
            y = df.loc[mask, "return_price"].to_numpy()
            if len(y) >= 30:
                pivot_rows.append({
                    "country": country,
                    "split": split,
                    "n": len(y),
                    "excess_kurt": float(stats.kurtosis(y, fisher=True)),
                    "skew": float(stats.skew(y)),
                    "sd": float(np.std(y, ddof=1)),
                })
    pivot = pd.DataFrame(pivot_rows)
    print(pivot.to_string(index=False,
                          float_format=lambda x: f"{x:+.3f}"))

    # ----- Figures -----
    print("\n" + "=" * 92)
    print("Building diagnostic figures…")
    print("=" * 92)

    fig, axes = plt.subplots(4, 3, figsize=(15, 16), squeeze=False)
    for i, country in enumerate(["Burkina", "Mali", "Niger", "Pooled"]):
        if country == "Pooled":
            y = df["return_price"].to_numpy()
        else:
            y = df.loc[df["country_label"] == country, "return_price"].to_numpy()
        _plot_country(axes[i, 0], axes[i, 1], axes[i, 2], y, country)

    fig.suptitle(
        "Target distribution diagnostics — is return_price heavy-tailed?",
        fontsize=14, fontweight="bold", y=1.00)
    plt.tight_layout()

    out_fig = root / "outputs" / "figures" / "FigS3_target_distribution.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=180, bbox_inches="tight")
    fig.savefig(out_fig.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {out_fig}")

    # ----- Interpretation -----
    print("\n" + "=" * 92)
    print("Interpretation")
    print("=" * 92)
    p = stats_df.loc["Pooled"]
    print(f"Pooled excess kurtosis = {p['excess_kurt']:+.2f}")
    if p['excess_kurt'] < 1.0:
        verdict = ("CLOSE TO GAUSSIAN: excess kurt < 1.  Heavy-tail "
                   "machinery (Hybrid Pareto, Laplace) is UNLIKELY to "
                   "help materially.  Stick with Gaussian mixture.")
    elif p['excess_kurt'] < 3.0:
        verdict = ("MILD FAT TAILS: 1 < excess kurt < 3.  Laplace "
                   "(kurt=3) would be a good match.  Hybrid Pareto is "
                   "overkill — Laplace mixture is the right trade-off.")
    elif p['excess_kurt'] < 6.0:
        verdict = ("MODERATE FAT TAILS: 3 < excess kurt < 6.  Laplace or "
                   "Student-t (v=5-6).  Hybrid Pareto starts to pay off "
                   "if tail accuracy is the priority.")
    else:
        verdict = ("HEAVY FAT TAILS: excess kurt > 6.  Hybrid Pareto or "
                   "Student-t (v=3-4) strongly recommended.  Gaussian "
                   "mixture will mis-calibrate the tails even with K>=4.")
    print(verdict)
    print()
    print("JB / SW tests of normality: both should reject H_0 strongly "
          "on any fat-tailed sample.  Check pooled JB_p and SW_p above.")

if __name__ == "__main__":
    main()
