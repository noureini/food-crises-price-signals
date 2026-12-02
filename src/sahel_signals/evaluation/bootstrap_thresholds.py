"""
Build the (market, horizon) threshold table used consistently by all
benchmark models to binarize continuous log-return forecasts into
crisis-alarm outcomes.

Two modes are supported:

1. ``absolute_shock`` (paper default) — fixed log-return thresholds
   tau_h = log(1 + delta_h) with delta schedule anchored to the
   empirical distribution of peak returns during documented Sahel
   food-price crises.  Formally, delta_h* = Q_10(P_h) where P_h is
   the distribution of per-(market x episode) peak h-month cumulative
   log-returns across four documented crises (2005 Niger, 2007-08
   global, 2010-12 Sahel drought, 2017-18 regional; n = 167 peaks).
   The resulting anchor

       delta_1 = 10%   delta_3 = 16%   delta_6 = 21%

   means that at each horizon at least 90% of documented Sahel crisis
   peaks exceed the threshold -- i.e., the threshold is the LOWER
   ENVELOPE of observed crisis magnitudes.  This mode is model-agnostic
   (no competitor's parametric form appears in tau), cross-market
   commensurable (same percent change in every market), and anchored
   to real observed crisis events (not statistical percentiles of the
   marginal return distribution or literature conventions).  At h=1
   the data-anchored value coincides with the policy-convention 10%
   of Headey & Fan (2008), Timmer (2010), and World Bank Food Price
   Watch (2014) to within 0.1 percentage points.  The per-episode peak
   magnitudes and the anchor were computed in a separate calibration
   that is not part of this package; the resulting deltas are fixed in
   ``DEFAULT_SHOCK_DELTAS``.

2. ``bootstrap`` (diagnostic) — 95th-percentile moving-block bootstrap per
   market on the TRAINING window.  Available for internal diagnostics
   only; not used in the paper because of regime-shift sensitivity and
   per-market incommensurability.

3. ``ifpa`` (diagnostic) — time-varying mu_rolling + k*sqrt(h)*sigma_rolling.
   Available for internal diagnostics only; not used in the paper
   because the rolling-window estimator straddles the train/test
   boundary, contaminating the alarm definition with test-period data.

Why these magnitudes map to distinct crisis archetypes:
    h=1 (10%)  captures FLASH SHOCKS -- localised supply disruption,
               speculation, transport closure, one-off conflict events.
               Headey & Fan (2008) 'significant spike' magnitude.
    h=3 (16%)  captures SEASONAL / HARVEST crises -- failed rainy
               season, sustained macro transmission across a quarter.
    h=6 (21%)  captures STRUCTURAL emergencies at their ONSET level
               (Q_10), i.e., the minimum magnitude at which documented
               six-month crisis peaks have historically manifested in
               the Sahel.

References:
    Headey, D. & Fan, S. (2008). Anatomy of a crisis: the causes and
        consequences of surging food prices.  Agric. Econ. 39:375-391.
    Timmer, C.P. (2010). Reflections on food crises past.  Food Policy
        35(1):1-11.
    World Bank Food Price Watch (2011-2019).  Quarterly briefs.
    Fluss, R., Faraggi, D. & Reiser, B. (2005). Estimation of the Youden
        Index and its associated cutoff point.  Biometrical J. 47(4).
    Kunsch H.R. (1989). The Jackknife and the Bootstrap for General
        Stationary Observations.  Ann. Stat. 17(3):1217-1241.  [bootstrap mode]
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.evaluation.exceedance import bootstrap_market_thresholds

logger = logging.getLogger(__name__)

HORIZON_TARGET = {1: "return_price",
                   3: "return_price_3m",
                   6: "return_price_6m"}

# Paper-default absolute-shock calibration, anchored to the 10th
# percentile of peak returns observed during four documented Sahel
# food-price crises (2005 Niger, 2007-08 global, 2010-12 Sahel drought,
# 2017-18 regional; n = 167 (market x episode) peaks).
# Interpretation: at each horizon, at least 90% of
# documented crisis peaks in the Sahel exceed delta_h -- so the
# threshold is the LOWER ENVELOPE of observed crisis magnitudes and
# therefore catches documented crises at their onset.
#
# Empirical Q_10 values are {h=1: 9.9%, h=3: 16.0%, h=6: 20.6%}; we
# round to {10%, 16%, 21%} to preserve the two-decimal convergence with
# the policy-convention value of the literature at h=1
# (Headey & Fan 2008; Timmer 2010; World Bank FPW 2014).
DEFAULT_SHOCK_DELTAS: dict[int, float] = {1: 0.10, 3: 0.16, 6: 0.21}


def build_absolute_shock_thresholds(
    train_df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 3, 6),
    horizons_delta: dict[int, float] | None = None,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Fixed log-return thresholds tau_h = log(1 + delta_h) per horizon.

    Identical scalar tau for every market within a horizon; satisfies
    the four requirements for a PNAS-grade alarm definition:
      * parametric independence — tau has no competitor's functional
        form
      * temporal exogeneity — tau is a constant, no data dependence
      * economic anchoring — delta_h cites documented crisis magnitudes
      * cross-market commensurability — same physical percent change
        in every market

    Parameters
    ----------
    train_df : pd.DataFrame
        Panel used only to enumerate (Country, market) pairs; no moments
        are computed from it, so the choice of window is inert.  Pass
        train or train+val for convenience.
    horizons : tuple of int
        Horizons to compute.  Default (1, 3, 6).
    horizons_delta : dict, optional
        Per-horizon delta overrides.  Defaults to DEFAULT_SHOCK_DELTAS
        (0.10, 0.16, 0.21).
    out_path : Path, optional
        Write parquet cache here.

    Returns
    -------
    DataFrame with columns: Country, market, horizon, mean_threshold,
    lower_threshold, upper_threshold.  lower == upper == mean because
    tau is a deterministic constant with no sampling uncertainty.
    Schema matches ``build_threshold_table`` so downstream code is
    unchanged.
    """
    deltas = dict(DEFAULT_SHOCK_DELTAS)
    if horizons_delta is not None:
        deltas.update(horizons_delta)

    pairs = (
        train_df[["Country", "market"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    rows = []
    for h in horizons:
        if h not in deltas:
            logger.warning("No delta set for h=%d; skipping", h)
            continue
        tau = float(np.log1p(deltas[h]))
        logger.info(
            "Absolute-shock threshold for h=%d: delta=%.0f%% -> tau=%.4f",
            h, deltas[h] * 100, tau,
        )
        for _, r in pairs.iterrows():
            rows.append({
                "Country": r["Country"],
                "market": r["market"],
                "horizon": h,
                "mean_threshold": tau,
                "lower_threshold": tau,
                "upper_threshold": tau,
            })

    out = pd.DataFrame(rows)[
        ["Country", "market", "horizon",
         "mean_threshold", "lower_threshold", "upper_threshold"]
    ]

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)
        logger.info("Wrote %d absolute-shock thresholds to %s",
                     len(out), out_path)
    return out


def build_threshold_table(
    train_df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 3, 6),
    quantile: float = 0.95,
    n_bootstrap: int = 10_000,
    block_size: int = 12,
    seed: int = 42,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Compute (market × horizon) bootstrap thresholds and cache to parquet.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training-period panel (2003-04 -> 2017-01 or train+val).  Must
        contain `Country`, `market`, and every target column listed in
        HORIZON_TARGET for the requested horizons.
    horizons : tuple of int
        Horizons to compute.  Default (1, 3, 6).
    quantile : float
        Threshold quantile, paper convention 0.95.
    n_bootstrap : int
        Number of moving-block bootstrap replicates.  10 000 is
        conservative for stable 95th percentiles.
    block_size : int
        Block length for the moving-block bootstrap.  Default 12 months
        (one seasonal cycle).

    Returns
    -------
    DataFrame with columns: Country, market, horizon, mean_threshold,
    lower_threshold, upper_threshold.  One row per (market, horizon).
    """
    frames = []
    for h in horizons:
        target = HORIZON_TARGET[h]
        if target not in train_df.columns:
            logger.warning("Skipping h=%d: column %r not in train_df", h, target)
            continue
        logger.info("Bootstrap thresholds for h=%d on target=%s "
                     "(q=%.2f, B=%d, block=%d)",
                     h, target, quantile, n_bootstrap, block_size)
        # Drop NaN target (forward-looking horizons have tail-NaN rows)
        subset = train_df.dropna(subset=[target]).copy()
        # The existing bootstrap helper takes an explicit `country_col`
        # argument; pass "Country" directly — no column-renaming
        # gymnastics needed.
        tbl = bootstrap_market_thresholds(
            subset,
            return_col=target,
            market_col="market",
            country_col="Country",
            quantile=quantile,
            n_bootstrap=n_bootstrap,
            block_size=block_size,
            seed=seed,
        )
        tbl.insert(0, "horizon", h)
        # ``bootstrap_market_thresholds`` returns a 'country' column
        # (lowercase) regardless of the input column name; standardize.
        if "country" in tbl.columns and "Country" not in tbl.columns:
            tbl = tbl.rename(columns={"country": "Country"})
        frames.append(tbl)

    out = pd.concat(frames, ignore_index=True)
    out = out[["Country", "market", "horizon",
               "mean_threshold", "lower_threshold", "upper_threshold"]]

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)
        logger.info("Wrote %d (market, horizon) thresholds to %s",
                     len(out), out_path)
    return out


def tau_per_row(
    thresholds: pd.DataFrame, test_df: pd.DataFrame, horizon: int,
) -> np.ndarray:
    """Return an array of length len(test_df) with the market-specific
    tau_{i,h} for each test observation.

    Supports two threshold schemas:
      * Static:            columns [Country, market, horizon, mean_threshold]
                           -> one tau per (Country, market) for this horizon.
      * Time-varying IFPA: columns [Country, market, Year, Month, horizon, tau]
                           -> one tau per (Country, market, Year, Month).

    Schema is auto-detected from the presence of 'tau' vs 'mean_threshold'
    columns.  Test rows without a matching tau get NaN (caller decides).
    """
    sub = thresholds[thresholds["horizon"] == horizon]
    if "tau" in sub.columns and {"Year", "Month"}.issubset(sub.columns):
        # Dynamic IFPA-style: merge on (Country, market, Year, Month)
        merged = test_df[["Country", "market", "Year", "Month"]].merge(
            sub[["Country", "market", "Year", "Month", "tau"]],
            on=["Country", "market", "Year", "Month"],
            how="left",
        )
        return merged["tau"].to_numpy(dtype=float)
    # Static schema: one tau per (Country, market)
    lookup = sub.set_index(["Country", "market"])["mean_threshold"]
    keys = list(zip(test_df["Country"], test_df["market"]))
    return np.asarray([lookup.get(k, np.nan) for k in keys], dtype=float)


# ---------------------------------------------------------------------
# IFPA-style time-varying thresholds (FAO Indicator of Food Price
# Anomalies, adapted to the h-month forecast horizon).
# ---------------------------------------------------------------------

def build_ifpa_style_thresholds(
    panel_df: pd.DataFrame,
    base_return_col: str = "return_price",
    window: int = 24,
    k: float = 1.0,
    min_periods: int = 12,
    horizons: tuple[int, ...] = (1, 3, 6),
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Build a per-(Country, market, Year, Month, horizon) time-varying
    IFPA-style threshold table.

    Definition
    ----------
    For each market i and each month t, the h-month alarm threshold is

        tau_{i,t}^{(h)} = mu_{i,t}  +  k * sqrt(h) * sigma_{i,t}

    where (mu_{i,t}, sigma_{i,t}) are the trailing ``window``-month
    rolling mean and standard deviation of the h=1 log-returns of market
    i, using strictly past information only (shift(1)).  Scaling by
    sqrt(h) is the random-walk aggregation rule that FAO IFPA uses to
    map its quarterly/annual CQGR/CAGR statistics to a common scale; it
    adapts to the realised conditional volatility at time t and
    therefore cleanly handles regime shifts that frozen training-window
    percentiles cannot.

    Severity coefficient
    --------------------
    k = 1.0  matches IFPA's "Price Pressure" (moderately high) alarm
    k = 1.5  matches IFPA's "Abnormally High" alarm
    Use k = 1.0 by default for Panel B of the benchmark (higher-power
    test than k = 1.5 with this sample size).

    References
    ----------
    Araujo-Enciso S.R., Fellmann T. (2014). Monitoring and analysis of
        food prices with FAO-GIEWS indicator of Food Price Anomalies.
        FAO Statistics Division Working Paper ESS/14-03.
    """
    df = panel_df.copy()
    if "Date" not in df.columns:
        df["Date"] = pd.to_datetime(
            dict(year=df["Year"], month=df["Month"], day=1)
        )
    df = df.sort_values(["Country", "market", "Date"]).reset_index(drop=True)

    # Rolling mu and sigma of the base (h=1) returns, shifted by 1 to
    # enforce strict causality (at time t we use information from
    # [t-window, t-1]).
    grp = df.groupby(["Country", "market"], sort=False)[base_return_col]
    mu_roll  = grp.transform(
        lambda s: s.rolling(window, min_periods=min_periods).mean().shift(1)
    )
    sig_roll = grp.transform(
        lambda s: s.rolling(window, min_periods=min_periods).std().shift(1)
    )

    frames = []
    for h in horizons:
        tau = mu_roll + k * np.sqrt(h) * sig_roll
        frames.append(pd.DataFrame({
            "Country": df["Country"].values,
            "market":  df["market"].values,
            "Year":    df["Year"].values,
            "Month":   df["Month"].values,
            "horizon": h,
            "tau":     tau.values,
            "mu_hist": mu_roll.values,
            "sigma_hist": sig_roll.values,
        }))

    out = pd.concat(frames, ignore_index=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)
        logger.info("Wrote IFPA-style thresholds (%d rows, k=%.2f, "
                     "window=%d) to %s", len(out), k, window, out_path)
    return out


def attach_tau(
    df: pd.DataFrame,
    thresholds: pd.DataFrame,
    horizon: int,
    col_name: str = "tau",
) -> pd.DataFrame:
    """Return a copy of ``df`` with a per-row ``col_name`` column
    populated from ``thresholds`` (either static or IFPA-style)."""
    df = df.copy()
    df[col_name] = tau_per_row(thresholds, df, horizon)
    return df


def main() -> None:
    """CLI: build the alarm-threshold table used by Panel B of the
    benchmark.  Default mode ``absolute_shock`` is the paper's primary
    configuration; ``bootstrap`` and ``ifpa`` remain available for
    internal diagnostics but are not used in the paper's results."""
    import argparse
    from sahel_signals.config import load_config, setup_logging
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["absolute_shock", "bootstrap", "ifpa"],
        default="absolute_shock",
        help=(
            "Threshold schema (default: absolute_shock -- paper primary). "
            "absolute_shock = fixed tau = log(1+delta) with delta "
            "anchored to Q_10 of observed Sahel crisis peaks "
            "{1: 10%%, 3: 16%%, 6: 21%%}; "
            "bootstrap = training-window 95th-pct moving-block (diagnostic); "
            "ifpa = time-varying mu + k*sqrt(h)*sigma (diagnostic)."
        ),
    )
    parser.add_argument(
        "--delta-h1", type=float, default=0.10,
        help="Absolute-shock threshold for h=1 (default: 0.10 = 10%%, "
             "Q_10 of observed crisis peaks).",
    )
    parser.add_argument(
        "--delta-h3", type=float, default=0.16,
        help="Absolute-shock threshold for h=3 (default: 0.16 = 16%%, "
             "Q_10 of observed crisis peaks).",
    )
    parser.add_argument(
        "--delta-h6", type=float, default=0.21,
        help="Absolute-shock threshold for h=6 (default: 0.21 = 21%%, "
             "Q_10 of observed crisis peaks).",
    )
    parser.add_argument("--pool", choices=["train", "train_val", "full"],
                         default="train_val",
                         help="Pool used to ENUMERATE markets (absolute_shock) "
                              "or COMPUTE quantiles (bootstrap).  Ignored in "
                              "ifpa mode.")
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--block-size", type=int, default=12)
    parser.add_argument("--ifpa-window", type=int, default=24,
                         help="Rolling window (months) for IFPA-style mu/sigma.")
    parser.add_argument("--ifpa-k", type=float, default=1.0,
                         help="Severity coefficient (1.0 = 'price pressure', "
                              "1.5 = 'abnormally high').")
    parser.add_argument("--out", default=None,
                         help="Override output parquet path.")
    args = parser.parse_args()

    cfg = load_config()
    root = Path(cfg.root)
    train = pd.read_parquet(root / "data" / "processed" / "train.parquet")
    val   = pd.read_parquet(root / "data" / "processed" / "validation.parquet")
    test  = pd.read_parquet(root / "data" / "processed" / "test.parquet")

    if args.mode == "absolute_shock":
        # Paper default.  Pool is used only to enumerate (Country,market)
        # pairs — no moments are estimated from it.
        if args.pool == "train_val":
            pool = pd.concat([train, val], ignore_index=True)
        elif args.pool == "full":
            pool = pd.concat([train, val, test], ignore_index=True)
        else:
            pool = train
        deltas = {1: args.delta_h1, 3: args.delta_h3, 6: args.delta_h6}
        print(f"[absolute_shock] delta schedule: "
              f"h=1 -> {deltas[1]*100:.0f}%  "
              f"h=3 -> {deltas[3]*100:.0f}%  "
              f"h=6 -> {deltas[6]*100:.0f}%  "
              f"({pool[['Country','market']].drop_duplicates().shape[0]} markets)")
        out_path = (Path(args.out) if args.out else
                    root / "data" / "processed" / "bootstrap_thresholds.parquet")
        out = build_absolute_shock_thresholds(
            pool,
            horizons_delta=deltas,
            out_path=out_path,
        )
        print(f"\nWrote {len(out)} (market, horizon) rows to {out_path.name}.")
        print(out.groupby("horizon")["mean_threshold"].first()
              .to_frame("tau").assign(
                  delta_pct=lambda d: (np.exp(d["tau"]) - 1) * 100
              ).round(4))
    elif args.mode == "bootstrap":
        if args.pool == "train_val":
            pool = pd.concat([train, val], ignore_index=True)
        elif args.pool == "full":
            pool = pd.concat([train, val, test], ignore_index=True)
        else:
            pool = train
        print(f"[bootstrap] Building thresholds on pool of {len(pool)} rows")
        out_path = (Path(args.out) if args.out else
                    root / "data" / "processed" / "bootstrap_thresholds.parquet")
        out = build_threshold_table(
            pool,
            n_bootstrap=args.n_bootstrap,
            block_size=args.block_size,
            out_path=out_path,
        )
        print(f"\nWrote {len(out)} (market, horizon) rows.")
        print(out.groupby("horizon")["mean_threshold"].describe().round(3))
    else:
        # IFPA: always compute on the full chronological panel so that
        # test rows get a causal rolling tau from train+val history
        # (shift-1 ensures no look-ahead).
        panel = pd.concat([train, val, test], ignore_index=True)
        print(f"[ifpa] Building time-varying thresholds on "
              f"{len(panel)} rows; window={args.ifpa_window}, "
              f"k={args.ifpa_k}")
        out_path = (Path(args.out) if args.out else
                    root / "data" / "processed" / "ifpa_thresholds.parquet")
        out = build_ifpa_style_thresholds(
            panel,
            window=args.ifpa_window,
            k=args.ifpa_k,
            out_path=out_path,
        )
        print(f"\nWrote {len(out):,} (market, month, horizon) rows.")
        print(out.groupby("horizon")["tau"].describe().round(4))


if __name__ == "__main__":
    main()
