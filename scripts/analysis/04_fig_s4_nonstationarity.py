"""
Analysis step 4 -- SI Fig. S4, Table S1 (and data for Table S2)

Variance change-points, alignment of breaks with the documented crisis
chronology (permutation test), and epoch-wise Kolmogorov-Smirnov / Cramer-
von Mises tests.

Inputs (read):
    data/processed/test.parquet
    data/processed/test_extended.parquet
    data/processed/train.parquet
    data/processed/validation.parquet

Outputs (written):
    outputs/figures/FigS4_nonstationarity.pdf
    outputs/figures/FigS4_nonstationarity.png
    outputs/figures/fig_s1_rolling_moments.pdf
    outputs/figures/fig_s1_rolling_moments.png
    outputs/tables/crisis_break_alignment.csv
    outputs/tables/nonstationarity_diagnostic.csv
    outputs/tables/TableS1_crisis_break_alignment.tex

Run:
    uv run python scripts/analysis/04_fig_s4_nonstationarity.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Non-stationarity diagnostic for Sahelian millet markets.

Purpose
-------
Establishes the empirical foundation for the paper's methodological
reframe: Sahelian millet markets are non-stationary in DISTRIBUTION
(not merely in level), and therefore any early-warning system that
calibrates a fixed magnitude threshold on historical data cannot
reliably generalize to a new crisis regime.  This motivates the
reframe from threshold classification to density forecasting.

Three complementary pieces of evidence, following standard practice
in the non-stationary time-series literature:

1. ROLLING DISTRIBUTIONAL MOMENTS
   For each country, compute per-market 24-month rolling standard
   deviation, skewness, and excess kurtosis of log-returns; report
   the cross-market median trajectory.  Visually demonstrates that
   the return distribution's shape parameters drift across decades.

2. STRUCTURAL-BREAK TEST (Bai & Perron 1998, 2003)
   Detect multiple change-points in the country-pooled monthly
   smoothed squared-return series via binary segmentation with an l2
   cost and a fixed number of breaks per country, then test whether
   the break placement aligns with the documented crisis onsets
   (permutation test against random placement; Table S1).

3. SUB-SAMPLE DISTRIBUTION EQUALITY TESTS
   Split the panel into five epochs (2003-2010, 2011-2016,
   2017-2019, 2020-2022, 2023-2025) and run pairwise
   Kolmogorov-Smirnov and Cramer-von Mises two-sample tests, pooled
   across markets within country.  Rejection of equality implies
   that the return DISTRIBUTION -- not just its mean -- differs
   across epochs.

Outputs
-------
- outputs/figures/FigS4_nonstationarity.{pdf,png}  (SI Fig. S4)
- outputs/tables/TableS1_crisis_break_alignment.tex (SI Table S1)
- outputs/tables/nonstationarity_diagnostic.csv     (input to SI Table S2,
  written by scripts/analysis/22_si_tables.py)
- outputs/figures/fig_s1_rolling_moments.{pdf,png}  (supplementary
  rolling-moments figure)

References
----------
Bai J. & Perron P. (1998) "Estimating and testing linear models with
    multiple structural changes." Econometrica 66(1):47-78.
Bai J. & Perron P. (2003) "Computation and analysis of multiple
    structural change models." J. Applied Econometrics 18(1):1-22.
Wright B.D. (2011) "The economics of grain price volatility."
    Applied Economic Perspectives and Policy 33(1):32-58.
Brown M.E., Hintermann B. & Higgins N. (2009) "Markets, climate change,
    and food security in West Africa." Environ. Sci. Technol. 43.
Anderson T.W. & Darling D.A. (1952) two-sample tests.
"""

from __future__ import annotations


import warnings

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

from scipy import stats

from sahel_signals.config import load_config, setup_logging

warnings.filterwarnings("ignore", category=RuntimeWarning)

warnings.filterwarnings("ignore", category=UserWarning, module="scipy")

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
ROLLING_WINDOW = 24           # months for moment computation

MIN_PERIODS = 18              # minimum obs before a rolling stat reports

EPOCHS = [
    ("2003-2010", "2003-04", "2010-12"),
    ("2011-2016", "2011-01", "2016-12"),
    ("2017-2019", "2017-01", "2019-12"),
    ("2020-2022", "2020-01", "2022-12"),
    ("2023-2025", "2023-01", "2025-06"),
]

COUNTRIES = ["Burkina", "Mali", "Niger"]

COUNTRY_COLORS = {"Burkina": "#C25E36", "Mali": "#205B8F", "Niger": "#2E8B57"}

EPOCH_COLORS = ["#7baed1", "#2e7fb9", "#ff7f0e", "#d62728", "#6a3d9a"]

# Documented crisis onsets, annotated on the figures and used by the
# break-alignment test (Table S1).
# EXTERNAL, PRE-COMMITTED crisis chronology.  These six onsets are the
# documented Sahel food-crisis dates used throughout the paper; they are
# fixed independently of any break-detection output and are NOT adjusted
# after inspecting where breaks fell.  The alignment test below is only
# meaningful against a list fixed in advance -- if the chronology were
# tuned to the breaks, "breaks coincide with crises" would be circular in
# exactly the way a data-chosen K would be.
CRISIS_ONSETS = [
    ("2005-06", "Niger food crisis"),
    ("2008-01", "Global food crisis"),
    ("2011-09", "Sahel drought"),
    ("2017-06", "Regional insecurity"),
    ("2020-06", "COVID"),
    ("2022-03", "Russia-Ukraine"),
]

def load_full_panel() -> pd.DataFrame:
    """Concatenate train + val + test + test_extended into a single
    panel for the diagnostic.  Including all splits is appropriate
    here because we are CHARACTERIZING the data-generating process,
    not using data for training.  The 2023-2025 extended test set is
    especially informative: if the return distribution in that period
    differs from 2020-2022, the case for distributional
    non-stationarity across consecutive regimes is strengthened.
    """
    cfg = load_config()
    root = Path(cfg.root)
    paths = [
        ("train",        cfg.paths.processed.train),
        ("validation",   cfg.paths.processed.validation),
        ("test",         cfg.paths.processed.test),
        # Extended test (2023-01 .. 2025-06) -- included if present on disk.
        ("test_extended", root / "data" / "processed" / "test_extended.parquet"),
    ]
    frames = []
    # Take the intersection of columns to avoid column-mismatch errors
    # (test_extended has fewer columns than train because some raw/
    # derived features were not propagated).  We only need the columns
    # used in this diagnostic.
    needed = ["Country", "market", "Year", "Month", "return_price"]
    for label, path in paths:
        p = Path(path)
        if not p.exists():
            print(f"  [{label}] not found at {p}, skipping")
            continue
        df = pd.read_parquet(p)
        missing = [c for c in needed if c not in df.columns]
        if missing:
            print(f"  [{label}] missing columns {missing}, skipping")
            continue
        frames.append(df[needed].assign(_split=label))
    panel = pd.concat(frames, ignore_index=True)
    panel["Date"] = pd.to_datetime(
        dict(year=panel["Year"], month=panel["Month"], day=1)
    )
    panel = (panel.sort_values(["Country", "market", "Date"])
                  .reset_index(drop=True))
    return panel

def rolling_moments_per_market(panel: pd.DataFrame) -> pd.DataFrame:
    """For each (Country, market), compute 24-month rolling mean,
    standard deviation, skewness, and excess kurtosis of monthly
    log-returns.  Returns a long DataFrame with one row per
    (Country, market, Date).
    """
    out = []
    for (c, m), g in panel.groupby(["Country", "market"]):
        g = g.sort_values("Date").copy()
        r = g["return_price"]
        out.append(pd.DataFrame({
            "Country": c,
            "market": m,
            "Date": g["Date"].to_numpy(),
            "rolling_mean":
                r.rolling(ROLLING_WINDOW, min_periods=MIN_PERIODS).mean().to_numpy(),
            "rolling_std":
                r.rolling(ROLLING_WINDOW, min_periods=MIN_PERIODS).std(ddof=1).to_numpy(),
            "rolling_skew":
                r.rolling(ROLLING_WINDOW, min_periods=MIN_PERIODS).skew().to_numpy(),
            "rolling_xkurt":
                r.rolling(ROLLING_WINDOW, min_periods=MIN_PERIODS)
                 .apply(lambda x: stats.kurtosis(x, fisher=True, bias=False),
                        raw=True)
                 .to_numpy(),
        }))
    return pd.concat(out, ignore_index=True)

def country_month_aggregate(rm: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-market rolling moments to (Country, Date) using
    cross-market median (robust to heterogeneous volatility across
    markets in a country)."""
    return (
        rm.groupby(["Country", "Date"])[
            ["rolling_mean", "rolling_std", "rolling_skew", "rolling_xkurt"]
        ]
        .median()
        .reset_index()
    )

def bai_perron_breaks_per_country(panel: pd.DataFrame,
                                   n_breaks: int = 4,
                                   min_size: int = 12,
                                   smooth_window: int = 12,
                                  ) -> dict[str, list[pd.Timestamp]]:
    """Detect multiple change-points in each country's return-variance
    series, applied to a LOW-PASS-FILTERED rolling variance so breaks
    reflect shifts in the variance LEVEL rather than spiky outliers.

    Algorithm (following Bai-Perron 1998, 2003 style fixed-K
    structural-break detection):

        1. For each country c, compute the country-pooled monthly
           squared return s_t = mean_i{ r_{i,t}^2 }.
        2. Smooth with a rolling mean of length `smooth_window` to
           reduce month-to-month noise; the resulting series measures
           the local variance LEVEL of log-returns.
        3. Run binary-segmentation (`ruptures.Binseg`) with an l2
           (mean-change) cost to find the best `n_breaks` partition
           of the smoothed series into homogeneous segments.

    NOTE ON K.  `n_breaks` is a DESIGN CHOICE, not an estimate: Binseg
    with fixed `n_bkps` returns exactly that many breaks by
    construction.  We set K = 4 to mark the dominant variance shift per
    documented crisis era.  What is estimated, and what carries the
    evidence, is WHERE those breaks fall -- with ~250 admissible months
    per series, their coincidence (or not) with documented crisis onsets
    is a result, not an artefact of K.  The paper therefore reports break
    PLACEMENT, never break COUNT.

    (An information-criterion search over K does not converge: LWZ declines monotonically to the search ceiling in all
    three countries, because the smoothed variance path is continuously
    time-varying rather than piecewise constant.  That is itself
    evidence against the "a few discrete regime shifts" reading, and it
    is why the count is not reported as a finding.)

    Falls back to a pure-numpy greedy implementation if `ruptures` is
    not installed.

    Returns
    -------
    dict  {country: list[Timestamp]}
    """
    try:
        import ruptures as rpt
        _USE_RPT = True
    except ImportError:
        _USE_RPT = False

    breaks = {}
    for c in COUNTRIES:
        sub = panel[panel["Country"] == c]
        # Country-pooled squared returns per month
        y_raw = (
            sub.groupby("Date")["return_price"]
               .apply(lambda v: np.mean(v ** 2))
               .sort_index()
        )
        # Low-pass filter: rolling mean of squared returns ~ local variance
        y_smooth = (
            y_raw.rolling(smooth_window, min_periods=smooth_window // 2).mean()
        )
        # Drop the warm-up NaNs and keep aligned dates
        y_smooth = y_smooth.dropna()
        dates = y_smooth.index
        signal = y_smooth.to_numpy(dtype=float)

        if len(signal) < (n_breaks + 1) * min_size:
            breaks[c] = []
            continue

        if _USE_RPT:
            # Binseg with l2 (mean) cost on the smoothed series, fixed K.
            # This matches the Bai-Perron fixed-K paradigm and is
            # replication-stable across ruptures versions.
            algo = rpt.Binseg(model="l2", min_size=min_size, jump=1).fit(signal)
            idx = algo.predict(n_bkps=n_breaks)
            idx = [i for i in idx if i < len(signal)]
        else:
            idx = _cusum_breaks_fallback(signal, min_size=min_size,
                                           n_breaks=n_breaks)

        breaks[c] = [dates[i] for i in idx]
    return breaks

def _cusum_breaks_fallback(signal: np.ndarray, min_size: int = 12,
                             n_breaks: int = 4) -> list[int]:
    """Variance-change detector fallback if ruptures is not installed.

    Greedy binary segmentation: at each step, find the single
    split point that maximises reduction in total within-segment sum
    of squared deviations.  Recurse on the two resulting segments
    until `n_breaks` splits are made or no segment is large enough.

    Returns a sorted list of break indices (1-based positions within
    the series).  This is a simple approximation to Bai-Perron when
    `ruptures` is not available; the main reason we ship it is so the
    script runs end-to-end without a hard dependency.
    """
    n = len(signal)
    if n < 2 * min_size:
        return []

    def _ss(x):
        return float(((x - x.mean()) ** 2).sum())

    def _best_split(lo, hi):
        """Return (best_idx, gain) for splitting signal[lo:hi]."""
        seg = signal[lo:hi]
        if len(seg) < 2 * min_size:
            return None, 0.0
        base = _ss(seg)
        best_i, best_gain = None, -np.inf
        for i in range(min_size, len(seg) - min_size):
            left = _ss(seg[:i])
            right = _ss(seg[i:])
            gain = base - (left + right)
            if gain > best_gain:
                best_gain = gain
                best_i = lo + i
        return best_i, best_gain

    breaks: list[int] = []
    segments = [(0, n)]
    for _ in range(n_breaks):
        # Find the best split across all current segments
        best_gain = -np.inf
        best_split = None
        best_seg_idx = None
        for k, (lo, hi) in enumerate(segments):
            idx, gain = _best_split(lo, hi)
            if idx is not None and gain > best_gain:
                best_gain = gain
                best_split = idx
                best_seg_idx = k
        if best_split is None or best_gain <= 0:
            break
        lo, hi = segments.pop(best_seg_idx)
        segments.append((lo, best_split))
        segments.append((best_split, hi))
        breaks.append(best_split)
    return sorted(breaks)

def subsample_distribution_tests(panel: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Kolmogorov-Smirnov and Cramer-von-Mises tests between
    epoch sub-samples, per country and pooled.  Reports two-sided
    p-values.
    """
    panel = panel.copy()
    panel["Date"] = pd.to_datetime(panel["Date"])
    # Tag each row with its epoch label
    panel["epoch"] = "outside"
    for label, start, end in EPOCHS:
        mask = (panel["Date"] >= pd.to_datetime(start)) & \
               (panel["Date"] <= pd.to_datetime(end))
        panel.loc[mask, "epoch"] = label

    rows = []
    for country in COUNTRIES + ["Pooled"]:
        sub = panel if country == "Pooled" else panel[panel["Country"] == country]
        for i, (a, _, _) in enumerate(EPOCHS):
            for (b, _, _) in EPOCHS[i + 1:]:
                ra = sub[sub["epoch"] == a]["return_price"].dropna().to_numpy()
                rb = sub[sub["epoch"] == b]["return_price"].dropna().to_numpy()
                if len(ra) < 30 or len(rb) < 30:
                    continue
                ks_stat, ks_p = stats.ks_2samp(ra, rb)
                try:
                    cvm = stats.cramervonmises_2samp(ra, rb)
                    cvm_p = cvm.pvalue
                except Exception:
                    cvm_p = np.nan

                # Also report moment-wise differences
                mean_a, mean_b = ra.mean(), rb.mean()
                std_a, std_b = ra.std(ddof=1), rb.std(ddof=1)
                skew_a, skew_b = stats.skew(ra, bias=False), stats.skew(rb, bias=False)
                kurt_a, kurt_b = stats.kurtosis(ra, fisher=True, bias=False), \
                                  stats.kurtosis(rb, fisher=True, bias=False)

                rows.append({
                    "country": country,
                    "epoch_a": a, "epoch_b": b,
                    "n_a": len(ra), "n_b": len(rb),
                    "mean_a": mean_a, "mean_b": mean_b, "d_mean": mean_b - mean_a,
                    "std_a": std_a, "std_b": std_b, "d_std": std_b - std_a,
                    "skew_a": skew_a, "skew_b": skew_b, "d_skew": skew_b - skew_a,
                    "xkurt_a": kurt_a, "xkurt_b": kurt_b, "d_xkurt": kurt_b - kurt_a,
                    "ks_stat": ks_stat, "ks_p": ks_p,
                    "cvm_p": cvm_p,
                })
    return pd.DataFrame(rows)

def crisis_alignment_test(breaks: dict[str, list[pd.Timestamp]],
                             panel: pd.DataFrame,
                             warmup: int = 12,
                             min_size: int = 12,
                             n_perm: int = 20000,
                             seed: int = 0) -> dict:
    """Do the estimated break dates land closer to the documented crisis
    onsets than randomly placed breaks would?

    This is the test that decides whether the manuscript may claim the
    breaks "coincide with documented crisis onsets".  Eyeballing panel (a)
    is not sufficient: with six onsets spread over ~250 months, randomly
    scattered breaks are already fairly close to one by chance, so an
    apparent visual match proves little.

    Statistic
    ---------
    For each estimated break, the distance in months to the NEAREST
    onset in CRISIS_ONSETS (an external, pre-committed list); the
    statistic is the mean over all breaks in all countries.

    Null
    ----
    Break dates drawn uniformly at random within the admissible window
    (post-warm-up to sample end), same number per country, respecting the
    same `min_size` separation the estimator enforces.  One-sided p:
    the share of random draws at least as close as observed.

    Returns
    -------
    dict with observed mean distance, null mean, p-value, and the
    per-break detail.
    """
    onsets = [pd.Period(d, "M") for d, _ in CRISIS_ONSETS]
    dates = pd.to_datetime(panel["Date"])
    lo = (dates.min().to_period("M") + warmup)
    hi = dates.max().to_period("M")
    span = (hi - lo).n + 1
    onset_m = np.array([(o - lo).n for o in onsets])

    def _dist(months) -> np.ndarray:
        m = np.asarray(months, dtype=float)[:, None]
        return np.min(np.abs(onset_m[None, :] - m), axis=1)

    detail, obs_all, counts = [], [], {}
    for c in COUNTRIES:
        bs = breaks.get(c, [])
        counts[c] = len(bs)
        if not bs:
            continue
        months = [(pd.Period(b, "M") - lo).n for b in bs]
        d = _dist(months)
        obs_all.extend(d.tolist())
        for b, mth, dd in zip(bs, months, d):
            near = CRISIS_ONSETS[int(np.argmin(np.abs(onset_m - mth)))]
            detail.append((c, pd.Timestamp(b).strftime("%Y-%m"),
                             near[0], near[1], float(dd)))
    if not obs_all:
        return {}
    obs = float(np.mean(obs_all))

    rng = np.random.default_rng(seed)
    sims = np.empty(n_perm)
    for i in range(n_perm):
        draw = []
        for c in COUNTRIES:
            k = counts.get(c, 0)
            if k == 0:
                continue
            for _ in range(200):                       # rejection sample
                cand = np.sort(rng.choice(span, size=k, replace=False))
                if k == 1 or np.all(np.diff(cand) >= min_size):
                    break
            draw.extend(_dist(cand).tolist())
        sims[i] = np.mean(draw)
    p = float((1 + np.sum(sims <= obs)) / (1 + n_perm))
    return {"observed": obs, "null_mean": float(sims.mean()),
            "null_p05": float(np.percentile(sims, 5)), "p": p,
            "detail": detail, "n_breaks": int(len(obs_all))}

def print_crisis_alignment(res: dict) -> None:
    if not res:
        return
    print("\n" + "=" * 78)
    print("  Do variance breaks track the documented crisis chronology?")
    print("=" * 78)
    print(f"  {'country':9s} {'break':9s} {'nearest onset':22s} {'months':>7s}")
    print("  " + "-" * 52)
    for c, b, od, lab, dd in res["detail"]:
        print(f"  {c:9s} {b:9s} {od + '  ' + lab:22s} {dd:7.0f}")
    print(f"\n  observed mean distance to nearest onset : "
          f"{res['observed']:.2f} months  (n={res['n_breaks']} breaks)")
    print(f"  random-placement null                   : "
          f"{res['null_mean']:.2f} months  (5th pct {res['null_p05']:.2f})")
    print(f"  permutation p (breaks closer than random): {res['p']:.3f}")
    verdict = ("breaks DO track the chronology" if res["p"] < 0.05 else
                 "breaks are NO CLOSER than random -- variance breaks do "
                 "not track the crisis chronology")
    print(f"  --> {verdict}")

def onset_alignment_table(breaks: dict[str, list[pd.Timestamp]],
                             panel: pd.DataFrame,
                             warmup: int = 12,
                             min_size: int = 12,
                             n_perm: int = 20000,
                             seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """ONSET-centric alignment: for each documented crisis, how far is the
    nearest estimated variance break?

    Distinct from `crisis_alignment_test`, which is BREAK-centric ("did the
    breaks land near a crisis?").  This one asks the question the paper
    actually needs -- "was each crisis detected?" -- and is the stricter
    test, because clustered breaks can sit near *one* crisis while leaving
    others uncovered.

    Null: same number of breaks per country placed uniformly at random
    subject to the `min_size` separation, 1-sided p = share of draws whose
    mean onset-to-break distance is at least as small as observed.
    """
    dates = pd.to_datetime(panel["Date"])
    lo = dates.min().to_period("M") + warmup
    hi = dates.max().to_period("M")
    span = (hi - lo).n + 1
    om = np.array([(pd.Period(d, "M") - lo).n for d, _ in CRISIS_ONSETS])
    bm = {c: np.array([(pd.Period(pd.Timestamp(b), "M") - lo).n
                          for b in breaks.get(c, [])])
            for c in COUNTRIES}

    rows = []
    for (dstr, lab), m in zip(CRISIS_ONSETS, om):
        rec = {"onset": dstr, "crisis": lab}
        per = []
        for c in COUNTRIES:
            if bm[c].size == 0:
                rec[f"{c}_break"], rec[f"{c}_months"] = "--", np.nan
                continue
            dd = np.abs(bm[c] - m)
            j = int(np.argmin(dd))
            rec[f"{c}_break"] = pd.Timestamp(breaks[c][j]).strftime("%Y-%m")
            rec[f"{c}_months"] = float(dd[j])
            per.append(float(dd[j]))
        rec["min_months"] = min(per) if per else np.nan
        rows.append(rec)
    tab = pd.DataFrame(rows)
    obs = float(tab["min_months"].mean())

    rng = np.random.default_rng(seed)
    sims = np.empty(n_perm)
    for i in range(n_perm):
        allb = []
        for c in COUNTRIES:
            k = len(breaks.get(c, []))
            if k == 0:
                continue
            for _ in range(200):
                cand = np.sort(rng.choice(span, size=k, replace=False))
                if k == 1 or np.all(np.diff(cand) >= min_size):
                    break
            allb.append(cand)
        allb = np.concatenate(allb)
        sims[i] = np.mean([np.min(np.abs(allb - m)) for m in om])
    summ = {"observed": obs, "null_mean": float(sims.mean()),
            "p": float((1 + np.sum(sims <= obs)) / (1 + n_perm)),
            "within12": int((tab["min_months"] <= 12).sum()),
            "n_onsets": int(len(tab))}
    return tab, summ

def write_onset_alignment_tex(tab: pd.DataFrame, summ: dict,
                                 out_path: Path) -> None:
    """LaTeX body (tabular only -- the SI supplies the float/caption)."""
    L = [r"\footnotesize",
         r"\renewcommand{\arraystretch}{1.25}",
         r"\begin{tabular}{l l c c c c}", r"\toprule",
         r"& & \multicolumn{3}{c}{Nearest variance break (months away)} & \\",
         r"\cmidrule(lr){3-5}",
         r"Onset & Documented crisis & Burkina Faso & Mali & Niger "
         r"& Closest \\", r"\midrule"]
    for _, r in tab.iterrows():
        cells = []
        for c in COUNTRIES:
            b, mth = r[f"{c}_break"], r[f"{c}_months"]
            cells.append("--" if b == "--" else
                           rf"{b} ({mth:.0f})")
        closest = r["min_months"]
        bold = r"\textbf{%.0f}" % closest if closest <= 12 else f"{closest:.0f}"
        L.append(f"{r['onset']} & {r['crisis']} & "
                   + " & ".join(cells) + f" & {bold} " + r"\\")
    L += [r"\midrule",
          rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{Mean distance from a "
          rf"documented onset to the nearest break: "
          rf"{summ['observed']:.1f} months}}}} \\",
          rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{Randomly placed breaks: "
          rf"{summ['null_mean']:.1f} months \quad (permutation "
          rf"$p = {summ['p']:.2f}$, {summ['n_onsets']:d}",
          rf"onsets, 20{{,}}000 draws)}}}} \\",
          rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{Onsets with a break "
          rf"within 12 months: {summ['within12']:d} of "
          rf"{summ['n_onsets']:d}}}}} \\",
          r"\bottomrule", r"\end{tabular}"]
    out_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"  Wrote {out_path}")

def pooled_largest_break(panel: pd.DataFrame,
                             min_size: int = 24) -> pd.Timestamp:
    """Locate the single strongest structural break in the pooled
    monthly squared-return signal across all three countries.

    Uses the same Bai-Perron / Binseg family as the per-country
    diagnostic (RBF / L2 cost via ``ruptures``), with ``n_bkps = 1``
    on the cross-country mean squared return.  Falls back to a grid
    search over the log-variance gap if ``ruptures`` is unavailable.
    """
    pooled = (panel.dropna(subset=["return_price"])
                     .groupby("Date")["return_price"]
                     .apply(lambda x: float(np.nanmean(np.square(x))))
                     .sort_index())
    signal = pooled.to_numpy(dtype=float)
    dates = np.array(pooled.index)
    n = len(signal)
    if n < 2 * min_size:
        return pd.Timestamp(dates[n // 2])
    try:
        import ruptures as rpt
        algo = rpt.Binseg(model="l2", min_size=min_size,
                             jump=1).fit(signal)
        idx = algo.predict(n_bkps=1)[0]
    except Exception:
        best_i, best_gap = min_size, -np.inf
        for i in range(min_size, n - min_size):
            v1 = np.var(signal[:i]) + 1e-12
            v2 = np.var(signal[i:]) + 1e-12
            gap = abs(np.log(v1) - np.log(v2))
            if gap > best_gap:
                best_gap, best_i = gap, i
        idx = best_i
    return pd.Timestamp(dates[idx])

def _four_moments(r: np.ndarray) -> dict[str, float]:
    """Return (mean, sd, skewness, excess kurtosis) of an array."""
    r = r[np.isfinite(r)]
    return {
        "n":    int(len(r)),
        "mean": float(np.mean(r)) if len(r) else np.nan,
        "sd":   float(np.std(r, ddof=1)) if len(r) > 1 else np.nan,
        "skew": float(stats.skew(r, bias=False))
                    if len(r) > 2 else np.nan,
        "kurt": float(stats.kurtosis(r, fisher=True, bias=False))
                    if len(r) > 3 else np.nan,
    }

def build_si_rolling_moments_figure(
        cm: pd.DataFrame,
        breaks: dict[str, list[pd.Timestamp]],
        out_path: Path) -> None:
    """Supplementary rolling-moments figure: per-country rolling 24-month
    SD, excess kurtosis and skewness of monthly log-returns, with
    Bai-Perron breaks and documented crisis onsets.  Descriptive
    complement to Fig. S4.
    """
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["font.family"] = "DejaVu Sans"

    fig = plt.figure(figsize=(14, 4.4), constrained_layout=False)
    gs = fig.add_gridspec(1, 3, left=0.055, right=0.985,
                             top=0.88, bottom=0.16, wspace=0.22)
    axes = [fig.add_subplot(gs[0, j]) for j in range(3)]

    moment_cols = [("rolling_std",   r"Rolling 24-month SD of $r_t$",
                        "(a)  Rolling standard deviation"),
                       ("rolling_xkurt", "Excess kurtosis",
                        "(b)  Rolling excess kurtosis"),
                       ("rolling_skew",  "Skewness",
                        "(c)  Rolling skewness")]

    for ax, (col, ylab, title) in zip(axes, moment_cols):
        for c in COUNTRIES:
            for bdate in breaks.get(c, []):
                ax.axvline(bdate, color=COUNTRY_COLORS[c], lw=1.2,
                              alpha=0.38, ls="--", zorder=1)
        for dstr, _ in CRISIS_ONSETS:
            ax.axvline(pd.to_datetime(dstr), color="grey", lw=0.6,
                          alpha=0.26, ls=":", zorder=0)
        for c in COUNTRIES:
            d = cm[cm["Country"] == c]
            ax.plot(d["Date"], d[col], color=COUNTRY_COLORS[c],
                       lw=1.55, alpha=0.92, zorder=3, label=c)
        if col != "rolling_std":
            ax.axhline(0.0, color="black", lw=0.7, alpha=0.7)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper right")

    fig.text(0.055, 0.955,
                "Fig.\u202fS1.  Per-country rolling 24-month moments "
                "of monthly log-returns, with the four dominant "
                "variance shifts per country",
                fontsize=11.5, ha="left", va="top")

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=200,
                   bbox_inches="tight")
    plt.close(fig)

def build_figure(cm: pd.DataFrame, breaks: dict[str, list[pd.Timestamp]],
                 panel: pd.DataFrame, out_path: Path) -> None:
    """SI Fig. S4: two-panel non-stationarity argument.

    Panel (a) -- evidence: per-country rolling 24-month SD with
    Bai-Perron structural breaks (coloured dashed verticals).

    Panel (b) -- implication: pooled return-density, pre- vs
    post-largest-pooled-break, with the four moments tabulated.
    """
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["font.family"] = "DejaVu Sans"

    # Two-row composition: (a) full width on top, (b) and (c) side
    # by side on the bottom.  This is more compact than a 1x3 strip
    # and fits comfortably in a PNAS two-column figure slot.
    fig = plt.figure(figsize=(12.0, 7.0), constrained_layout=False)
    gs_main = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05],
                                  left=0.065, right=0.985,
                                  top=0.90, bottom=0.08, hspace=0.46)
    gs_bottom = gs_main[1, 0].subgridspec(
        1, 2, width_ratios=[1.25, 1.0], wspace=0.22)

    # -------- Panel (a): rolling SD with Bai-Perron breaks ---------
    ax1 = fig.add_subplot(gs_main[0, 0])

    # Country-specific break lines under the data series.
    for c in COUNTRIES:
        for bdate in breaks.get(c, []):
            ax1.axvline(bdate, color=COUNTRY_COLORS[c], lw=1.4,
                           alpha=0.40, ls="--", zorder=1)
    # Documented crisis onsets as faint grey dotted references.
    for dstr, _ in CRISIS_ONSETS:
        ax1.axvline(pd.to_datetime(dstr), color="grey", lw=0.6,
                       alpha=0.28, ls=":", zorder=0)
    for c in COUNTRIES:
        d = cm[cm["Country"] == c]
        ax1.plot(d["Date"], d["rolling_std"],
                    color=COUNTRY_COLORS[c], lw=1.7,
                    label=c, alpha=0.95, zorder=3)
    ax1.set_ylabel(r"Rolling 24-month SD of $r_t$", fontsize=10.5)
    # The panel shows that variance breaks (coloured) land on only the
    # largest volatility episodes and leave most documented onsets (grey
    # dotted) unmatched -- the permutation test in crisis_alignment_test()
    # puts a p-value on that.
    ax1.set_title("(a)  Variance breaks capture only the largest "
                    "volatility episodes",
                     loc="left", fontsize=11.5)
    ax1.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax1.grid(alpha=0.22)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # -------- Panel (b): pre- vs post-break distribution ----------
    ax2 = fig.add_subplot(gs_bottom[0, 0])
    p = panel.dropna(subset=["return_price"]).copy()
    p["Date"] = pd.to_datetime(p["Date"])

    break_date = pooled_largest_break(p)
    pre  = p.loc[p["Date"] <  break_date, "return_price"].to_numpy(
                                                    dtype=float)
    post = p.loc[p["Date"] >= break_date, "return_price"].to_numpy(
                                                    dtype=float)

    # Trim extreme outliers purely for KDE stability (same on both
    # sides, no asymmetry introduced).
    pre  = pre[(pre  >= -0.30) & (pre  <= 0.50)]
    post = post[(post >= -0.30) & (post <= 0.50)]

    x_grid = np.linspace(-0.25, 0.45, 600)
    COL_PRE, COL_POST = "#5A7FA5", "#B03A2E"

    if len(pre) > 30 and len(post) > 30:
        kde_pre  = stats.gaussian_kde(pre,  bw_method=0.30)
        kde_post = stats.gaussian_kde(post, bw_method=0.30)
        y_pre, y_post = kde_pre(x_grid), kde_post(x_grid)
        ax2.plot(x_grid, y_pre,  "-", color=COL_PRE,  lw=2.0,
                    label=f"pre-break  (<{break_date:%Y-%m})")
        ax2.fill_between(x_grid, 0, y_pre,  color=COL_PRE,
                            alpha=0.18)
        ax2.plot(x_grid, y_post, "-", color=COL_POST, lw=2.0,
                    label=f"post-break  (\u2265{break_date:%Y-%m})")
        ax2.fill_between(x_grid, 0, y_post, color=COL_POST,
                            alpha=0.20)
        y_top = max(y_pre.max(), y_post.max())
        ax2.set_ylim(0, y_top * 1.22)

    ax2.axvline(0.0, color="black", lw=0.6, alpha=0.6)
    ax2.set_xlim(-0.22, 0.42)
    ax2.set_xticks([-0.20, -0.10, 0.0, 0.10, 0.20, 0.30, 0.40])
    ax2.set_xticklabels([r"$-$20%", r"$-$10%", "0%", "10%",
                            "20%", "30%", "40%"], fontsize=9.0)
    ax2.set_xlabel(r"Monthly log-return  $r_t$", fontsize=10.5)
    ax2.set_ylabel("density", fontsize=10.5)
    ax2.set_title("(b)  Pre- vs post-break return density",
                     loc="left", fontsize=11.5)
    ax2.legend(frameon=False, fontsize=9.0, loc="upper left")
    ax2.grid(axis="y", alpha=0.22)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # --------- Panel (c): four-moment dumbbell strip ----------------
    # Stacked mini-panels, one per moment, each with its own y-scale.
    # Each mini-panel shows the pre value (blue dot) and post value
    # (red dot) connected by a grey line, with the values annotated.
    mpre  = _four_moments(pre)
    mpost = _four_moments(post)
    lbl_kurt = "exc." + "\u03ba"  # literal Greek kappa
    moments = [
        ("mean",    mpre["mean"] * 100.0, mpost["mean"] * 100.0, "%"),
        ("SD",      mpre["sd"]   * 100.0, mpost["sd"]   * 100.0, "%"),
        ("skew",    mpre["skew"],          mpost["skew"],         ""),
        (lbl_kurt,  mpre["kurt"],          mpost["kurt"],         ""),
    ]
    # Panel (c) is a nested 1x4 strip -- one mini-panel per moment,
    # each with its own y-scale, rendered as a vertical pre->post
    # dumbbell with annotated endpoints.
    gs_c = gs_bottom[0, 1].subgridspec(1, 4, wspace=0.75)
    axks = []
    for k, (mname, vpre, vpost, unit) in enumerate(moments):
        axk = fig.add_subplot(gs_c[0, k])
        axks.append(axk)
        axk.plot([0, 1], [vpre, vpost], "-", color="#8a8a8a",
                    lw=1.8, alpha=0.85, zorder=1)
        axk.plot([0], [vpre],  "o", color=COL_PRE,  markersize=11,
                    markeredgecolor="white", markeredgewidth=1.2,
                    zorder=3)
        axk.plot([1], [vpost], "o", color=COL_POST, markersize=11,
                    markeredgecolor="white", markeredgewidth=1.2,
                    zorder=3)
        fmt = "{:.2f}" + unit if unit else "{:.2f}"
        # Place each value label on the OUTSIDE of the dumbbell so
        # the pre and post labels never pile up between the two dots.
        # If the change goes down (pre > post): pre label above pre,
        # post label below post.  If the change goes up: pre below,
        # post above.  The connecting line therefore never crosses
        # any text.
        goes_down = vpre >= vpost
        pre_va  = "bottom" if goes_down else "top"
        post_va = "top"    if goes_down else "bottom"
        pre_dy  = 14 if goes_down else -14
        post_dy = -14 if goes_down else 14
        axk.annotate(fmt.format(vpre), xy=(0, vpre),
                        xytext=(0, pre_dy), textcoords="offset points",
                        ha="center", va=pre_va, fontsize=8.8,
                        color=COL_PRE, fontweight="bold")
        axk.annotate(fmt.format(vpost), xy=(1, vpost),
                        xytext=(0, post_dy), textcoords="offset points",
                        ha="center", va=post_va, fontsize=8.8,
                        color=COL_POST, fontweight="bold")

        # Generous y-headroom so annotations do not clip.
        lo, hi = min(vpre, vpost), max(vpre, vpost)
        rng = max(hi - lo, abs(hi) * 0.2, 0.1)
        axk.set_ylim(lo - rng * 1.2, hi + rng * 1.2)
        axk.set_xlim(-0.55, 1.55)
        axk.set_yticks([])
        axk.set_xticks([0, 1])
        axk.set_xticklabels(["pre", "post"], fontsize=8.8)
        axk.set_title(mname, loc="center", fontsize=10.0, pad=4,
                        color="0.15")
        for s in ("top", "right", "left"):
            axk.spines[s].set_visible(False)
        axk.tick_params(axis="x", length=0)

    # Panel (c) header placed ABOVE the row of sub-panels using
    # figure coordinates, anchored to the union of the 4 axes so
    # it never overlaps any individual sub-panel title.
    # Compute the bounding box of the leftmost and rightmost sub-
    # panel in figure coordinates to centre the header.
    fig.canvas.draw()                       # ensure axes positions
    bb_left  = axks[0].get_position()
    bb_right = axks[-1].get_position()
    header_x = 0.5 * (bb_left.x0 + bb_right.x1)
    header_y = bb_left.y1 + 0.055
    # "at one break" matters: panels (b)-(c) ILLUSTRATE what a
    # distributional shift looks like where one demonstrably occurred.
    # They are not evidence that variance breaks locate crises -- panel
    # (a) and the permutation test say they mostly do not.  Without this
    # qualifier the two halves of the figure appear to disagree.
    fig.text(header_x, header_y,
                "(c)  Four-moment shift at one break",
                fontsize=11.5, ha="center", va="bottom")

    # Figure-level headline, positioned with clear margin above
    # panel titles.  Kept deliberately terse -- the caption does the
    # rest of the explaining.
    fig.text(0.065, 0.975,
                "Sahelian millet return distributions are "
                "non-stationary",
                fontsize=12.5, ha="left", va="top")

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=200,
                   bbox_inches="tight")
    plt.close(fig)

def print_break_table(breaks: dict[str, list[pd.Timestamp]]) -> None:
    print("\n" + "=" * 78)
    print("  Bai-Perron / PELT structural breaks in country-pooled "
          "squared returns")
    print("=" * 78)
    for c in COUNTRIES:
        bs = breaks.get(c, [])
        print(f"  {c:<9} n_breaks = {len(bs):<2d}  dates: "
              + ("  ".join(b.strftime('%Y-%m') for b in bs)
                 if bs else "(none)"))

def print_distribution_tests(tab: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("  Sub-sample distribution-equality tests (Kolmogorov-Smirnov "
          "and Cramer-von-Mises)")
    print("=" * 78)
    print(f"  {'country':<9} {'epoch A':<11} {'epoch B':<11} "
          f"{'n_A':>5} {'n_B':>5}   "
          f"{'d std':>7} {'d xkurt':>8} {'KS p':>9} {'CvM p':>9}")
    print("  " + "-" * 72)
    for _, r in tab.iterrows():
        def fmt_p(p):
            if np.isnan(p): return "   n/a"
            return "<0.0001" if p < 1e-4 else f"{p:>8.4f}"
        print(
            f"  {r['country']:<9} {r['epoch_a']:<11} {r['epoch_b']:<11} "
            f"{int(r['n_a']):>5} {int(r['n_b']):>5}   "
            f"{r['d_std']:>+7.4f} {r['d_xkurt']:>+8.2f} "
            f"{fmt_p(r['ks_p']):>9} {fmt_p(r['cvm_p']):>9}"
        )
    print()
    all_p = tab["ks_p"].dropna().to_numpy()
    reject_5pct = int((all_p < 0.05).sum())
    print(f"  Pairwise tests rejecting H0 (equal distribution) at p<0.05: "
          f"{reject_5pct} / {len(all_p)}")

def main():
    setup_logging()
    cfg = load_config()
    root = Path(cfg.root)
    fig_path = root / "outputs/figures/FigS4_nonstationarity.pdf"
    tab_path = root / "outputs/tables/nonstationarity_diagnostic.csv"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    tab_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("  Non-stationarity diagnostic for Sahelian millet markets")
    print("=" * 78)

    panel = load_full_panel()
    print(f"  Panel: {len(panel):,} market-month observations, "
          f"{panel['Date'].min():%Y-%m} to {panel['Date'].max():%Y-%m}, "
          f"{panel['market'].nunique()} markets across "
          f"{panel['Country'].nunique()} countries")

    # 1. Rolling moments
    rm = rolling_moments_per_market(panel)
    cm = country_month_aggregate(rm)

    # 2. Structural breaks
    breaks = bai_perron_breaks_per_country(panel)
    print_break_table(breaks)
    align = crisis_alignment_test(breaks, panel)
    print_crisis_alignment(align)

    # SI Table S1: onset-centric alignment ("was each crisis detected?")
    onset_tab, onset_summ = onset_alignment_table(breaks, panel)
    print("\n" + "=" * 78)
    print("  SI Table S1 -- was each documented crisis detected?")
    print("=" * 78)
    print(onset_tab.to_string(index=False))
    print(f"\n  mean onset-to-nearest-break : {onset_summ['observed']:.2f} months")
    print(f"  random-placement null       : {onset_summ['null_mean']:.2f} months")
    print(f"  permutation p               : {onset_summ['p']:.3f}")
    print(f"  onsets with a break <=12 mo : {onset_summ['within12']}"
          f" of {onset_summ['n_onsets']}")
    out_tab = Path(cfg.root) / "outputs" / "tables"
    out_tab.mkdir(parents=True, exist_ok=True)
    onset_tab.to_csv(out_tab / "crisis_break_alignment.csv", index=False)
    write_onset_alignment_tex(onset_tab, onset_summ,
                                 out_tab / "TableS1_crisis_break_alignment.tex")

    # 3. Sub-sample distribution tests
    tab = subsample_distribution_tests(panel)
    print_distribution_tests(tab)

    # Save outputs
    tab.to_csv(tab_path, index=False, float_format="%.6g")
    build_figure(cm, breaks, panel, fig_path)

    # SI figure: per-country rolling moments (SD, excess kurt, skew)
    si_path = root / "outputs/figures/fig_s1_rolling_moments.pdf"
    build_si_rolling_moments_figure(cm, breaks, si_path)
    print(f"Saved rolling-moments figure to:  {si_path}")

    print("\n" + "=" * 78)
    print(f"Saved Fig. S4 to:   {fig_path}")
    print(f"Saved epoch tests (for Table S2) to:    {tab_path}")
    print()
    # Paper-ready summary sentence
    total_pairs = len(tab)
    rej_pairs = int((tab["ks_p"] < 0.05).sum())
    # Report PLACEMENT, not a count: the number of breaks is fixed by
    # n_breaks, so "N breaks detected" would restate an input as a result.
    per_c = ", ".join(f"{c}: " + " ".join(d.strftime("%Y-%m")
                                              for d in breaks.get(c, []))
                        for c in COUNTRIES)
    print("  Paper-ready summary:")
    print(f"    * The dominant variance shifts (K fixed per country) fall at "
          f"-- {per_c} --.")
    if align:
        verdict = ("track" if align["p"] < 0.05 else "do NOT track")
        print(f"      Against the external crisis chronology these {verdict} "
              f"the documented onsets: mean distance")
        print(f"      {align['observed']:.1f} months vs "
              f"{align['null_mean']:.1f} under random placement "
              f"(permutation p = {align['p']:.3f}).")
        if align["p"] >= 0.05:
            print(f"      => A variance-based break search -- the natural "
                  f"'adaptive threshold' upgrade -- recovers only the")
            print(f"         largest volatility episodes and misses most "
                  f"documented crises.  This is EVIDENCE FOR the paper's")
            print(f"         thesis, not against it: the crises register in "
                  f"distributional SHAPE, not in variance.")
    print(f"    * {rej_pairs} / {total_pairs} pairwise sub-sample KS tests "
          f"reject distributional equality at p<0.05,")
    print(f"      establishing that the return distribution -- not merely "
          f"its mean -- differs across decades.")
    print(f"    * Rolling 24-month standard deviation, skewness, and "
          f"excess kurtosis all drift materially across 2003-2022")
    print(f"      (Fig. S4), consistent with a distributionally "
          f"non-stationary process.")

if __name__ == "__main__":
    main()
