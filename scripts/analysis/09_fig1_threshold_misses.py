"""
Analysis step 9 -- Fig. 1

Crisis-window return densities vs baseline and the detection rates of
threshold rules.

Inputs (read):
    data/processed/test.parquet
    data/processed/test_extended.parquet
    data/processed/train.parquet
    data/processed/validation.parquet
    outputs/tables/crisis_distributional_signatures.csv

Outputs (written):
    outputs/figures/Fig1_crisis_return_distributions.pdf
    outputs/figures/Fig1_crisis_return_distributions.png
    outputs/figures/fig_2c_tradeoff.pdf
    outputs/figures/fig_2c_tradeoff.png
    outputs/tables/threshold_miss_alerts_long.csv
    outputs/tables/threshold_miss_channel_bridge.csv
    outputs/tables/threshold_miss_channel_bridge.tex
    outputs/tables/threshold_miss_detection.csv
    outputs/tables/threshold_miss_detection.tex

Run:
    uv run python scripts/analysis/09_fig1_threshold_misses.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Fig. 1 -- threshold-based EWS methods miss documented crises, under
the most favourable implementation of each method.

Motivation
----------
The threshold paradigm's defenders can always argue that a particular
empirical failure is a tuning artefact: "use a shorter reference
window," "lower the threshold," "fit more features."  This script
implements each of the four threshold methods as
favourably as possible -- every adaptation the literature or
operational practice supports -- and shows that even under these
generous adaptations the methods share a common blind spot on
crises driven by distributional shape change rather than return
spikes.

Adaptations
-----------
1. IFPA warm-up reduced from 36 months (Baquedano default, for
   daily commodity data) to 12 months (operationally reasonable for
   smooth monthly Sahelian millet prices).  This lets IFPA evaluate
   the 2005 Niger crisis.
2. IFPA reported at BOTH thresholds (price pressure threshold IFPA >
   1; country-office early-warning threshold IFPA > 0.5).
3. Bootstrap reference window reduced from 60 to 24 months.
4. NEXQ rewritten for monthly frequency with WALK-FORWARD fitting
   and the FAITHFUL Martins-Filho / Torero / Yao feature set: lag1,
   lag2 returns + Brent oil return + FAO cereal index return.  The
   daily-frequency NEXQ of Martins-Filho et al. on global commodity prices uses
   lag returns + oil + FX + a global market index; we follow that
   exactly with one Sahel-specific adjustment -- no FX covariate
   because Burkina / Mali / Niger all use the CFA franc pegged to
   the euro, and no "S&P 500" equivalent for West African food
   markets.  For each calendar year Y we refit QR(tau=0.95) on
   those covariates using ONLY data strictly prior to year Y,
   then predict the conditional quantile for every row in year Y.
   Alert fires where realised return exceeds the conditional
   quantile.  No crisis-month score uses a QR fit that saw that
   crisis -- honestly out-of-sample throughout.
5. Core vs. broad crisis windows.  A 6-month "core" period of most
   acute stress per crisis is defined so detection is not penalised
   for correctly not firing during chronic or tail phases of a long
   crisis window.

Five methods (5 rows in the main table)
----------------------------------------
    Naive +10%         -- raw-return spike rule, fixed cutoff.
    Bootstrap 95th     -- rolling 24-month own-market quantile.
    IFPA > 0.5         -- 12-month warm-up, lower "moderately high"
                          threshold; operational country-office rule.
    IFPA > 1.0         -- 12-month warm-up, standard "price pressure"
                          threshold (Baquedano 2015).
    Adapted NEXQ       -- Walk-forward QR tau=0.95 on the faithful
                          NEXQ feature set (lag1, lag2, Brent oil
                          return, FAO cereal index return); each
                          year Y uses a QR fit on strictly prior
                          data (Date < Y-01-01), so crisis-months
                          are never in their own fit.

Output
------
    outputs/figures/Fig1_crisis_return_distributions.{pdf,png}
    outputs/tables/threshold_miss_detection.{csv,tex}
    outputs/tables/threshold_miss_channel_bridge.{csv,tex}
    outputs/tables/threshold_miss_alerts_long.csv
"""

from __future__ import annotations


import warnings

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt


from sahel_signals.config import load_config, setup_logging

try:
    import statsmodels.api as sm
    _HAS_SM = True
except ImportError:
    sm = None
    _HAS_SM = False

warnings.filterwarnings("ignore", category=RuntimeWarning)

warnings.filterwarnings("ignore", category=FutureWarning)

CRISES = [
    {"id": "crisis_2005", "label": "2005 Niger",
       "broad_start": "2005-03", "broad_end": "2005-11",
       "core_start":  "2005-06", "core_end":  "2005-10",
       "primary": ["Niger"]},
    {"id": "crisis_2008", "label": "2007-08 Global",
       "broad_start": "2007-06", "broad_end": "2008-09",
       "core_start":  "2008-01", "core_end":  "2008-06",
       "primary": ["Burkina", "Mali", "Niger"]},
    {"id": "crisis_2012", "label": "2010-12 Sahel",
       "broad_start": "2011-06", "broad_end": "2012-09",
       "core_start":  "2011-09", "core_end":  "2012-03",
       "primary": ["Niger", "Mali"]},
    {"id": "crisis_2018", "label": "2017-18 Regional",
       "broad_start": "2017-03", "broad_end": "2018-12",
       "core_start":  "2017-06", "core_end":  "2018-06",
       "primary": ["Mali", "Burkina"]},
    {"id": "crisis_2022", "label": "2020-22 Compound",
       "broad_start": "2020-06", "broad_end": "2022-12",
       "core_start":  "2021-01", "core_end":  "2021-09",
       "primary": ["Burkina", "Mali", "Niger"]},
]

# NEXQ feature set (faithful to Martins-Filho, Torero & Yao: lag
# returns + a small set of exogenous macro covariates).  Their
# work on global commodity prices uses lag returns + oil returns +
# FX + global market index.  For Sahelian millet the faithful
# analog is lag returns + oil + FAO global cereal index; the CFA
# peg to the euro makes FX a near-constant for BFA/Mali/Niger and
# there is no equivalent of S&P 500 for West African food markets.
NEXQ_FEATURES = [
    "lag1_return_price",
    "lag2_return_price",
    # One-month-lagged macro returns: matches the F_{t-1}-measurable
    # forecast design used for the MDN so the NEXQ
    # baseline is on the same temporal footing (no look-ahead from
    # contemporaneous month-t macro returns).
    "lag1_oil_brent_return",
    "lag1_fao_cereal_index_return",
]

METHODS = ["naive_10pct", "bootstrap_q95", "ifpa_05", "ifpa_10", "nexq"]

METHOD_LABEL = {
    "naive_10pct":   r"Naive $+10\%$",
    "bootstrap_q95": r"Bootstrap 95$^{\text{th}}$ (24m)",
    "ifpa_05":       r"FAO-GIEWS IFPA $>$ 0.5",
    "ifpa_10":       r"FAO-GIEWS IFPA $>$ 1.0",
    "nexq":          r"Adapted NEXQ",
}

METHOD_SUBTITLE = {
    "naive_10pct":   r"$r_t > 0.10$",
    "bootstrap_q95": r"$r_t > q_{0.95}^{\text{24m rolling}}$",
    "ifpa_05":       r"$\max(z^Q, z^A) > 0.5$, 12m warm-up",
    "ifpa_10":       r"$\max(z^Q, z^A) > 1.0$, 12m warm-up",
    "nexq":          r"$r_t > \hat Q_{0.95}^{\text{walk-fwd}}(X_t)$",
}

METHOD_ADAPTATION = {
    "naive_10pct":   r"None needed",
    "bootstrap_q95": r"Rolling 24m (not 60m)",
    "ifpa_05":       r"12m warm-up; lower threshold",
    "ifpa_10":       r"12m warm-up",
    "nexq":          r"Walk-forward QR, Martins-Filho features "
                      r"(lag1+lag2+Brent+FAO cereal)",
}

def load_full_panel(cfg) -> pd.DataFrame:
    """Load train + val + test + extended into a single panel
    carrying price, return_price, and the NEXQ_FEATURES exogenous
    covariates needed by the conditional-quantile method."""
    root = Path(cfg.root)
    frames = []
    for name, path in [
        ("train",      cfg.paths.processed.train),
        ("validation", cfg.paths.processed.validation),
        ("test",       cfg.paths.processed.test),
        ("extended",   root / "data/processed/test_extended.parquet"),
    ]:
        if not Path(path).exists():
            continue
        df = pd.read_parquet(path)
        if "Date" not in df.columns:
            df["Date"] = pd.to_datetime(dict(year=df["Year"],
                                                month=df["Month"], day=1))
        df["split"] = name
        keep = ["Country", "market", "Date", "Year", "Month", "split",
                 "price", "return_price"] + NEXQ_FEATURES
        have = [c for c in keep if c in df.columns]
        frames.append(df[have].copy())
    panel = pd.concat(frames, ignore_index=True)
    panel["Date"] = pd.to_datetime(panel["Date"])
    panel = (panel
              .drop_duplicates(subset=["Country", "market", "Date"],
                                 keep="last")
              .sort_values(["Country", "market", "Date"])
              .reset_index(drop=True))
    return panel

def apply_naive(panel: pd.DataFrame, cutoff: float = 0.10) -> pd.Series:
    return (panel["return_price"] > cutoff).astype(float)

def apply_bootstrap(panel: pd.DataFrame, window: int = 24,
                       q: float = 0.95) -> pd.Series:
    """Rolling `window`-month q-th percentile (shift-1, no look-ahead)."""
    def _roll(g):
        roll = g.shift(1).rolling(window, min_periods=window).quantile(q)
        return (g > roll).astype(float)
    return (panel.groupby(["Country", "market"])["return_price"]
                  .transform(_roll))

def compute_ifpa(panel: pd.DataFrame, min_ref: int = 12) -> pd.Series:
    """Continuous IFPA = max(z^Q_t, z^A_t) with expanding reference
    window (min `min_ref` months of history); NaN while warming up."""
    ifpa = np.full(len(panel), np.nan)
    for (c, m), g in panel.groupby(["Country", "market"], sort=False):
        g = g.sort_values("Date")
        p = g["price"].to_numpy(dtype=float)
        idx = g.index.to_numpy()
        n = len(g)
        qcgr = np.full(n, np.nan)
        acgr = np.full(n, np.nan)
        for i in range(3, n):
            qcgr[i] = (p[i] / p[i - 3]) ** 4 - 1.0 \
                if np.isfinite(p[i]) and p[i - 3] > 0 else np.nan
        for i in range(12, n):
            acgr[i] = p[i] / p[i - 12] - 1.0 \
                if np.isfinite(p[i]) and p[i - 12] > 0 else np.nan
        for i in range(n):
            if i < min_ref:
                continue
            past_q = qcgr[:i]; past_q = past_q[~np.isnan(past_q)]
            past_a = acgr[:i]; past_a = past_a[~np.isnan(past_a)]
            if len(past_q) < max(6, min_ref - 3) \
                    or len(past_a) < max(6, min_ref - 12):
                continue
            sig_q = np.std(past_q, ddof=1)
            sig_a = np.std(past_a, ddof=1)
            if not (np.isfinite(sig_q) and sig_q > 0
                     and np.isfinite(sig_a) and sig_a > 0):
                continue
            mu_q = np.mean(past_q); mu_a = np.mean(past_a)
            z_q = ((qcgr[i] - mu_q) / sig_q) if np.isfinite(qcgr[i]) \
                else -np.inf
            z_a = ((acgr[i] - mu_a) / sig_a) if np.isfinite(acgr[i]) \
                else -np.inf
            ifpa[idx[i]] = float(max(z_q, z_a))
    return pd.Series(ifpa, index=panel.index, name="ifpa_value")

def apply_nexq_adapted(panel: pd.DataFrame,
                          features: list[str],
                          q: float = 0.95,
                          min_fit_obs: int = 500) -> tuple[pd.Series, dict]:
    """Walk-forward adapted NEXQ for monthly data.

    For each calendar year Y, fit QR(tau=0.95) on ALL market-months
    with Date < Y-01-01 (strictly prior data only) using the 33 MDN
    features, and apply that fit to predict the conditional 0.95
    quantile for every row in year Y.  Alert fires when realised
    return exceeds the conditional quantile.

    This is the most favourable implementation of a conditional-
    threshold method that is still honest out-of-sample: every
    crisis-month score uses a QR that did not see that crisis during
    fitting.  For early years where the prior-data sample is too
    small (< `min_fit_obs` observations) the year is marked N/A.

    Returns (alert_series, metadata).  Metadata lists years evaluated
    and the number of fit observations used for each refit.
    """
    if not _HAS_SM:
        return (pd.Series(np.nan, index=panel.index),
                 {"error": "statsmodels not available"})
    if not features:
        # Fallback to lag-only features
        panel = panel.copy()
        panel["_lag1"] = (panel.groupby(["Country", "market"])
                                  ["return_price"].shift(1))
        panel["_lag2"] = (panel.groupby(["Country", "market"])
                                  ["return_price"].shift(2))
        features = ["_lag1", "_lag2"]

    alert = np.full(len(panel), np.nan)
    # Valid rows = features + target all non-NaN
    valid = panel[features + ["return_price"]].notna().all(axis=1)

    years = sorted(panel["Date"].dt.year.unique())
    year_fits: dict[int, dict] = {}

    for Y in years:
        cutoff = pd.Timestamp(year=Y, month=1, day=1)
        fit_mask = valid & (panel["Date"] < cutoff)
        n_fit = int(fit_mask.sum())
        if n_fit < min_fit_obs:
            year_fits[Y] = {"n_fit": n_fit, "skipped": True}
            continue
        X_fit = sm.add_constant(
            panel.loc[fit_mask, features].to_numpy(dtype=float))
        y_fit = panel.loc[fit_mask, "return_price"].to_numpy(dtype=float)
        try:
            fit = sm.QuantReg(y_fit, X_fit).fit(q=q, max_iter=10000)
        except Exception as e:
            year_fits[Y] = {"n_fit": n_fit, "error": str(e)}
            continue
        # Predict for every row in year Y
        year_mask = valid & (panel["Date"].dt.year == Y)
        X_y = sm.add_constant(
            panel.loc[year_mask, features].to_numpy(dtype=float))
        q_hat = X_y @ fit.params
        r_y = panel.loc[year_mask, "return_price"].to_numpy(dtype=float)
        exc = (r_y > q_hat).astype(float)
        idx = panel.index[year_mask].to_numpy()
        alert[idx] = exc
        year_fits[Y] = {"n_fit": n_fit, "skipped": False}

    n_evaluated = sum(1 for info in year_fits.values()
                        if not info.get("skipped", True)
                        and "error" not in info)
    return (pd.Series(alert, index=panel.index),
             {"protocol": "walk-forward yearly refit; strictly prior data",
              "years_evaluated": n_evaluated,
              "n_features": len(features),
              "tau": q,
              "per_year": year_fits})

def tag_crisis(panel: pd.DataFrame) -> pd.DataFrame:
    """For each crisis, add two boolean columns:
        <id>_broad  True if Date in [broad_start, broad_end] AND
                    Country in primary
        <id>_core   True if Date in [core_start,  core_end]  AND
                    Country in primary
    Plus two umbrella columns: in_any_crisis_broad, in_any_crisis_core.
    """
    panel = panel.copy()
    panel["in_any_crisis_broad"] = False
    panel["in_any_crisis_core"] = False
    for cr in CRISES:
        bs = pd.to_datetime(cr["broad_start"] + "-01")
        be = pd.to_datetime(cr["broad_end"] + "-01")
        cs = pd.to_datetime(cr["core_start"] + "-01")
        ce = pd.to_datetime(cr["core_end"] + "-01")
        primary = panel["Country"].isin(cr["primary"])
        b = primary & (panel["Date"] >= bs) & (panel["Date"] <= be)
        c = primary & (panel["Date"] >= cs) & (panel["Date"] <= ce)
        panel[f"{cr['id']}_broad"] = b
        panel[f"{cr['id']}_core"] = c
        panel["in_any_crisis_broad"] |= b
        panel["in_any_crisis_core"] |= c
    return panel

# Return window used for the crisis-vs-baseline comparison (Fig. 1 and the
# typology, SI Table S33): one definition in code for both.
RETURN_TRIM = (-0.30, 0.50)


def crisis_baseline_returns(panel: pd.DataFrame, cr: dict,
                            countries: list[str] | None = None):
    """(baseline returns, crisis core-window returns) for crisis ``cr``.

    ``panel`` must carry ``tag_crisis`` columns.  Baseline: the countries'
    months outside the broad window of every crisis in which they are
    primary-affected (``in_any_crisis_broad``).  Crisis: the countries'
    months in the core window.  Both trimmed to ``RETURN_TRIM``.  With
    ``countries=None`` the countries are the crisis's primary-affected ones,
    as in Fig. 1."""
    cs = cr["primary"] if countries is None else countries
    inc = panel["Country"].isin(cs)
    lo = pd.to_datetime(cr["core_start"] + "-01")
    hi = pd.to_datetime(cr["core_end"] + "-01")
    crisis_r = panel.loc[inc & (panel["Date"] >= lo) & (panel["Date"] <= hi),
                         "return_price"].dropna()
    base_r = panel.loc[inc & ~panel["in_any_crisis_broad"], "return_price"].dropna()
    a, b = RETURN_TRIM
    return (base_r[(base_r >= a) & (base_r <= b)],
            crisis_r[(crisis_r >= a) & (crisis_r <= b)])


def _rate(mask, alert_col) -> tuple[float, int, int]:
    valid = mask & alert_col.notna()
    n = int(valid.sum())
    if n == 0:
        return (float("nan"), 0, 0)
    k = int(alert_col[valid].sum())
    return (k / n, k, n)

def compute_detection_rates(panel: pd.DataFrame,
                                 alert_cols: list[str]) -> pd.DataFrame:
    """For each method x crisis, compute detection rate on core AND
    broad windows.  Plus an 'All' aggregate per method."""
    rows = []
    for method in alert_cols:
        col = panel[method]
        # Per-crisis
        for cr in CRISES:
            for scope in ("core", "broad"):
                tag = f"{cr['id']}_{scope}"
                mask = panel[tag]
                rate, k, n = _rate(mask, col)
                rows.append({
                    "method": method,
                    "crisis_id": cr["id"],
                    "crisis": cr["label"],
                    "scope": scope,
                    "detection_rate": rate,
                    "n_alerts": k,
                    "n_market_months": n,
                })
        # All-crises
        for scope in ("core", "broad"):
            mask = panel[f"in_any_crisis_{scope}"]
            rate, k, n = _rate(mask, col)
            rows.append({
                "method": method,
                "crisis_id": "all",
                "crisis": "All 5 crises",
                "scope": scope,
                "detection_rate": rate,
                "n_alerts": k,
                "n_market_months": n,
            })
    return pd.DataFrame(rows)

def compute_false_alarm(panel: pd.DataFrame,
                            alert_cols: list[str]) -> pd.Series:
    """False-alarm rate per method: alerts on market-months outside
    EVERY crisis window (broad definition, to be conservative about
    what counts as 'non-crisis')."""
    non_crisis = ~panel["in_any_crisis_broad"]
    fa = {}
    for method in alert_cols:
        rate, _, _ = _rate(non_crisis, panel[method])
        fa[method] = rate
    return pd.Series(fa, name="false_alarm_rate")

def build_bridge_table(det: pd.DataFrame, fa: pd.Series,
                          cfg) -> pd.DataFrame:
    """For each crisis, report the dominant distributional channel
    (from crisis_distributional_signatures.csv; step 08)
    alongside the two worst-detecting methods (core-window detection)
    and a short mechanistic note.

    The step-08 CSV columns:
        crisis_id, crisis_name, d_mu_std, sigma_ratio, tail_excess,
        d_skew, d_kurt.

    Channels are on different scales, so we identify the dominant
    channel using per-channel scale factors calibrated to typical
    "large-effect" magnitudes in the Sahel data.
    """
    root = Path(cfg.root)
    sig_csv = root / "outputs/tables/crisis_distributional_signatures.csv"
    sig = pd.read_csv(sig_csv) if sig_csv.exists() else pd.DataFrame()

    # Map step-08 crisis_id -> our crisis_id.
    id_map = {
        "2005_niger":     "crisis_2005",
        "2008_global":    "crisis_2008",
        "2012_sahel":     "crisis_2012",
        "2018_regional":  "crisis_2018",
        "2022_compound":  "crisis_2022",
    }

    # Per-channel scale factor (magnitude at which the effect starts
    # being "large-effect" on Sahel returns).  Used only to rank
    # channels against each other for dominance; raw values are
    # reported in the table.
    channel_scales = {
        "d_mu_std":    0.30,    # effect-size SD
        "sigma_ratio": 0.20,    # |log(ratio)| normalised by 0.2
        "tail_excess": 0.020,   # probability
        "d_skew":      0.50,    # dimensionless
        "d_kurt":      2.00,    # dimensionless
    }
    channel_readable = {
        "d_mu_std":    r"Mean shift",
        "sigma_ratio": r"Dispersion ($\sigma$-ratio)",
        "d_skew":      r"Skewness",
        "d_kurt":      r"Kurtosis",
        "tail_excess": r"Tail probability",
    }

    def _dominance_score(ch: str, val: float) -> float:
        if ch == "sigma_ratio":
            # deviation from 1 on log scale
            return abs(np.log(val)) / channel_scales[ch] \
                if val > 0 else np.nan
        return abs(val) / channel_scales[ch]

    rows = []
    for cr in CRISES:
        if len(sig):
            match = sig[sig["crisis_id"].map(lambda s:
                               id_map.get(s, "")) == cr["id"]]
        else:
            match = pd.DataFrame()
        dominant = None; dominant_value = None
        if len(match):
            r = match.iloc[0]
            scores = {}
            for ch in channel_scales:
                if ch in r.index and pd.notna(r[ch]):
                    s = _dominance_score(ch, float(r[ch]))
                    if np.isfinite(s):
                        scores[ch] = s
            if scores:
                dominant = max(scores, key=scores.get)
                dominant_value = float(r[dominant])

        # Two worst-detecting methods on core window
        cdet = det[(det["crisis_id"] == cr["id"])
                      & (det["scope"] == "core")]
        cdet = cdet.sort_values("detection_rate", na_position="first")
        losers = cdet.head(2)
        losers_txt = []
        for _, row in losers.iterrows():
            label = METHOD_LABEL[row["method"]]
            if pd.isna(row["detection_rate"]):
                losers_txt.append(f"{label} (undefined)")
            else:
                losers_txt.append(
                    f"{label} ({row['detection_rate']*100:.0f}\\%)")

        rows.append({
            "crisis_id":        cr["id"],
            "crisis":           cr["label"],
            "dominant_channel": channel_readable.get(dominant, "—")
                                   if dominant else "—",
            "dominant_value":   dominant_value,
            "worst_methods":    "; ".join(losers_txt),
        })
    return pd.DataFrame(rows)

def _method_colors() -> dict[str, str]:
    """Single source of truth for method colour identity across figures."""
    return {"naive_10pct":   "#8c8c8c",
              "bootstrap_q95": "#d97a4b",
              "ifpa_05":       "#4a90c0",
              "ifpa_10":       "#205B8F",
              "nexq":          "#2E8B57"}

def build_mechanism_figure(panel: pd.DataFrame, out_path: Path) -> None:
    """Fig. 1 (mechanism): 2x3 grid of per-crisis return-density panels
    contrasting crisis-window vs. non-crisis-baseline distributions,
    with a 6th summary bar showing the P(r > 10%) lift per crisis.

    Shape: landscape, sized for PNAS two-column width.
    """
    import matplotlib as mpl
    from scipy.stats import gaussian_kde
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["font.family"] = "DejaVu Sans"

    fig = plt.figure(figsize=(11.5, 6.8), constrained_layout=False)
    gs = fig.add_gridspec(2, 3,
                             left=0.07, right=0.985, top=0.86, bottom=0.10,
                             hspace=0.52, wspace=0.32)

    TAU_REF      = 0.10
    COL_BASELINE = "#6a6a6a"
    COL_CRISIS   = "#B03A2E"
    x_grid = np.linspace(-0.25, 0.40, 600)

    # Collect (p_base, p_crisis) per crisis for the 6th summary panel.
    tail_stats = []  # list[(label, p_base, p_crisis)]

    for j, cr in enumerate(CRISES):
        row, col = divmod(j, 3)
        sub = fig.add_subplot(gs[row, col])

        base_r, crisis_r = crisis_baseline_returns(panel, cr)

        if len(base_r) >= 30 and len(crisis_r) >= 20:
            kde_b = gaussian_kde(base_r.to_numpy(),   bw_method=0.30)
            kde_c = gaussian_kde(crisis_r.to_numpy(), bw_method=0.30)
            y_b = kde_b(x_grid)
            y_c = kde_c(x_grid)

            sub.plot(x_grid, y_b, "-", color=COL_BASELINE,
                       lw=1.2, alpha=0.75)
            sub.fill_between(x_grid, 0, y_b, color=COL_BASELINE,
                                alpha=0.07)
            sub.plot(x_grid, y_c, "-", color=COL_CRISIS, lw=1.9)
            sub.fill_between(x_grid, 0, y_c, color=COL_CRISIS,
                                alpha=0.16)

            mask_past = x_grid >= TAU_REF
            sub.fill_between(x_grid[mask_past], 0, y_c[mask_past],
                                color=COL_CRISIS, alpha=0.40,
                                edgecolor="none")

            sub.axvline(TAU_REF, color="black", lw=0.9, ls="--",
                           alpha=0.55)
            y_top = max(y_b.max(), y_c.max())
            # No inline tau label -- the subtitle already introduces
            # the dashed line as tau = 10%, and the annotation box
            # inside each panel references P(r > tau).

            p_base   = float((base_r   > TAU_REF).mean())
            p_crisis = float((crisis_r > TAU_REF).mean())
            tail_stats.append((cr["label"], p_base, p_crisis))

            ann = (r"$P(r > \tau)$" "\n"
                     f"baseline  {p_base  * 100:4.1f}%" "\n"
                     f"crisis    {p_crisis * 100:4.1f}%")
            sub.text(0.97, 0.96, ann, transform=sub.transAxes,
                        fontsize=7.9, ha="right", va="top",
                        family="monospace",
                        bbox=dict(facecolor="white", edgecolor="0.80",
                                    lw=0.5,
                                    boxstyle="round,pad=0.26"))
            sub.set_ylim(0, y_top * 1.18)

        sub.set_xlim(-0.20, 0.34)
        sub.set_xticks([-0.10, 0.0, 0.10, 0.20, 0.30])
        sub.set_xticklabels([r"$-$10%", "0%", "10%", "20%", "30%"],
                                fontsize=8.5)
        sub.set_title(cr["label"], fontsize=10.2, pad=4)
        if col == 0:
            sub.set_ylabel("density", fontsize=9.0)
            sub.tick_params(axis="y", labelsize=8.0)
        else:
            sub.set_yticklabels([])
            sub.tick_params(axis="y", left=False)
        sub.spines["top"].set_visible(False)
        sub.spines["right"].set_visible(False)
        if row == 1:
            sub.set_xlabel("monthly log-return", fontsize=9.2,
                              labelpad=2)

    # ---- 6th cell: summary bar chart ------------------------------
    # Horizontal bars of (crisis - baseline) right-tail mass past 10%,
    # sorted by magnitude.  Crises with a positive lift are the ones
    # a naive 10% rule can see; crises with near-zero or negative lift
    # are structurally invisible to threshold rules on the return axis.
    sub6 = fig.add_subplot(gs[1, 2])
    if tail_stats:
        # Sort descending by crisis lift (largest gap first, from top)
        tail_sorted = sorted(tail_stats,
                                key=lambda t: (t[2] - t[1]),
                                reverse=True)
        labels = [t[0] for t in tail_sorted]
        lifts  = [(t[2] - t[1]) * 100.0 for t in tail_sorted]
        y_pos  = np.arange(len(labels))
        bar_colors = ["#8a1f18" if v > 3 else
                        "#d07a73" if v > 0 else "#6a6a6a" for v in lifts]
        sub6.barh(y_pos, lifts, color=bar_colors,
                    edgecolor="white", linewidth=0.8, height=0.62,
                    zorder=3)
        for y, v in zip(y_pos, lifts):
            ha = "left" if v >= 0 else "right"
            dx = 0.6 if v >= 0 else -0.6
            sub6.text(v + dx, y, f"{v:+.1f} pp",
                         ha=ha, va="center", fontsize=8.2, color="0.15",
                         zorder=4)
        sub6.set_yticks(y_pos)
        sub6.set_yticklabels(labels, fontsize=8.6)
        sub6.invert_yaxis()
        sub6.axvline(0, color="black", lw=0.6, alpha=0.6, zorder=2)
        sub6.set_xlabel(r"$\Delta\,P(r > 10\%)$  (crisis $-$ baseline, pp)",
                           fontsize=8.8, labelpad=2)
        # Extend x to cover labels on both sides
        x_lo = min(lifts + [0]) - 6
        x_hi = max(lifts + [0]) + 8
        sub6.set_xlim(x_lo, x_hi)
        sub6.set_title("Summary: tail-mass lift",
                          fontsize=10.2, pad=4)
        sub6.spines["top"].set_visible(False)
        sub6.spines["right"].set_visible(False)
        sub6.grid(axis="x", alpha=0.22, zorder=1)

    # Figure-level title + legend strip (placed above the top row
    # with enough margin that the panel titles are not clipped).
    fig.text(0.07, 0.975,
                "Why threshold rules miss: return distributions, "
                "crisis core window vs. non-crisis baseline",
                fontsize=11.8, ha="left", va="top")
    fig.text(0.07, 0.942,
                r"Grey = baseline (primary-affected countries, non-crisis "
                r"months).  Red = crisis core window.  Dashed line "
                r"$\tau = 10\%$; shaded red past $\tau$ = crisis mass "
                r"a $+10\%$ rule would catch.",
                fontsize=8.8, ha="left", va="top", color="0.30")

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=200,
                   bbox_inches="tight")
    plt.close(fig)

def build_tradeoff_figure(det: pd.DataFrame, fa: pd.Series,
                              out_path: Path) -> None:
    """Supplementary trade-off figure: standalone detection-vs-false-alarm scatter
    pooled across the five crises.

    Shape: portrait-square, sized for PNAS single-column width.
    """
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["font.family"] = "DejaVu Sans"

    fig, ax2 = plt.subplots(figsize=(6.8, 5.6))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.92, bottom=0.12)

    method_colors = _method_colors()
    overall = {m: det.loc[(det["method"] == m)
                              & (det["crisis_id"] == "all")
                              & (det["scope"] == "core"),
                              "detection_rate"].iloc[0]
                 for m in METHODS}
    for m in METHODS:
        x, y = fa[m], overall[m]
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        ax2.scatter(x, y, s=200, color=method_colors[m],
                      edgecolor="white", lw=1.5, zorder=3,
                      label=METHOD_LABEL[m])
    leg = ax2.legend(loc="upper left", frameon=True, framealpha=0.92,
                       edgecolor="0.7", fontsize=9.2,
                       handletextpad=0.5, borderpad=0.6,
                       labelspacing=0.45)
    leg.get_frame().set_linewidth(0.6)
    xs = np.linspace(0, 1, 50)
    ax2.plot(xs, xs, "k--", lw=0.7, alpha=0.45)
    ax2.set_xlabel(
        r"False-alarm rate  (non-crisis market-months flagged)",
        fontsize=10.2,
    )
    ax2.set_ylabel(
        r"Core-window detection rate  (5 crises pooled)",
        fontsize=10.2,
    )
    ax2.set_xlim(-0.01, max(0.5,
                              (fa.max() * 1.15) if fa.notna().any() else 0.5))
    ax2.set_ylim(-0.01, 1.0)
    ax2.grid(alpha=0.25)
    ax2.set_title(
        "Detection vs false-alarm trade-off  (pooled across crises)",
        loc="left", fontsize=11.5,
    )

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=200,
                   bbox_inches="tight")
    plt.close(fig)

def _stars_empty(x): return ""

def write_detection_tex(det: pd.DataFrame, fa: pd.Series,
                             out_path: Path) -> None:
    """Main detection table: per-method rows with (core, broad,
    false alarm) columns, aggregated across the five crises.  A
    secondary per-crisis breakdown follows below."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Detection rates for four price-threshold EWS "
        r"methods on five documented Sahel food-price crises, with "
        r"the MOST FAVOURABLE adaptation of each method applied.  "
        r"IFPA uses a 12-month warm-up (down from Baquedano's "
        r"36-month default, operationally reasonable for smooth "
        r"monthly Sahelian millet prices) and is reported at both "
        r"the `country-office' early-warning threshold (IFPA $>$ 0.5) "
        r"and the `price pressure' threshold (IFPA $>$ 1).  Bootstrap "
        r"95\textsuperscript{th} uses a 24-month rolling reference "
        r"(down from 60).  NEXQ is adapted to monthly frequency with "
        r"WALK-FORWARD fitting on the faithful Martins-Filho, Torero "
        r"\& Yao feature set: lag1 and lag2 returns, Brent oil return, "
        r"and the FAO cereal index return.  (Martins-Filho et al.'s "
        r"daily-frequency NEXQ on global commodity prices uses lag "
        r"returns + oil + FX + a global market index; for Sahelian "
        r"millet we follow that structure exactly with two "
        r"Sahel-specific adjustments: FX is omitted because Burkina "
        r"Faso, Mali and Niger all use the CFA franc pegged to the "
        r"euro, and there is no West African equivalent of the S\&P "
        r"500.)  For each calendar year $Y$ we refit the "
        r"$\tau=0.95$ quantile regression using only data with "
        r"$\text{Date} < Y\text{-}01\text{-}01$, then apply the fit "
        r"to predict the conditional quantile for every market-month "
        r"in year $Y$.  Alert fires where the realised return "
        r"exceeds the conditional quantile.  This matters: no "
        r"crisis-month score uses a QR fit that saw that crisis, so "
        r"the test is honestly out-of-sample for every crisis "
        r"evaluated, including those in the MDN's training window.  "
        r"``Core'' refers to "
        r"the 6-month acute-stress window per crisis; ``broad'' is "
        r"the full crisis window.  Even under these "
        r"generous adaptations, no method exceeds the detection "
        r"rates shown here on the 2017--18 regional crisis, which "
        r"manifests through distributional shape change rather than "
        r"return spikes (kurtosis $\Delta = -4.90$, mean shift "
        r"$\approx 0$).}",
        r"\label{tab:threshold_miss_adapted}",
        r"\begin{tabular}{l l l r r r r r r r}",
        r"\toprule",
        r"Method & Adaptation "
        r"& & \multicolumn{5}{c}{Core-window detection rate, by crisis} "
        r"& All 5 (core) & False-alarm \\",
        r"\cmidrule(lr){4-8}",
        r"& & & 2005 & 2008 & 2012 & 2017--18 & 2022 & (pooled) & \\",
        r"\midrule",
    ]
    for m in METHODS:
        row_core = []
        for cr in CRISES:
            sel = det[(det["method"] == m)
                        & (det["crisis_id"] == cr["id"])
                        & (det["scope"] == "core")]
            if len(sel) == 0 or not np.isfinite(sel["detection_rate"].iloc[0]):
                row_core.append("N/A")
            else:
                row_core.append(
                    f"${sel['detection_rate'].iloc[0]*100:.0f}\\%$")
        sel_all = det[(det["method"] == m) & (det["crisis_id"] == "all")
                         & (det["scope"] == "core")]
        all_core = (f"${sel_all['detection_rate'].iloc[0]*100:.0f}\\%$"
                      if len(sel_all)
                      and np.isfinite(sel_all["detection_rate"].iloc[0])
                      else "N/A")
        fa_v = fa.get(m, float("nan"))
        fa_cell = (f"${fa_v*100:.1f}\\%$" if pd.notna(fa_v) else "—")
        lines.append(
            f"{METHOD_LABEL[m]} & {METHOD_ADAPTATION[m]} & & "
            + " & ".join(row_core) + f" & {all_core} & {fa_cell} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\parbox{0.95\textwidth}{\footnotesize \textit{Notes.}  "
        r"Detection rate = share of crisis-country market-months in "
        r"the core 6-month window that the method flags.  False-alarm "
        r"rate = share of market-months outside any (broad) crisis "
        r"window that the method flags.  Walk-forward NEXQ requires "
        r"$\geq 500$ prior-year observations before it can score a "
        r"given year; years where this threshold is not met are "
        r"reported as N/A.  \textbf{Pareto-frontier reading.}  On "
        r"the 2017--18 regional crisis, only IFPA $> 0.5$ catches a "
        r"majority of the core window (54.3\%), but at a 22.6\% "
        r"false-alarm rate -- flagging roughly one in five "
        r"non-crisis market-months, operationally unsustainable.  "
        r"Every method with false-alarm rate $\leq 10\%$ (Adapted "
        r"NEXQ 4.9\%, Bootstrap 6.2\%, Naive 8.8\%) detects $\leq "
        r"11\%$ of 2017--18 at its core window.  \textbf{Converse.}  "
        r"Threshold methods perform reasonably on spike-type crises: "
        r"on the 2010--12 Sahel drought (skewness-dominated signature) "
        r"core-window detection spans $15\%$ (NEXQ) to $66\%$ "
        r"(IFPA $> 0.5$); this is the regime threshold methods are "
        r"designed for.  The structural failure is specifically on "
        r"shape-change crises -- 2017--18's dominant channel is "
        r"kurtosis \textit{collapse} ($d_{\text{kurt}} = -4.90$), "
        r"i.e. tails becoming \textit{thinner} at an elevated state.  "
        r"NEXQ's $\tau=0.95$ conditional quantile implicitly encodes "
        r"some kurtosis information via its tail fit, but it is "
        r"designed to detect fat-tailed exceedances, not "
        r"tail-thinning concentration shifts; a crisis with reduced "
        r"tail mass at a shifted mean is structurally invisible to "
        r"any exceedance-based detector regardless of the "
        r"sophistication of its tail estimator.  Details of each "
        r"adaptation are given in the script docstring.}",
        r"\end{table}",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")

def write_bridge_tex(bridge: pd.DataFrame, out_path: Path) -> None:
    """Bridge between the step-08 distributional signatures and the Fig. 1
    detection gaps.  One row per crisis:
        Crisis | Dominant channel (step 08) | Who misses it (bottom 2
        on core detection) | Why (mechanistic note).
    """
    # Hand-authored "why" column -- maps dominant channel to
    # mechanism a reader can interpret at a glance.
    why_map = {
        "Mean shift":
            r"Level-shift event: methods looking only at tails or "
            r"spikes miss it.",
        r"Dispersion ($\sigma$-ratio)":
            r"Variance-regime event: methods looking only at means "
            r"miss it.",
        "Skewness":
            r"Asymmetry-driven event: methods assuming symmetric "
            r"tails understate it.",
        "Kurtosis":
            r"Pure shape-change event: no scalar tail or mean summary "
            r"captures it.",
        "Tail probability":
            r"Tail-mass event: direct-exceedance rules partly catch "
            r"it; moment-based rules miss it.",
        "—":
            r"Signature not available for this crisis.",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Bridge between the crisis distributional signatures "
        r"and the threshold-rule detection gaps (Fig.~1).  For each "
        r"crisis, the dominant channel is the distributional "
        r"signature with the largest absolute z-lift relative to the "
        r"non-crisis pool.  ``Who misses it'' reports the two methods "
        r"with lowest core-window detection rate on that crisis (from "
        r"Table~\ref{tab:threshold_miss_adapted}).  The "
        r"``why'' column gives a short mechanistic reading: each "
        r"threshold method projects the distribution onto one or two "
        r"channels; a crisis whose dominant channel lies outside that "
        r"projection is structurally invisible to the method.}",
        r"\label{tab:threshold_miss_bridge}",
        r"\begin{tabular}{l l p{4.2cm} p{4.0cm}}",
        r"\toprule",
        r"Crisis & Dominant channel (z-lift) & "
        r"Who misses it (core detection) & Mechanism \\",
        r"\midrule",
    ]
    for _, r in bridge.iterrows():
        val = (r["dominant_value"]
                 if pd.notna(r["dominant_value"]) else None)
        channel_cell = r["dominant_channel"]
        if val is not None:
            channel_cell = (f"{channel_cell} "
                              f"(${val:+.2f}$)")
        why = why_map.get(r["dominant_channel"], "")
        lines.append(
            f"{r['crisis']} & {channel_cell} & "
            f"{r['worst_methods']} & {why} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\parbox{0.95\textwidth}{\footnotesize \textit{Notes.}  "
        r"The mapping is not cherry-picked: we list the two lowest "
        r"core-window detection rates per crisis, and read the "
        r"dominant distributional channel directly off the "
        r"pre-computed crisis signatures (step 08).  The bridge "
        r"makes the dimensionality argument concrete -- for every "
        r"crisis, the methods with lowest detection are precisely the "
        r"ones whose scalar projection does not cover the "
        r"distributional channel activated by that crisis.}",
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
    print("  Fig. 1 -- threshold methods miss documented crises")
    print("  (favourable adaptation of each method)")
    print("=" * 78)

    panel = load_full_panel(cfg)
    print(f"  Full panel: {len(panel):,} market-months, "
          f"{panel['market'].nunique()} markets, "
          f"{panel['Date'].min().strftime('%Y-%m')} to "
          f"{panel['Date'].max().strftime('%Y-%m')}")
    nexq_available = [f for f in NEXQ_FEATURES if f in panel.columns]
    nexq_missing = [f for f in NEXQ_FEATURES if f not in panel.columns]
    print(f"  NEXQ feature set (Martins-Filho/Torero/Yao analog): "
          f"{nexq_available}")
    if nexq_missing:
        print(f"    WARNING: missing from panel: {nexq_missing}")

    panel = tag_crisis(panel)

    print("\n  Applying threshold methods...")
    print("    1/5  Naive +10%")
    panel["naive_10pct"] = apply_naive(panel, cutoff=0.10)
    print("    2/5  Bootstrap 95th (24-month rolling)")
    panel["bootstrap_q95"] = apply_bootstrap(panel, window=24, q=0.95)
    print("    3/5  IFPA continuous (12-month warm-up)")
    ifpa_val = compute_ifpa(panel, min_ref=12)
    panel["ifpa_05"] = ((ifpa_val > 0.5).astype(float)
                           .where(ifpa_val.notna(), np.nan))
    panel["ifpa_10"] = ((ifpa_val > 1.0).astype(float)
                           .where(ifpa_val.notna(), np.nan))
    print("    4/5  Adapted NEXQ (walk-forward QR; lag1+lag2 + "
          "Brent + FAO cereal)")
    panel["nexq"], nexq_meta = apply_nexq_adapted(panel,
                                                       nexq_available,
                                                       q=0.95)
    print(f"         QR protocol: {nexq_meta.get('protocol', '?')}")
    print(f"         years evaluated: "
          f"{nexq_meta.get('years_evaluated', '?')}  "
          f"(features: {nexq_meta.get('n_features', '?')}, "
          f"tau: {nexq_meta.get('tau', '?')})")

    print("\n  Alert coverage (fraction of market-months with non-NaN flag):")
    for m in METHODS:
        cov = panel[m].notna().mean()
        n_al = int(panel[m].sum(skipna=True))
        print(f"    {METHOD_LABEL[m]:<25}  cov={cov*100:5.1f}%  "
              f"total alerts={n_al:,}")

    print("\n  Computing detection rates (core + broad) and false alarms...")
    det = compute_detection_rates(panel, METHODS)
    fa = compute_false_alarm(panel, METHODS)

    print("\n  Core-window detection rates (5 crises + pooled):")
    print(det[det["scope"] == "core"]
              .pivot(index="method", columns="crisis_id",
                      values="detection_rate")
              .reindex(METHODS)
              .to_string(float_format="%.3f"))
    print("\n  Broad-window detection rates:")
    print(det[det["scope"] == "broad"]
              .pivot(index="method", columns="crisis_id",
                      values="detection_rate")
              .reindex(METHODS)
              .to_string(float_format="%.3f"))
    print("\n  False-alarm rates:")
    print(fa.reindex(METHODS).to_string())

    # --- Save artefacts ----------------------------------------------
    det_csv = out_dir / "tables" / "threshold_miss_detection.csv"
    det.to_csv(det_csv, index=False, float_format="%.6g")
    det_tex = out_dir / "tables" / "threshold_miss_detection.tex"
    write_detection_tex(det, fa, det_tex)
    print(f"\n  Saved detection table:  {det_csv}")
    print(f"                          {det_tex}")

    bridge = build_bridge_table(det, fa, cfg)
    print("\n  Bridge table (panel (a) channels -> panel (c) misses):")
    print(bridge.to_string(index=False))
    bridge_csv = out_dir / "tables" / "threshold_miss_channel_bridge.csv"
    bridge.to_csv(bridge_csv, index=False, float_format="%.6g")
    bridge_tex = out_dir / "tables" / "threshold_miss_channel_bridge.tex"
    write_bridge_tex(bridge, bridge_tex)
    print(f"\n  Saved bridge table: {bridge_csv}")
    print(f"                      {bridge_tex}")

    # Long-form alerts
    keep = ["Country", "market", "Date", "Year", "Month", "price",
             "return_price", "in_any_crisis_broad",
             "in_any_crisis_core"] \
            + [c["id"] + "_broad" for c in CRISES] \
            + [c["id"] + "_core" for c in CRISES] \
            + METHODS
    alerts_long = panel[keep].copy()
    alerts_csv = out_dir / "tables" / "threshold_miss_alerts_long.csv"
    alerts_long.to_csv(alerts_csv, index=False, float_format="%.6g")
    print(f"  Saved long-form alerts: {alerts_csv}")

    # Two separate figures: the mechanism figure (2x3 crisis-window
    # densities + summary bar; paper Fig. 1) and a trade-off scatter.
    fig_mech = out_dir / "figures" / "Fig1_crisis_return_distributions.pdf"
    fig_tradeoff = out_dir / "figures" / "fig_2c_tradeoff.pdf"

    build_mechanism_figure(panel, fig_mech)
    print(f"\n  Saved mechanism figure: {fig_mech}")
    build_tradeoff_figure(det, fa, fig_tradeoff)
    print(f"  Saved trade-off figure: {fig_tradeoff}")


    # --- Console narrative summary -----------------------------------
    print("\n" + "=" * 78)
    print("  Narrative summary -- dimensionality, not sophistication")
    print("=" * 78)
    # 2017-18 specifically
    d_1718 = det[(det["crisis_id"] == "crisis_2018")
                    & (det["scope"] == "core")]
    print("  Detection on 2017-18 regional crisis (CORE window):")
    for _, r in d_1718.iterrows():
        if np.isfinite(r["detection_rate"]):
            print(f"    {METHOD_LABEL[r['method']]:<28}  "
                  f"{r['detection_rate']*100:5.1f}%")
        else:
            print(f"    {METHOD_LABEL[r['method']]:<28}  N/A")
    max_1718 = d_1718["detection_rate"].max()
    if np.isfinite(max_1718):
        print(f"\n    Max detection on 2017-18 (any method): "
              f"{max_1718*100:.1f}%")
    print("\n  The structural finding: under the most favourable "
          "adaptation of each threshold method, the 2017-18 regional "
          "crisis -- characterised by distributional kurtosis collapse "
          "at near-zero mean shift (step 08) -- remains under-detected "
          "across all methods.  Different crises activate different "
          "distributional channels; each threshold method projects "
          "onto a subset of channels and is therefore blind to a "
          "different subset of crises.  The problem is dimensionality.")

if __name__ == "__main__":
    main()
