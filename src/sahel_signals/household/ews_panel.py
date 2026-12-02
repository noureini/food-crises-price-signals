"""Helpers shared by the household-coping regressions.

Admin2-month panel of density signals, HFID household coping and the
operational IPC phase (``assemble_panel``), and the two-way fixed-effects
fit used to compare the signals with the IPC phase (``fit_fe``).
"""

from __future__ import annotations


from pathlib import Path


import numpy as np


import pandas as pd


from sahel_signals.data.load_hfid import load_hfid
from sahel_signals.household.outcomes import add_calendar_leads, hfid_rcsi


try:
    from linearmodels.panel import PanelOLS
    import scipy.stats as sstats
except ImportError as exc:  # pragma: no cover
    raise SystemExit("linearmodels + scipy required") from exc


SIGNALS = ["U_a", "H_a", "D_a", "kappa_a"]


# Operational IPC predictor: the FEWS NET assessment in force at month
# t (forward-filled so each assessment holds until the next supersedes
# it).  We use the CONTEMPORANEOUS classification deliberately -- this
# gives the operational baseline its full, best-case information.  The
# density signals, by contrast, are 1-step-ahead FORECASTS computed at
# t-1 and are NOT manipulated here.  The comparison therefore asks the
# conservative question: does the cheap monthly signal forecast add
# predictive power for household coping *even when the operational IPC
# is granted its contemporaneous assessment* (which the monthly signals
# never have)?  If yes, the signals' advantage is unimpeachable.
IPC_PRED = "ipc_phase_fews"


LOGIT_EPS = 1e-4


LEADS = [0, 1]           # h = 1, 2 (main-text regression horizons)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, LOGIT_EPS, 1.0 - LOGIT_EPS)
    return np.log(p / (1.0 - p))


def _to_year_month(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.to_period("M").astype(str)


def fit_fe(df: pd.DataFrame, regressors: list[str], outcome: str) -> dict | None:
    """Two-way FE panel OLS with admin2-clustered SEs."""
    sub = df.dropna(subset=[outcome] + regressors).copy()
    if len(sub) < 50:
        return None
    sub["entity"] = sub["Country"].astype(str) + "::" + sub["admin2_norm"].astype(str)
    sub["ym"] = pd.to_datetime(sub["Date"]).dt.to_period("M").dt.to_timestamp()
    sub = sub.set_index(["entity", "ym"])
    try:
        res = PanelOLS(dependent=sub[outcome], exog=sub[regressors],
                         entity_effects=True, time_effects=True,
                         drop_absorbed=True, check_rank=False).fit(
                             cov_type="clustered", cluster_entity=True)
    except Exception as exc:
        print(f"    [fit_fe] failed for {regressors} on {outcome}: {exc}")
        return None
    out = {
        "n": int(res.nobs),
        "n_admin2": int(sub.index.get_level_values("entity").nunique()),
        "r2_within": float(res.rsquared_within),
        "r2_between": float(res.rsquared_between),
        "r2_overall": float(res.rsquared_overall),
        "coefs": {},
    }
    fitted = list(res.params.index)
    for r in regressors:
        if r in fitted:
            out["coefs"][r] = {
                "beta": float(res.params[r]),
                "se":   float(res.std_errors[r]),
                "p":    float(res.pvalues[r]),
            }
    # Wald on the signal block (those of SIGNALS present and fitted)
    sig_in = [s for s in SIGNALS if s in fitted]
    if sig_in:
        beta = res.params[sig_in].to_numpy()
        V = res.cov.loc[sig_in, sig_in].to_numpy()
        try:
            chi2 = float(beta @ np.linalg.solve(V, beta))
            out["wald_chi2_signals"] = chi2
            out["wald_p_signals"] = float(sstats.chi2.sf(chi2, df=len(sig_in)))
        except np.linalg.LinAlgError:
            pass
    return out


def assemble_panel(cfg) -> pd.DataFrame:
    root = Path(cfg.root)

    # 1. admin2 signals (all splits)
    sig_path = root / "outputs/tables/food_price_signals_admin2_by_month.csv"
    if not sig_path.exists():
        raise SystemExit(f"{sig_path} missing -- run 07_density_signals.py")
    sig = pd.read_csv(sig_path, parse_dates=["Date"])
    sig = sig[["Country", "admin2_norm", "Date", "split"] + SIGNALS].copy()
    sig["year_month"] = _to_year_month(sig["Date"])

    # 2. Path A rolling exceedance (admin2)
    pa_path = root / "outputs/tables/path_a_admin2_panel.parquet"
    pa_cols = ["Country", "admin2_norm", "Date", "mean_p_exceed_roll"]
    if pa_path.exists():
        pa = pd.read_parquet(pa_path)
        pa_cols = [c for c in pa_cols if c in pa.columns]
        pa = pa[pa_cols].copy()
        pa["year_month"] = _to_year_month(pa["Date"])
        pa = pa.drop(columns=["Date"])
    else:
        pa = None
        print("    WARNING: path_a_admin2_panel.parquet missing; "
              "Path A column will be absent.")

    # 3. HFID: rCSI outcome + FEWS NET IPC phase
    hfid_path = root / "data/raw/hfid/HFID_hv1.csv"
    hfid = load_hfid(hfid_path)
    keep = ["Country", "admin2_norm", "year_month",
            "rcsi_rt mean", "ipc_phase_fews", "ipc_crisis"]
    keep = [c for c in keep if c in hfid.columns]
    hfid = hfid[keep].rename(columns={"rcsi_rt mean": "rcsi_mean"})

    # Merge
    panel = sig.merge(hfid, on=["Country", "admin2_norm", "year_month"],
                        how="left")
    if pa is not None:
        panel = panel.merge(pa, on=["Country", "admin2_norm", "year_month"],
                              how="left")

    panel = panel.sort_values(["Country", "admin2_norm", "Date"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Forward-fill the FEWS NET IPC phase to its operational
    # representation: the most recent assessment in force at each month.
    # FEWS NET assesses ~3x/year (Feb/Jun/Oct) and each classification
    # remains the operational basis for decisions until the next
    # assessment supersedes it -- a user in (say) December acts on the
    # October phase.  The raw HFID stores the phase only at the
    # assessment month, so without forward-fill the IPC predictor is
    # artificially sparse (~27% of months).  We therefore carry each
    # assessment forward until the next one (unbounded ffill within
    # admin2).  This is safe for the regression: the IPC series runs
    # 2011-01 to 2024-02 with a regular <=4-month cadence inside the
    # rCSI window (2020-10 to 2023-12), so every gap is closed by the
    # next assessment and no stale value is ever carried.
    # ``ipc_assessment_month`` flags the observed (non-filled) rows for
    # the assessment-month-only robustness check.
    # ------------------------------------------------------------------
    panel["ipc_assessment_month"] = panel["ipc_phase_fews"].notna().astype(int)
    for col in ["ipc_phase_fews", "ipc_crisis"]:
        if col in panel.columns:
            panel[col] = (panel.groupby(["Country", "admin2_norm"])[col]
                                .ffill())

    # Logit-rCSI lead outcomes at calendar month + k within admin2 (a merge
    # on month + k, not a row shift, so months without a row are not skipped)
    panel["logit_rcsi"] = _logit(panel["rcsi_mean"].to_numpy(dtype=float))
    panel = add_calendar_leads(
        panel, ["Country", "admin2_norm"], "Date", ["rcsi_mean"], max(LEADS),
        k_min=min(LEADS), source=hfid_rcsi(cfg, "admin2"), source_month_col="ym",
        name=lambda c, k: f"_rl{k}")
    for k in LEADS:
        panel[f"logit_rcsi_lead_{k}"] = _logit(panel[f"_rl{k}"].to_numpy(dtype=float))
    return panel.drop(columns=[f"_rl{k}" for k in LEADS])
