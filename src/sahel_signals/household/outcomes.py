"""Helpers shared by the household-coping regressions.

HFID household outcomes (rCSI, FCS), Cadre Harmonisé phase-3+ shares,
calendar-month leads of the outcomes and their join to the admin2 density
signals.
"""

from __future__ import annotations


from pathlib import Path


import numpy as np


import pandas as pd


from sahel_signals.data.load_hfid import load_hfid, _normalize_admin_name


# Cadre-Harmonise reference-label -> months covered
CH_PERIODS = {
    "Jan-May": list(range(1, 6)),
    "Jun-Aug": list(range(6, 9)),
    "Sep-Dec": list(range(9, 13)),
}


def load_hfid_outcomes(cfg) -> pd.DataFrame:
    """Load HFID monthly FCS and rCSI (mean, max, min).

    HFID's 'rt' variables are monthly aggregates (mean / max / min over
    days within the month) of WFP daily admin-level prevalence of
    households at crisis-or-above levels.  Each is a share in [0, 1].

      rcsi_rt_mean : typical monthly stress
      rcsi_rt_max  : worst-day peak stress within the month
      rcsi_rt_min  : best-day baseline stress within the month

    All three are useful: 'mean' is the headline; 'max' is sensitive
    to acute uncertainty spikes; 'min' captures structural/chronic
    coping.
    """
    root = Path(cfg.root)
    hfid = load_hfid(root / "data/raw/hfid/HFID_hv1.csv")
    hfid["year_month"] = hfid["year_month_dt"].dt.to_period("M").astype(str)
    out = hfid[[
        "Country", "admin2_norm", "year_month",
        "fcs_rt mean", "fcs_rt max", "fcs_rt min",
        "rcsi_rt mean", "rcsi_rt max", "rcsi_rt min",
        "ipc_phase_ipcch", "ipc_phase_fews",
    ]].rename(columns={
        "fcs_rt mean":  "fcs_rt_mean",
        "fcs_rt max":   "fcs_rt_max",
        "fcs_rt min":   "fcs_rt_min",
        "rcsi_rt mean": "rcsi_rt_mean",
        "rcsi_rt max":  "rcsi_rt_max",
        "rcsi_rt min":  "rcsi_rt_min",
    })
    return out


def load_ch_share35(cfg) -> pd.DataFrame:
    """Load Cadre Harmonise quarterly population shares (phase 3-5)
    for Sahel, expand each reference period to monthly rows.

    Returns columns: (Country, admin2_norm, year_month, share35).
    """
    root = Path(cfg.root)
    xl = pd.read_excel(root / "data/raw/cadre_harmonise/cadre_harmonise_caf_ipc.xlsx")
    country_map = {"Burkina Faso": "Burkina", "Mali": "Mali",
                   "Niger": "Niger"}
    xl = xl[xl["adm0_name"].isin(country_map)].copy()
    xl["Country"] = xl["adm0_name"].map(country_map)
    # Use 'current' chtype and usethisperiod='Y'
    xl = xl[(xl["chtype"] == "current")
             & (xl["usethisperiod"] == "Y")].copy()
    xl["admin2_norm"] = xl["adm2_name"].apply(_normalize_admin_name)
    xl["share35"] = xl["phase35"] / xl["population"]
    xl.loc[~np.isfinite(xl["share35"]), "share35"] = np.nan

    # Expand each (admin2, year, reference_label) to monthly rows
    rows = []
    for _, r in xl.iterrows():
        months = CH_PERIODS.get(r["reference_label"], [])
        for m in months:
            rows.append({
                "Country": r["Country"],
                "admin2_norm": r["admin2_norm"],
                "year_month": f"{int(r['reference_year']):04d}-"
                              f"{int(m):02d}",
                "share35": float(r["share35"]),
            })
    out = pd.DataFrame(rows).drop_duplicates(
        subset=["Country", "admin2_norm", "year_month"], keep="last",
    )
    return out


def add_calendar_leads(df: pd.DataFrame, unit_cols: list[str], date_col: str,
                       value_cols: list[str], k_max: int, *,
                       source: pd.DataFrame | None = None,
                       source_month_col: str | None = None,
                       name=None, k_min: int = 0) -> pd.DataFrame:
    """Attach the value of each ``value_cols`` observed ``k`` CALENDAR months
    after each row's month, for the same unit, k = k_min..k_max.

    The lead is a merge keyed on (unit, Period("M") + k), never a row shift:
    a panel that skips months (an admin2 with no signal in some month) would
    otherwise pair a row with a later month's outcome.  The lead is NaN when
    the unit has no value in month + k.

    ``source`` holds the outcome series (unit_cols, a month column and
    value_cols); by default the values are taken from ``df`` itself.  Its
    month column is ``source_month_col`` (anything ``to_period("M")``
    accepts, or Periods); by default ``date_col``.  ``name(col, k)`` gives
    the output column name (default ``f"{col}_lead_{k}"``).  Same logic as
    ``sahel_signals.regional.region.build``.
    """
    name = name or (lambda c, k: f"{c}_lead_{k}")
    out = df.copy()
    out["_ym"] = pd.to_datetime(out[date_col]).dt.to_period("M")
    src = df if source is None else source
    mcol = source_month_col or date_col
    src = src[unit_cols + [mcol] + value_cols].copy()
    if not isinstance(src[mcol].dtype, pd.PeriodDtype):
        src[mcol] = pd.to_datetime(src[mcol].astype(str)).dt.to_period("M")
    src = (src.rename(columns={mcol: "_ym"})
              .dropna(subset=value_cols, how="all")
              .drop_duplicates(unit_cols + ["_ym"], keep="first"))
    for k in range(k_min, k_max + 1):
        sk = src.copy()
        sk["_ym"] = sk["_ym"] - k
        sk = sk.rename(columns={c: name(c, k) for c in value_cols})
        drop = [name(c, k) for c in value_cols if name(c, k) in out.columns]
        out = out.drop(columns=drop).merge(sk, on=unit_cols + ["_ym"], how="left")
    return out.drop(columns="_ym")


def hfid_rcsi(cfg, level: str = "admin2") -> pd.DataFrame:
    """HFID rCSI mean / max / min by (Country, admin2_norm | admin1_norm, ym).
    rCSI does not vary within admin1, so the admin1 series is the value
    shared by its admin2 units."""
    h = load_hfid(Path(cfg.root) / "data/raw/hfid/HFID_hv1.csv")
    h["ym"] = h["year_month_dt"].dt.to_period("M")
    h = h.rename(columns={"rcsi_rt mean": "rcsi_mean", "rcsi_rt max": "rcsi_max",
                          "rcsi_rt min": "rcsi_min"})
    unit = "admin2_norm" if level == "admin2" else "admin1_norm"
    cols = ["rcsi_mean", "rcsi_max", "rcsi_min"]
    return (h.dropna(subset=["rcsi_mean"])
              .groupby(["Country", unit, "ym"])[cols].first().reset_index())


def join_outcomes(admin2_signals: pd.DataFrame,
                    hfid_outcomes: pd.DataFrame,
                    ch_outcomes: pd.DataFrame,
                    lead_max: int = 3) -> pd.DataFrame:
    """Join HFID and CH outcomes to admin2-signal rows, plus add
    forward-lead columns of rCSI (rcsi_{mean,max,min}_lead_0, ...)
    taken at calendar month + k within each admin2.  Lead 0 is the
    contemporaneous outcome; lead k tests persistence.
    """
    work = admin2_signals.copy()
    work["year_month"] = pd.to_datetime(work["Date"]) \
        .dt.to_period("M").astype(str)
    m = work.merge(hfid_outcomes,
                     on=["Country", "admin2_norm", "year_month"],
                     how="left")
    m = m.merge(ch_outcomes,
                 on=["Country", "admin2_norm", "year_month"],
                 how="left")

    # Forward rCSI variants (mean / max / min) within each admin2.  Lead k
    # is the outcome observed k CALENDAR months after the row's month (a
    # merge on month + k, not a row shift, so months without a signal row
    # are not skipped).  The row's signal X^{(a)}_t paired with
    # {stat}_lead_k predicts the outcome at month t + k.
    m = m.sort_values(["Country", "admin2_norm", "Date"]).reset_index(drop=True)
    stats = ["rcsi_rt_mean", "rcsi_rt_max", "rcsi_rt_min"]
    m = add_calendar_leads(
        m, ["Country", "admin2_norm"], "Date", stats, lead_max,
        source=hfid_outcomes, source_month_col="year_month",
        name=lambda c, k: f"{c.replace('rcsi_rt_', 'rcsi_')}_lead_{k}")
    return m


def _logit(y: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Logit transform for a bounded [0,1] outcome, with eps-clip to
    keep y strictly interior before taking log(p/(1-p))."""
    y = np.clip(y.astype(float), eps, 1.0 - eps)
    return np.log(y / (1.0 - y))
