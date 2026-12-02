"""Helpers shared by the household-coping regressions.

Admin2 head-to-head panel of density signals against the IPC phase
(``build_panel_a2``), the fixed-effects fit with wild-cluster bootstrap
p-values (``fit``) and Shapley/LMG shares of the within-R^2
(``shapley_shares``); shared by the admin2 analyses in scripts/analysis/15-21.
"""

from __future__ import annotations


from pathlib import Path


import numpy as np


import pandas as pd


import scipy.stats as sstats


from sahel_signals.data.load_hfid import load_hfid
from sahel_signals.household.outcomes import add_calendar_leads, hfid_rcsi


from sahel_signals.household import ews_panel as ews90


from sahel_signals.household import inference as ka1


assemble_panel = ews90.assemble_panel


SIGNALS = ews90.SIGNALS


IPC_PRED = ews90.IPC_PRED


_logit = ews90._logit


_demean = ka1._demean


_cluster_ols = ka1._cluster_ols


_wcb_p = ka1._wcb_p


def _prep(cfg) -> pd.DataFrame:
    """Admin2-month panel (test+extended) with admin1 merged on. This is the
    native HFID resolution: signals/IPC/Path A vary at admin2; rCSI is the
    admin1-broadcast prevalence copied to each admin2."""
    panel = assemble_panel(cfg)
    if "split" in panel.columns:
        panel = panel[panel["split"].isin(["test", "extended"])].copy()
    h = load_hfid(Path(cfg.root) / "data/raw/hfid/HFID_hv1.csv")
    a1 = (h[["Country", "admin2_norm", "admin1_norm"]].dropna()
            .drop_duplicates(["Country", "admin2_norm"]))
    panel = (panel.merge(a1, on=["Country", "admin2_norm"], how="left")
                  .dropna(subset=["admin1_norm"]))
    panel["Date"] = pd.to_datetime(panel["Date"])
    return panel


def _add_keys_leads(df: pd.DataFrame, fe_key: str,
                    source: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach ym, logit(rCSI), and h=1..4 leads at calendar month + k within
    the FE unit.  ``source`` (columns fe_key, ym, rcsi_mean) is the unit's
    rCSI series; by default the panel's own rcsi_mean.  The lead is a merge
    on month + k, not a row shift, so months without a signal row are never
    skipped (NaN when the unit has no rCSI in month + k)."""
    df = df.sort_values([fe_key, "Date"]).copy()
    df["ym"] = df["Date"].dt.to_period("M").astype(str)
    df["logit_rcsi"] = _logit(df["rcsi_mean"].to_numpy(dtype=float))
    # Signals are F_{t-1}-measurable, so rCSI at t vs the signal formed at t is
    # the h=1 (one-step-ahead) prediction; y1..y3 push to h=2..4.
    src = (df[[fe_key, "Date", "rcsi_mean"]].rename(columns={"Date": "ym"})
           if source is None else source[[fe_key, "ym", "rcsi_mean"]])
    df = add_calendar_leads(df, [fe_key], "Date", ["rcsi_mean"], 3,
                            source=src, source_month_col="ym",
                            name=lambda c, k: f"_rl{k}")
    for k in range(4):
        df[f"y{k}"] = _logit(df[f"_rl{k}"].to_numpy(dtype=float))
    return df.drop(columns=[f"_rl{k}" for k in range(4)]).reset_index(drop=True)


def hfid_lead_source(cfg, level: str = "admin2") -> pd.DataFrame:
    """HFID rCSI series keyed like ``ent_fe`` (Country::admin2 or
    Country::admin1) for ``_add_keys_leads``."""
    h = hfid_rcsi(cfg, level)
    unit = "admin2_norm" if level == "admin2" else "admin1_norm"
    h["ent_fe"] = h["Country"].astype(str) + "::" + h[unit].astype(str)
    return h[["ent_fe", "ym", "rcsi_mean"]]


def build_panel_a2(cfg) -> pd.DataFrame:
    """MAIN spec: admin2 units. FE entity = admin2 (`ent_fe`), cluster =
    admin1 (`ent_cl`). The outcome is admin1-invariant, so we cluster at
    admin1 (Moulton/Abadie): copied rows carry no independent information."""
    p = _prep(cfg)
    p["ent_fe"] = p["Country"].astype(str) + "::" + p["admin2_norm"].astype(str)
    p["ent_cl"] = p["Country"].astype(str) + "::" + p["admin1_norm"].astype(str)
    return _add_keys_leads(p, "ent_fe", source=hfid_lead_source(cfg, "admin2"))


def fit(df: pd.DataFrame, outcome: str, regs: list[str],
          block: list[str] | None = None, wcb_for: list[str] | None = None,
          keep: list[str] | None = None):
    # `keep` defines the common complete-case sample shared across the
    # nested A / B / A+B columns of a horizon (the full A+B[+IPC] predictor
    # set), so all three are estimated on identical observations.  This is
    # required for a valid nested comparison and guarantees the within-R^2
    # is monotone (A, B each nested in A+B on one sample => R^2_{A+B} >=
    # max(R^2_A, R^2_B)).  Defaults to `regs` (each column its own sample).
    keepcols = [outcome] + (keep if keep is not None else regs)
    d = df.dropna(subset=keepcols).copy()
    # FE demean by ent_fe (admin2 for main, admin1 for robustness) + month;
    # cluster by ent_cl (always admin1 -- the level of the outcome's dependence).
    dm = _demean(d, [outcome] + regs, "ent_fe", "ym")
    y = dm[outcome]
    X = np.column_stack([dm[c] for c in regs])
    cl = d["ent_cl"].to_numpy()
    beta, V, e = _cluster_ols(y, X, cl)
    se = np.sqrt(np.diag(V))
    sst = float(np.sum(y ** 2))
    r2 = 1.0 - float(np.sum(e ** 2)) / sst if sst > 0 else np.nan

    out = {"n": len(d), "n_fe": d["ent_fe"].nunique(),
             "n_cl": d["ent_cl"].nunique(), "r2": r2,
             "b": dict(zip(regs, beta)), "se": dict(zip(regs, se))}
    if block:
        idx = [regs.index(b) for b in block]
        bb = beta[idx]; Vb = V[np.ix_(idx, idx)]
        chi2 = float(bb @ np.linalg.solve(Vb, bb))
        out["wald"] = chi2
        out["wald_p"] = float(sstats.chi2.sf(chi2, df=len(idx)))
    if wcb_for:
        out["wcb"] = {}
        for name in wcb_for:
            _, p = _wcb_p(y, X, cl, regs.index(name), n_boot=9999)
            out["wcb"][name] = p
    return out


def shapley_shares(df: pd.DataFrame, outcome: str,
                     groups: dict[str, list[str]]) -> tuple[dict, float]:
    """Shapley/LMG contribution shares of the within-R^2 across predictor
    GROUPS (FWL value function; agrees with dominance analysis). Demeaned by the FE entity (`ent_fe`) + month."""
    from itertools import combinations
    from math import factorial
    allcols = [outcome] + [c for cols in groups.values() for c in cols]
    d = df.dropna(subset=allcols).copy()
    dm = _demean(d, allcols, "ent_fe", "ym")
    y = dm[outcome]
    sst = float(np.sum(y ** 2))

    def val(combo):
        cols = [c for g in combo for c in groups[g]]
        if not cols or sst <= 0:
            return 0.0
        X = np.column_stack([dm[c] for c in cols])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        return 1.0 - float(np.sum(resid ** 2)) / sst

    names = list(groups)
    n = len(names)
    r2 = {frozenset(c): val(c)
          for k in range(n + 1) for c in combinations(names, k)}
    shap = {g: 0.0 for g in names}
    for g in names:
        others = [x for x in names if x != g]
        for k in range(len(others) + 1):
            w = factorial(k) * factorial(n - k - 1) / factorial(n)
            for combo in combinations(others, k):
                S = frozenset(combo)
                shap[g] += w * (r2[S | {g}] - r2[S])
    full = r2[frozenset(names)]
    shares = {g: (shap[g] / full if full > 0 else np.nan) for g in names}
    return shares, full
