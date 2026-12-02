"""Helpers shared by the household-coping regressions.

Admin2-month panel of density signals and household outcomes for the
signal regressions of scripts/analysis/16 (Tables S7, S10) and 18 (Table S8).
"""

from __future__ import annotations


from pathlib import Path


import pandas as pd


from sahel_signals.data.load_hfid import load_hfid


from sahel_signals.household import head_to_head as t1
from sahel_signals.household.outcomes import add_calendar_leads, hfid_rcsi


_prep = t1._prep


_logit = t1._logit


def build_panel(cfg) -> pd.DataFrame:
    """Admin2-month panel with signals + IPC + rCSI mean/max/min leads, plus
    ent_fe (admin2, for FE) and ent_cl (admin1, for clustering)."""
    p = _prep(cfg)                                        # signals + rcsi_mean + IPC + admin1
    p["ym"] = pd.to_datetime(p["Date"]).dt.to_period("M").astype(str)
    hf = load_hfid(Path(cfg.root) / "data/raw/hfid/HFID_hv1.csv")
    hf = hf.rename(columns={"rcsi_rt max": "rcsi_max", "rcsi_rt min": "rcsi_min"})
    hf["ym"] = hf["year_month"].astype(str)
    mmm = (hf[["Country", "admin2_norm", "ym", "rcsi_max", "rcsi_min"]]
             .drop_duplicates(["Country", "admin2_norm", "ym"]))
    p = p.merge(mmm, on=["Country", "admin2_norm", "ym"], how="left")
    p["ent_fe"] = p["Country"].astype(str) + "::" + p["admin2_norm"].astype(str)
    p["ent_cl"] = p["Country"].astype(str) + "::" + p["admin1_norm"].astype(str)
    p = p.sort_values(["ent_fe", "Date"]).reset_index(drop=True)
    # Leads at calendar month + k within admin2 (merge on month + k, not a
    # row shift, so months without a signal row are not skipped); h = k+1.
    p = add_calendar_leads(p, ["Country", "admin2_norm"], "Date",
                           ["rcsi_mean", "rcsi_max", "rcsi_min"], 3,
                           source=hfid_rcsi(cfg, "admin2"), source_month_col="ym",
                           name=lambda c, k: f"_{c}_{k}")
    for stat in ("mean", "max", "min"):
        p[f"lg_{stat}"] = _logit(p[f"rcsi_{stat}"].to_numpy(dtype=float))
        for k in range(4):
            p[f"y_{stat}_{k}"] = _logit(p[f"_rcsi_{stat}_{k}"].to_numpy(dtype=float))
    return p.drop(columns=[f"_rcsi_{s}_{k}" for s in ("mean", "max", "min") for k in range(4)])
