"""Where versus when, Table S31: the Cadre Harmonise and entropy H.

Part A of the CH comparison (script 30 does the others).  On the h = 1
estimation panel of script 30 (region-months with signals and the real-time CH known at the
forecast date):

1. share of each variable's variance that is within region (CH, H, rCSI);
2. between-region correlation of region means (CH vs rCSI, H vs rCSI);
3. logit rCSI on the standardised real-time CH and H with year-month fixed
   effects only (no region effects), wild-cluster bootstrap by region; the
   marginal effect is in percentage points of prevalence per total SD.

Output: outputs/intermediate/where_when.csv
Run:    uv run python scripts/analysis/31_where_versus_when.py  (after script 26)
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.config import load_config
from sahel_signals.regional import estimate as E
from sahel_signals.regional import region as R

HERE = Path(__file__).resolve().parent
SIG = ["U_a", "H_a", "D_a", "kappa_a"]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def within_share(d, col):
    x = d[col]
    w = x - d.groupby("ent_fe")[col].transform("mean")
    return float(w.var() / x.var())


def main():
    cfg = load_config()
    out = Path(cfg.root) / "outputs/intermediate"
    RT = _load("RT", "28_realtime_forecast_comparison.py")
    CHC = _load("CHC", "30_cadre_harmonise_control.py")
    ch = RT.ch_cycles(cfg)
    sig = pd.read_csv(out / "region_signals_pooled.csv", parse_dates=["Date"])
    D = R.build(cfg, sig).dropna(subset=SIG)
    target, origin = D["Date"], D["Date"] - pd.DateOffset(months=1)
    D["ch"] = [CHC.ch_known(ch, c, r, o, t)[0] for c, r, o, t in zip(D["Country"], D["region"], origin, target)]
    d = D.dropna(subset=["ch", "H_a", "y_mean_0", "rcsi_mean_lead_0"]).copy()
    rows = [dict(stat="n_region_months", value=len(d)), dict(stat="n_regions", value=d["ent_fe"].nunique())]
    for c, lbl in (("ch", "CH"), ("H_a", "H"), ("rcsi_mean_lead_0", "rCSI")):
        rows.append(dict(stat=f"within_share_{lbl}", value=within_share(d, c)))
    m = d.groupby("ent_fe")[["ch", "H_a", "rcsi_mean_lead_0"]].mean()
    rows.append(dict(stat="between_corr_CH_rCSI", value=float(m["ch"].corr(m["rcsi_mean_lead_0"]))))
    rows.append(dict(stat="between_corr_H_rCSI", value=float(m["H_a"].corr(m["rcsi_mean_lead_0"]))))
    rows.append(dict(stat="n_regions_between", value=len(m)))
    # no region effects: year-month FE only
    d["one"] = "all"
    d["ch_z"] = (d["ch"] - d["ch"].mean()) / d["ch"].std()
    d["H_z"] = (d["H_a"] - d["H_a"].mean()) / d["H_a"].std()
    pbar = d["rcsi_mean_lead_0"].mean()
    for spec, regs in (("CH only, no region FE", ["ch_z"]), ("H only, no region FE", ["H_z"]),
                       ("CH + H, no region FE", ["ch_z", "H_z"])):
        r = E.fit(d, "y_mean_0", regs, wcb=regs, fe="one", keep=regs)
        for x in regs:
            rows.append(dict(stat=f"{spec}: {x}", value=r["b"][x], p_wcb=r["wcb"][x],
                             me_pp_per_sd=100 * r["b"][x] * pbar * (1 - pbar), n=r["n"], n_cl=r["n_cl"]))
    res = pd.DataFrame(rows)
    res.to_csv(out / "where_when.csv", index=False)
    with pd.option_context("display.width", 200):
        print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
