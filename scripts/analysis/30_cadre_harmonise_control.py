"""Entropy and the Cadre Harmonise (CH), Table S32: what the price signals add
to the CH.

The CH is the official IPC-compatible classification for the Sahel: expert
consensus, published twice a year (March and November cycles), by area, and
built partly from household indicators (rCSI is one of its inputs; the CH
file carries rCSI_Phase columns).  It is therefore not an independent ground
truth for coping, and it must be used as it was KNOWN at the time: the
latest cycle published before the forecast date, and its projection for
the target month if the month is in the projected period (the rules of
script 28).

Three questions:
 (a) Conditional information: do the signals predict coping when the
     real-time CH is controlled for?  Region-month logit rCSI on the signals
     + CH share in phases 3-5 (as known at the forecast date), region and
     year-month FE, region-clustered wild bootstrap.
 (b) Staleness: are the signals more informative when the CH is old?
     Interaction H x (months since the latest CH publication at the forecast
     date, centred).
 (c) Anticipation: do the signals observed between two CH cycles anticipate
     how the CH revises its lean-season projection?  For each region and
     year: revision = March-cycle projection for June-August minus the
     November-cycle projection for the same June-August; regressed on the
     mean region signals of December-March, with region and year FE.

Output: outputs/intermediate/ch_control.csv
Run:    uv run python scripts/analysis/30_cadre_harmonise_control.py  (after script 26)
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.config import load_config
from sahel_signals.regional import estimate as E
from sahel_signals.regional import inference as I
from sahel_signals.regional import region as R

SIG = ["U_a", "H_a", "D_a", "kappa_a"]
B = 9999
HERE = Path(__file__).resolve().parent


def _realtime_module():
    spec = importlib.util.spec_from_file_location("realtime_forecast_comparison", HERE / "28_realtime_forecast_comparison.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def ch_known(ch, country, region, origin, target):
    """(CH share 3-5 for target known at end of origin, months since that
    cycle was published).  Value: the latest cycle's figure for the period
    covering ``target``; if neither of its periods covers ``target``, its
    current-period figure (``ch_latest_value`` of script 28)."""
    c = ch[(ch["Country"] == country) & (ch["region"] == region) & (ch["published"] <= origin)]
    if c.empty:
        return np.nan, np.nan
    pub = c["published"].max()
    last = c[c["published"] == pub]
    val = _realtime_module().ch_latest_value(last, target)
    age = (origin.year - pub.year) * 12 + (origin.month - pub.month)
    return val, float(age)


def main():
    cfg = load_config()
    out = Path(cfg.root) / "outputs/intermediate"
    RT = _realtime_module()
    ch = RT.ch_cycles(cfg)
    sig = pd.read_csv(out / "region_signals_pooled.csv", parse_dates=["Date"])
    D = R.build(cfg, sig).dropna(subset=SIG)
    rows = []
    W = I.draw_weights(D["ent_cl"].nunique(), B, 31)
    for k in range(4):
        h = k + 1
        target = D["Date"] + pd.DateOffset(months=k)          # outcome month
        origin = D["Date"] - pd.DateOffset(months=1)           # forecast date (end of month)
        vals = [ch_known(ch, c, r, o, t) for c, r, o, t in zip(D["Country"], D["region"], origin, target)]
        Dk = D.copy()
        Dk["ch"] = [v[0] for v in vals]; Dk["ch_age"] = [v[1] for v in vals]
        y, prev = f"y_mean_{k}", f"rcsi_mean_lead_{k}"
        keep = SIG + ["ch", "ch_age"]
        # (a) conditional information
        for spec, regs in (("CH only", ["ch"]), ("H only (same sample)", ["H_a"]), ("H + CH", ["H_a", "ch"]),
                           ("signals", SIG), ("signals + CH", SIG + ["ch"])):
            r = E.fit(Dk, y, regs, wcb=regs, keep=keep, weights=W, prev=prev)
            for x in regs:
                rows.append(dict(test="a: conditional on real-time CH", h=h, spec=spec, var=x, b=r["b"][x],
                                 se=r["se"][x], p_wcb=r["wcb"][x], me_wsd_pp=100 * r["me_wsd"][x],
                                 r2w=r["r2w"], n=r["n"], n_cl=r["n_cl"]))
        # (b) staleness
        Dk["age_c"] = Dk["ch_age"] - Dk["ch_age"].mean()
        Dk["H_x_age"] = Dk["H_a"] * Dk["age_c"]
        regs = ["H_a", "ch", "H_x_age"]
        r = E.fit(Dk, y, regs, wcb=regs, keep=keep, weights=W, prev=prev)
        for x in regs:
            rows.append(dict(test="b: H x months since CH publication", h=h, spec="H + CH + H x age", var=x,
                             b=r["b"][x], se=r["se"][x], p_wcb=r["wcb"][x], n=r["n"], n_cl=r["n_cl"],
                             mean_age=float(Dk["ch_age"].mean())))
    # (c) anticipation of the lean-season revision
    jja = ch[(ch["reference_label"] == "Jun-Aug") & (ch["chtype"] == "projected")]
    nov = jja[jja["exercise_label"] == "Sep-Dec"][["Country", "region", "reference_year", "ch"]].rename(columns={"ch": "ch_nov"})
    mar = jja[jja["exercise_label"] == "Jan-May"][["Country", "region", "reference_year", "ch"]].rename(columns={"ch": "ch_mar"})
    rev = nov.merge(mar, on=["Country", "region", "reference_year"])
    rev["revision"] = rev["ch_mar"] - rev["ch_nov"]
    s = sig.copy(); s["ry"] = np.where(s["Date"].dt.month == 12, s["Date"].dt.year + 1, s["Date"].dt.year)
    s = s[s["Date"].dt.month.isin([12, 1, 2, 3])]
    sm = s.groupby(["Country", "region", "ry"])[SIG].mean().reset_index().rename(columns={"ry": "reference_year"})
    A = rev.merge(sm, on=["Country", "region", "reference_year"]).dropna(subset=SIG + ["revision"])
    # signals before 2020 are in-sample outputs of the model (trained on
    # 2003-2019), so the anticipation test uses reference years 2020+ only
    A = A[A["reference_year"] >= 2020].copy()
    A["ent_fe"] = A["Country"] + "::" + A["region"]; A["ent_cl"] = A["ent_fe"]; A["ym"] = A["reference_year"].astype(str)
    Wc = I.draw_weights(A["ent_cl"].nunique(), B, 37)
    for spec, regs in (("H", ["H_a"]), ("signals", SIG)):
        r = E.fit(A, "revision", regs, wcb=regs, keep=SIG, weights=Wc)
        for x in regs:
            rows.append(dict(test="c: CH lean-season revision (Mar - Nov projection, pp)", h=np.nan, spec=spec,
                             var=x, b=100 * r["b"][x], se=100 * r["se"][x], p_wcb=r["wcb"][x],
                             per_wsd_pp=100 * r["b"][x] * r["wsd"][x],
                             n=r["n"], n_cl=r["n_cl"],
                             years=f"{int(A['reference_year'].min())}-{int(A['reference_year'].max())}"))
    res = pd.DataFrame(rows)
    res.to_csv(out / "ch_control.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(res.round(4).to_string(index=False))
    print("revision summary (pp):", (100 * A["revision"]).describe().round(2).to_dict())


if __name__ == "__main__":
    main()
