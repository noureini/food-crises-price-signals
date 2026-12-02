"""Administrative geography, sample coverage and the characteristics of the
admin2 units without a monitored market (SI Section S18; Tables S15-S16).

Outputs (outputs/intermediate/):
  coverage_crosswalk_counts.csv   admin1 / admin2 counts per country, sample vs HFID universe
  coverage_market_admin.csv       every market with its admin1 / admin2
  coverage_burkina_example.csv    admin units of the five Burkina markets cited in the text
  coverage_excluded_balance.csv   included vs excluded admin2 units, 2020-10..2023-12
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.config import load_config
from sahel_signals.data.load_hfid import load_hfid
from sahel_signals.household.outcomes import load_ch_share35
from sahel_signals.regional import panel as P


def main():
    cfg = load_config(); root = Path(cfg.root)
    out = root / "outputs/intermediate"; out.mkdir(parents=True, exist_ok=True)
    df = P.build(cfg)
    ins = df[["Country", "admin2_norm", "admin1_norm"]].drop_duplicates()
    h = load_hfid(root / "data/raw/hfid/HFID_hv1.csv")
    h = h[h.Country.isin(["Burkina", "Mali", "Niger"])]
    h["ym"] = pd.to_datetime(h["year_month_dt"]).dt.to_period("M").astype(str)
    win = h[(h.ym >= "2020-10") & (h.ym <= "2023-12")]
    uni = win.dropna(subset=["rcsi_rt mean"])[["Country", "admin1_norm", "admin2_norm"]].drop_duplicates()
    uni["in_sample"] = uni.set_index(["Country", "admin2_norm"]).index.isin(ins.set_index(["Country", "admin2_norm"]).index)
    # markets
    ma = P._market_admin(cfg)
    ma.to_csv(out / "coverage_market_admin.csv", index=False)
    cnt = []
    for c, g in uni.groupby("Country"):
        cnt.append(dict(Country=c, admin1_with_rcsi=g.admin1_norm.nunique(),
                        admin1_in_sample=g[g.in_sample].admin1_norm.nunique(),
                        admin2_with_rcsi=g.admin2_norm.nunique(), admin2_in_sample=int(g.in_sample.sum()),
                        markets=int((ma.Country == c).sum())))
    cnt = pd.DataFrame(cnt); cnt.loc[len(cnt)] = ["Total"] + cnt.iloc[:, 1:].sum().tolist()
    cnt.to_csv(out / "coverage_crosswalk_counts.csv", index=False); print(cnt)
    ex = ma[ma.market.str.contains("Djibo|Dori|Gorom|Banfora|Tenkodogo")]
    ex.to_csv(out / "coverage_burkina_example.csv", index=False); print(ex)
    # admin1 with >1 monitored admin2 (where within-admin1 contrasts would be possible)
    m2 = ins.groupby(["Country", "admin1_norm"]).size()
    print("admin1 regions with >1 monitored admin2:", int((m2 > 1).sum()), "of", len(m2))
    # balance table
    w = win.copy()
    w["ipc3"] = (w["ipc_phase_fews"] >= 3).astype(float).where(w["ipc_phase_fews"].notna())
    agg = w.groupby(["Country", "admin2_norm"]).agg(
        rcsi_mean=("rcsi_rt mean", "mean"), rcsi_sd=("rcsi_rt mean", "std"),
        fcs_poor=("fcs_rt mean", "mean"), ipc_fews=("ipc_phase_fews", "mean"), ipc3_share=("ipc3", "mean"),
        ipc_ch=("ipc_phase_ipcch", "mean")).reset_index()
    ch = load_ch_share35(cfg)
    ch = ch[(ch.year_month >= "2020-10") & (ch.year_month <= "2023-12")]
    agg = agg.merge(ch.groupby(["Country", "admin2_norm"])["share35"].mean().reset_index(), how="left")
    # ACLED conflict events and fatalities by admin2-month (HDX HAPI aggregates,
    # data/derived/acled_admin2_monthly.csv; built by
    # python -m sahel_signals.data.fetch_hapi_conflict)
    a = pd.read_csv(root / "data/derived/acled_admin2_monthly.csv")
    a = a[(a.ym >= "2020-10") & (a.ym <= "2023-12")]
    ac = a.groupby(["Country", "admin2_norm"])[["events", "fatalities"]].mean().reset_index()
    ac.columns = ["Country", "admin2_norm", "acled_events_pm", "acled_fatalities_pm"]
    agg = agg.merge(ac, how="left")
    agg = uni.merge(agg, on=["Country", "admin2_norm"], how="left")
    # district characteristics from public sources (district_characteristics_build.py)
    dc = root / "data/derived/covariates/admin2_characteristics.csv"
    dvars = ["log_pop", "access_min_popw", "cropland_share", "dist_capital_km"]
    if dc.exists():
        d = pd.read_csv(dc)[["Country", "admin2_norm"] + dvars + ["pop_2020", "access_min_area", "area_km2"]]
        agg = agg.merge(d, on=["Country", "admin2_norm"], how="left")
    else:
        print("WARNING: no district characteristics file; run scripts/acquire/district_characteristics_build.py first")
        dvars = []
    agg.to_csv(out / "coverage_admin2_characteristics.csv", index=False)
    vars_ = ["rcsi_mean", "rcsi_sd", "fcs_poor", "ipc_fews", "ipc3_share", "ipc_ch", "share35", "acled_events_pm",
             "acled_fatalities_pm"] + dvars
    rows = []
    for v in vars_:
        a_, b_ = agg.loc[agg.in_sample, v].dropna(), agg.loc[~agg.in_sample, v].dropna()
        sd = np.sqrt((a_.var() + b_.var()) / 2)
        from scipy.stats import mannwhitneyu
        p = mannwhitneyu(a_, b_).pvalue if len(a_) and len(b_) else np.nan
        rows.append(dict(variable=v, included_mean=a_.mean(), excluded_mean=b_.mean(), n_inc=len(a_), n_exc=len(b_),
                         std_diff=(a_.mean() - b_.mean()) / sd if sd > 0 else np.nan, mw_p=p))
    bal = pd.DataFrame(rows); bal.to_csv(out / "coverage_excluded_balance.csv", index=False)
    print(bal.round(3).to_string())
    # matching rate of ACLED names
    print("ACLED matched admin2:", agg.acled_events_pm.notna().sum(), "of", len(agg))


if __name__ == "__main__":
    main()
