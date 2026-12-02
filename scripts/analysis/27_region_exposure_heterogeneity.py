"""Exposure heterogeneity at the region (admin1) level, where the rCSI outcome
is measured: Table 3 and Table S22.

Signals: region-pooled U, H, D, kappa from script 26 (paper's pooling function,
market -> region map).  Exposures are built with the paper's own functions,
over the region's markets instead of the admin2's:
  AE_vol  coefficient of variation of the 24-month rolling volatility of each
          market's returns in 2003-2019 (household/exposure.py), averaged
          over the region's markets, z-scored across regions;
  AE_nov  2003-2019 mean of the region's regime distance D
          (household/novelty.py rule), z-scored across regions.

Hypotheses (one regression, region and year-month fixed effects,
region-clustered wild-cluster bootstrap, B = 9,999):
  H1  delta_H < 0                  (one-sided)  risk habituates with exposure
  H2  delta_D - delta_H > 0        (one-sided)  ambiguity habituates less than risk
  and the 90 % confidence interval of delta_D, reported as it is.  The
  difference is estimated directly by re-parametrising
      dH (H x v) + dD (D x v)  =  dH ((H + D) x v) + (dD - dH) (D x v).
No equivalence test with a margin taken from the same regression.

Also: matched exposures (H x AE_vol, D x AE_nov) with off-diagonal placebos,
and placebo interactions with static market traits (distance to capital and
border, population density, elevation), alone and in a horse race.

Output: outputs/intermediate/region_exposure.csv
Run:    uv run python scripts/analysis/27_region_exposure_heterogeneity.py  (after script 26)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

from sahel_signals.config import load_config
from sahel_signals.household.exposure import compute_admin2_ambiguity_exposure
from sahel_signals.regional import estimate as E
from sahel_signals.regional import inference as I
from sahel_signals.regional import region as R

SIG = ["U_a", "H_a", "D_a", "kappa_a"]
B = 9999
TRAITS = ["dist_to_capital_km", "dist_to_border_km", "pop_density_25km", "elevation_m"]


def zs(s):
    s = pd.Series(s, dtype=float)
    return (s - s.mean()) / s.std(ddof=1)


def exposures(cfg, sig):
    root = Path(cfg.root)
    pre = pd.concat([pd.read_parquet(cfg.paths.processed.train),
                     pd.read_parquet(cfg.paths.processed.validation)], ignore_index=True)
    pre["Date"] = pd.to_datetime(pre["Date"])
    mu = R.market_units(cfg).drop_duplicates(["Country", "market"])
    ma = mu[["Country", "market", "admin2"]].assign(admin2_norm=mu["region"])
    ae = compute_admin2_ambiguity_exposure(pre, ma).rename(columns={"admin2_norm": "region"})
    ae["AE_vol_z"] = zs(ae["AE_cv"]).to_numpy()
    p = sig[sig["split"].isin(["train", "validation"])]
    nov = p.groupby(["Country", "region"])["D_a"].mean().rename("AE_nov").reset_index()
    nov["AE_nov_z"] = zs(nov["AE_nov"]).to_numpy()
    gis = pd.read_parquet(root / "data/interim/market_gis_features.parquet").rename(
        columns={"country_label": "Country"})
    t = gis.merge(mu[["Country", "market", "region"]], on=["Country", "market"]).groupby(
        ["Country", "region"])[TRAITS].mean().reset_index()
    for c in TRAITS:
        t[c + "_z"] = zs(t[c]).to_numpy()
    out = ae[["Country", "region", "AE_cv", "AE_vol_z"]].merge(nov, on=["Country", "region"], how="outer")
    return out.merge(t, on=["Country", "region"], how="left")


def main():
    cfg = load_config()
    out = Path(cfg.root) / "outputs/intermediate"
    sig = pd.read_csv(out / "region_signals_pooled.csv", parse_dates=["Date"])
    ex = exposures(cfg, sig)
    ex.to_csv(out / "region_exposures.csv", index=False)
    D = R.build(cfg, sig).merge(ex, on=["Country", "region"], how="left")
    D = D.dropna(subset=SIG + ["path_a", "AE_vol_z", "AE_nov_z"])
    D["H_x_vol"] = D["H_a"] * D["AE_vol_z"]; D["D_x_vol"] = D["D_a"] * D["AE_vol_z"]
    D["HD_x_vol"] = D["H_x_vol"] + D["D_x_vol"]
    D["D_x_nov"] = D["D_a"] * D["AE_nov_z"]; D["H_x_nov"] = D["H_a"] * D["AE_nov_z"]
    print(f"panel: {len(D)} region-months, {D['ent_fe'].nunique()} regions; "
          f"corr(AE_vol, AE_nov) across regions = "
          f"{ex[['AE_vol_z', 'AE_nov_z']].corr().iloc[0, 1]:.3f}")
    W = I.draw_weights(D["ent_cl"].nunique(), B, 13)
    rows = []
    for k in range(4):
        y = f"y_mean_{k}"
        keep = SIG + ["path_a", "AE_vol_z", "AE_nov_z"]
        # main: common exposure, H1 and the delta_D CI
        r = E.fit(D, y, SIG + ["H_x_vol", "D_x_vol"], wcb=["H_x_vol", "D_x_vol"], keep=keep,
                  weights=W, one_sided={"H_x_vol": -1})
        G = r["n_cl"]; tq = st.t.ppf(0.95, G - 1)
        dD, sD = r["b"]["D_x_vol"], r["se"]["D_x_vol"]
        # H2 by re-parametrisation
        r2 = E.fit(D, y, SIG + ["HD_x_vol", "D_x_vol"], wcb=["D_x_vol"], keep=keep,
                   weights=W, one_sided={"D_x_vol": +1})
        diff, sdiff = r2["b"]["D_x_vol"], r2["se"]["D_x_vol"]
        rows.append(dict(h=k + 1, spec="common exposure AE_vol",
                         dH=r["b"]["H_x_vol"], se_dH=r["se"]["H_x_vol"], p_dH_one=r["wcb1"]["H_x_vol"],
                         p_dH_two=r["wcb"]["H_x_vol"], dD=dD, se_dD=sD, p_dD_two=r["wcb"]["D_x_vol"],
                         ci90_dD_lo=dD - tq * sD, ci90_dD_hi=dD + tq * sD,
                         diff_dD_minus_dH=diff, se_diff=sdiff, p_diff_one=r2["wcb1"]["D_x_vol"],
                         n=r["n"], n_cl=G))
        # matched exposures with off-diagonal placebos
        regs = SIG + ["H_x_vol", "D_x_nov", "H_x_nov", "D_x_vol"]
        m = E.fit(D, y, regs, wcb=["H_x_vol", "D_x_nov", "H_x_nov", "D_x_vol"], keep=keep, weights=W,
                  one_sided={"H_x_vol": -1})
        rows.append(dict(h=k + 1, spec="matched (H x vol, D x nov) + off-diagonal",
                         dH=m["b"]["H_x_vol"], se_dH=m["se"]["H_x_vol"], p_dH_one=m["wcb1"]["H_x_vol"],
                         p_dH_two=m["wcb"]["H_x_vol"], dD=m["b"]["D_x_nov"], se_dD=m["se"]["D_x_nov"],
                         p_dD_two=m["wcb"]["D_x_nov"], offdiag_H_x_nov=m["b"]["H_x_nov"],
                         p_offdiag_H_x_nov=m["wcb"]["H_x_nov"], offdiag_D_x_vol=m["b"]["D_x_vol"],
                         p_offdiag_D_x_vol=m["wcb"]["D_x_vol"], n=m["n"], n_cl=m["n_cl"]))
        if k > 0:
            continue
        # placebo traits (h = 1)
        for c in TRAITS:
            zc = c + "_z"
            P = D.dropna(subset=[zc]).copy()
            P["H_x_t"] = P["H_a"] * P[zc]; P["D_x_t"] = P["D_a"] * P[zc]
            rp = E.fit(P, y, SIG + ["H_x_t", "D_x_t"], wcb=["H_x_t", "D_x_t"], keep=keep, weights=W)
            rq = E.fit(P, y, SIG + ["H_x_vol", "D_x_vol", "H_x_t", "D_x_t"], wcb=["H_x_vol", "H_x_t"],
                       keep=keep, weights=W)
            rows.append(dict(h=1, spec=f"placebo {c}", dH=rp["b"]["H_x_t"], p_dH_two=rp["wcb"]["H_x_t"],
                             dD=rp["b"]["D_x_t"], p_dD_two=rp["wcb"]["D_x_t"],
                             horse_dH_vol=rq["b"]["H_x_vol"], horse_p_vol=rq["wcb"]["H_x_vol"],
                             horse_dH_trait=rq["b"]["H_x_t"], horse_p_trait=rq["wcb"]["H_x_t"],
                             corr_trait_vol=float(ex[[zc, "AE_vol_z"]].corr().iloc[0, 1]),
                             n=rp["n"], n_cl=rp["n_cl"]))
    res = pd.DataFrame(rows)
    res.to_csv(out / "region_exposure.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
