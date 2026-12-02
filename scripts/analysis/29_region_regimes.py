"""Regimes at the region (admin1) level, Table S34: the regime taxonomy
(Fig. S6 / Table S14 design) with regimes defined from the region-pooled
signals.

Regimes follow the paper's rule (household/regime_panel.py): quadrants of
(D, H) cut at the within-country medians frozen on the 2003-2019
(train + validation) rows, ``>=`` assigned to the high side:
    0 Equilibrium (low D, low H)        1 Routine volatility (low D, high H)
    2 New equilibrium (high D, low H)   3 Alert (high D, high H)
Here D and H are the region-pooled signals from script 26 (the paper's pooling
function on the market -> region map), so the regime is a property of the
region's pooled forecast density -- not an average of admin2 regimes.

Comparator: the same quadrants on the raw 12-month rolling moments (sigma,
kurtosis) of the region's markets (paper's household/rolling.py), averaged
over the region's markets as the paper does over an admin2's markets.

Outputs (outputs/intermediate/):
  region_regimes.csv        regime of every region-month
  region_regime_rcsi.csv           logit rCSI on regime dummies (base =
                                Equilibrium), region + year-month FE, WCB
  region_regime_persistence.csv    month-to-month persistence of each regime
Run: uv run python scripts/analysis/29_region_regimes.py  (after script 26)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.config import load_config
from sahel_signals.household import regime_panel as RP
from sahel_signals.household import rolling as RO
from sahel_signals.regional import estimate as E
from sahel_signals.regional import inference as I
from sahel_signals.regional import region as R

B = 9999
NAMES = {0: "Equilibrium", 1: "Routine volatility", 2: "New equilibrium", 3: "Alert"}


def region_rolling(cfg) -> pd.DataFrame:
    mp = RO.compute_rolling_stats(RO.load_panel(cfg).copy(), window=12)
    mp["Date"] = pd.to_datetime(mp["Date"])
    mu = R.market_units(cfg)[["Country", "market", "Date", "region"]]
    mp = mp.merge(mu, on=["Country", "market", "Date"], how="inner")
    return mp.groupby(["Country", "region", "Date"])[["r_std", "r_kurt"]].mean().reset_index()


def persistence(df, col):
    d = df.sort_values(["Country", "region", "Date"]).copy()
    d["next"] = d.groupby(["Country", "region"])[col].shift(-1)
    gap = d.groupby(["Country", "region"])["Date"].shift(-1) - d["Date"]
    d = d[(gap <= pd.Timedelta(days=31)) & d["next"].notna()]
    out = {NAMES[k]: float((d.loc[d[col] == k, "next"] == k).mean()) for k in range(4)}
    out["share"] = {NAMES[k]: float((df[col] == k).mean()) for k in range(4)}
    return out


def main():
    cfg = load_config()
    out = Path(cfg.root) / "outputs/intermediate"
    sig = pd.read_csv(out / "region_signals_pooled.csv", parse_dates=["Date"])
    sig = sig.merge(region_rolling(cfg), on=["Country", "region", "Date"], how="left")
    med = RP.train_medians(sig, ("D_a", "H_a", "r_std", "r_kurt"))
    sig["regime"] = RP.apply_quad(sig.dropna(subset=["D_a", "H_a"]), med, "D_a", "H_a")
    ok = sig[["r_std", "r_kurt"]].notna().all(1)
    sig.loc[ok, "raw_regime"] = RP.apply_quad(sig[ok], med, "r_std", "r_kurt")
    sig.to_csv(out / "region_regimes.csv", index=False)

    te = sig[sig["split"].isin(["test", "extended"])]
    pers = []
    for col, lab in (("regime", "density (D, H)"), ("raw_regime", "raw (sigma, kurt)")):
        p = persistence(te.dropna(subset=[col]), col)
        share = p.pop("share")
        for k, v in p.items():
            pers.append(dict(taxonomy=lab, regime=k, persistence=v, share=share[k]))
    pers = pd.DataFrame(pers); pers.to_csv(out / "region_regime_persistence.csv", index=False)
    print(pers.round(3).to_string(index=False))

    D = R.build(cfg, sig)
    D = D.dropna(subset=["regime", "raw_regime"])
    for k in range(4):
        D[f"D_q{k}"] = (D["regime"] == k).astype(float)
        D[f"R_q{k}"] = (D["raw_regime"] == k).astype(float)
    W = I.draw_weights(D["ent_cl"].nunique(), B, 21)
    rows = []
    for k in range(4):
        y = f"y_mean_{k}"
        for tax, regs in (("density", ["D_q1", "D_q2", "D_q3"]), ("raw", ["R_q1", "R_q2", "R_q3"])):
            r = E.fit(D, y, regs, wcb=regs, keep=regs, weights=W, prev=f"rcsi_mean_lead_{k}")
            for j, x in enumerate(regs):
                rows.append(dict(h=k + 1, taxonomy=tax, regime=NAMES[j + 1], b=r["b"][x], se=r["se"][x],
                                 p_wcb=r["wcb"][x], me_pp=100 * r["b"][x] * r["pbar"] * (1 - r["pbar"]),
                                 n=r["n"], n_cl=r["n_cl"]))
    res = pd.DataFrame(rows); res.to_csv(out / "region_regime_rcsi.csv", index=False)
    print(res.pivot_table(index=["taxonomy", "regime"], columns="h", values=["b", "p_wcb"]).round(3))


if __name__ == "__main__":
    main()
