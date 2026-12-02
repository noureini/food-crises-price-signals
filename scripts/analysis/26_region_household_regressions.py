"""Region-month signals and household-coping regressions at the region
(admin1) level, where the rCSI outcome is measured: Tables 1 and 2 and SI
Tables S17-S21.

Region signals are built with the paper's own pooling function
(scripts/analysis/07, ``admin2_pooled_signals``) applied to the market ->
region map: the predictive densities of all monitored markets of a region
are pooled into one equal-weight mixture, and U, H, D, kappa are computed
from it (see src/sahel_signals/regional/region.py).

Estimator for every table: OLS of the region-month logit rCSI prevalence on
the signals, region and year-month fixed effects, standard errors clustered
by region, wild-cluster bootstrap p-values (Rademacher, restricted
residuals, B = 9,999, draws shared within each family).  Effect sizes are
reported per within-region standard deviation of the signal (the variation
the fixed-effects estimator uses) and per total standard deviation.

Outputs (outputs/intermediate/):
  region_signals_<rule>.csv          region-month signals
  region_table1_<rule>.csv           Path A vs density signals, h = 1..4
  region_table2_<rule>.csv           one signal at a time; family of 16 (mean
                                  rCSI x 4 signals x 4 horizons) with
                                  Romano-Wolf and BH; 48 (mean/max/min) too
  region_composite_<rule>.csv        U/kappa composite with H and D
  region_seasonal_<rule>.csv         adds country- and region-specific seasonal
                                  patterns (SEASONAL_SPECS)
Rules: pooled (main), wavg_admin2, agm (see region.py).

Run: uv run python scripts/analysis/26_region_household_regressions.py
Needs: outputs of scripts/analysis/07 and 14 (python reproduce.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

from sahel_signals.config import load_config
from sahel_signals.household.inference import _demean
from sahel_signals.regional import estimate as E
from sahel_signals.regional import inference as I
from sahel_signals.regional import region as R

SIG = ["U_a", "H_a", "D_a", "kappa_a"]
B = 9999


def zs(s):
    s = pd.Series(s, dtype=float)
    return (s - s.mean()) / s.std(ddof=1)


def add_composites(d):
    d = d.copy()
    d["PC1_Uk"] = ((zs(d["U_a"]) + zs(d["kappa_a"])) / np.sqrt(2)).to_numpy()
    ok = d[["U_a", "kappa_a"]].notna().all(1)
    b = np.polyfit(d.loc[ok, "U_a"], d.loc[ok, "kappa_a"], 1)
    d["kappa_perp"] = d["kappa_a"] - np.polyval(b, d["U_a"])
    return d


def row(r, x, **kw):
    return dict(**kw, var=x, b=r["b"][x], se=r["se"][x], p_wcb=r["wcb"].get(x, np.nan),
                me_wsd_pp=100 * r["me_wsd"][x], me_sd_pp=100 * r["me_sd"][x],
                wsd=r["wsd"][x], sd=r["sd"][x], pbar=r["pbar"], r2w=r["r2w"], r2o=r["r2o"],
                n=r["n"], n_cl=r["n_cl"])


def table1(D):
    """Path A alone, density signals alone, both; common sample."""
    W = I.draw_weights(D["ent_cl"].nunique(), B, 42)
    keep = SIG + ["path_a"]
    out = []
    for k in range(4):
        for spec, regs in (("A", ["path_a"]), ("B", SIG), ("A+B", ["path_a"] + SIG)):
            r = E.fit(D, f"y_mean_{k}", regs, wcb=regs, keep=keep, weights=W, prev=f"rcsi_mean_lead_{k}")
            wb = E.wald(r, SIG) if spec != "A" else (np.nan, np.nan)
            for x in regs:
                out.append(row(r, x, h=k + 1, spec=spec, wald_B=wb[0], wald_B_p=wb[1]))
    return pd.DataFrame(out)


def table2(D):
    """One signal at a time.  Family 16 = mean rCSI x 4 signals x h = 1..4
    (main); family 48 adds the max and min rCSI (robustness)."""
    W = I.draw_weights(D["ent_cl"].nunique(), B, 7)
    keep = SIG + ["path_a"]
    rows, T, TB = [], [], []
    for stat in ("mean", "max", "min"):
        for k in range(4):
            for s in SIG:
                r = E.fit(D, f"y_{stat}_{k}", [s], wcb=[s], keep=keep + [f"y_{st}_{k}" for st in ("mean", "max", "min")],
                          weights=W, prev=f"rcsi_{stat}_lead_{k}")
                t, ts = r["tstar"][s]
                rows.append(row(r, s, stat=stat, h=k + 1)); T.append(t); TB.append(ts)
    df = pd.DataFrame(rows)
    T, TB = np.array(T), np.column_stack(TB)
    m16 = (df["stat"] == "mean").to_numpy()
    df.loc[m16, "p_rw16"] = I.romano_wolf(T[m16], TB[:, m16])
    df.loc[m16, "q_bh16"] = I.bh(df.loc[m16, "p_wcb"].to_numpy())
    df["p_rw48"] = I.romano_wolf(T, TB)
    df["q_bh48"] = I.bh(df["p_wcb"].to_numpy())
    return df


def composite(D):
    D = add_composites(D)
    W = I.draw_weights(D["ent_cl"].nunique(), B, 11)
    out = []
    for k in range(4):
        for spec, regs in (("H+D only", ["H_a", "D_a"]), ("H+D+PC1(U,kappa)", ["H_a", "D_a", "PC1_Uk"]),
                           ("H+D+U+kappa_perp", ["H_a", "D_a", "U_a", "kappa_perp"])):
            r = E.fit(D, f"y_mean_{k}", regs, wcb=regs, keep=SIG + ["path_a"], weights=W,
                      prev=f"rcsi_mean_lead_{k}")
            for x in regs:
                out.append(row(r, x, h=k + 1, spec=spec))
    return pd.DataFrame(out)


SEASONAL_SPECS = [
    # (label, extra fixed effects, harmonic group, number of harmonics)
    ("Region + year-month (Table 1, B)", None, None, 0),
    ("+ country x annual cycle (1 harmonic)", None, "Country", 1),
    ("+ country x annual cycle (2 harmonics)", None, "Country", 2),
    ("+ country x calendar month", "country_cal", None, 0),
    ("+ region x lean season (Jun-Sep)", "region_lean", None, 0),
    ("+ region x annual cycle (1 harmonic)", None, "ent_fe", 1),
    ("+ region x calendar month", "reg_cal", None, 0),
    ("Region + country x year-month", "country_ym", None, 0),
]


def webb_weights(n_cl, n_boot, seed):
    rng = np.random.default_rng(seed)
    v = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    return v[rng.integers(0, 6, size=(n_boot, n_cl))]


def seasonal(D):
    """Joint model with country- and region-specific seasonal patterns added to
    the region and year-month effects (which already absorb the seasonal
    pattern and shocks common to all regions in every month).  Extra fixed
    effects are absorbed by alternating projections; harmonic terms
    (group x sin/cos of 2 pi q m / 12) are partialled out after the
    projections (Frisch-Waugh-Lovell)."""
    n_cl = D["ent_cl"].nunique()
    W = I.draw_weights(n_cl, B, 17)
    Wb = webb_weights(n_cl, B, 17)
    out = []
    for k in range(4):
        y = f"y_mean_{k}"
        d = D.dropna(subset=[y] + SIG + ["path_a"]).copy()
        m = d["cal_month"].astype(int)
        d["reg_cal"] = d["ent_fe"] + "::" + m.astype(str)
        d["country_cal"] = d["Country"].astype(str) + "::" + m.astype(str)
        d["region_lean"] = d["ent_fe"] + "::" + m.between(6, 9).astype(str)
        d["country_ym"] = d["Country"].astype(str) + "::" + d["ym"].astype(str)
        for label, fe3, hgroup, nh in SEASONAL_SPECS:
            cols = [y] + SIG
            groups = [d["ent_fe"].to_numpy(), d["ym"].to_numpy()]
            if fe3:
                groups.append(d[fe3].to_numpy())
            harm = []
            if hgroup:
                for g in sorted(d[hgroup].unique()):
                    for q in range(1, nh + 1):
                        for f, fn in (("s", np.sin), ("c", np.cos)):
                            c = f"harm_{f}{q}_{g}"
                            d[c] = np.where(d[hgroup] == g, fn(2 * np.pi * q * m / 12), 0.0)
                            harm.append(c)
            X = {c: d[c].to_numpy(float).copy() for c in cols + harm}
            for _ in range(200 if len(groups) > 2 else 60):
                for g in groups:
                    for c in X:
                        X[c] = X[c] - pd.Series(X[c]).groupby(g).transform("mean").to_numpy()
            if harm:
                Z = np.column_stack([X[c] for c in harm])
                for c in cols:
                    X[c] = X[c] - Z @ np.linalg.lstsq(Z, X[c], rcond=None)[0]
            n_extra = (d[fe3].nunique() if fe3 else 0) + len(harm)
            yy = X[y]; XX = np.column_stack([X[c] for c in SIG])
            cidx, G = I.encode(d["ent_cl"].to_numpy())
            b, V, _ = I.cluster_ols(yy, XX, cidx, G)
            V = I.cr1(V, G, *XX.shape)                     # Stata CR1, as in estimate.fit
            wald_chi2 = float(b @ np.linalg.solve(V, b))   # joint test of the four signals, as in Table 1
            wald_p = float(st.chi2.sf(wald_chi2, len(SIG)))
            for j, s in enumerate(SIG):
                t, ts = I.wcb_tstats(yy, XX, d["ent_cl"].to_numpy(), j, W)
                ok = np.isfinite(ts)
                row_ = dict(spec=label, h=k + 1, var=s, b=b[j], se=float(np.sqrt(V[j, j])),
                            p_wcb=float((1 + np.sum(np.abs(ts[ok]) >= abs(t))) / (1 + ok.sum())),
                            n=len(d), n_cl=G, n_extra=n_extra, wald_B=wald_chi2, wald_B_p=wald_p)
                if s == "H_a":
                    t2, ts2 = I.wcb_tstats(yy, XX, d["ent_cl"].to_numpy(), j, Wb)
                    ok2 = np.isfinite(ts2)
                    row_["p_wcb_webb"] = float((1 + np.sum(np.abs(ts2[ok2]) >= abs(t2))) / (1 + ok2.sum()))
                out.append(row_)
    return pd.DataFrame(out)


def main():
    cfg = load_config()
    out = Path(cfg.root) / "outputs/intermediate"; out.mkdir(parents=True, exist_ok=True)
    ms = R.market_signals(cfg, refresh=True)
    pooled = R.region_signals(cfg, ms)
    agm, Sw, Sb = R.adjusted_group_means(cfg, ms)
    rules = {"pooled": pooled, "wavg_admin2": R.wavg_admin2(cfg), "agm": agm}
    rel = pd.DataFrame({n: np.diag(Sb) / (np.diag(Sb) + np.diag(Sw) / n) for n in (1, 2, 4)},
                       index=["U", "H", "D", "kappa"])
    rel.to_csv(out / "region_agm_reliability.csv")
    print("AGM reliability of a region-month mean of n markets:\n", rel.round(3))
    for name, sig in rules.items():
        sig.to_csv(out / f"region_signals_{name}.csv", index=False)
        D = R.build(cfg, sig)
        D = D.dropna(subset=SIG + ["path_a"])
        print(f"\n=== {name}: {len(D)} region-months, {D['ent_fe'].nunique()} regions, "
              f"{D['Date'].min():%Y-%m} to {D['Date'].max():%Y-%m}")
        t1 = table1(D); t1.to_csv(out / f"region_table1_{name}.csv", index=False)
        print(t1[t1.spec == "B"].pivot_table(index="var", columns="h", values=["b", "p_wcb", "me_wsd_pp"]).round(3))
        print(t1[t1.spec == "A"][["h", "b", "p_wcb", "n"]].round(3).to_string(index=False))
        t2 = table2(D); t2.to_csv(out / f"region_table2_{name}.csv", index=False)
        print(t2[t2.stat == "mean"].pivot_table(index="var", columns="h", values=["b", "p_wcb", "p_rw16"]).round(3))
        c = composite(D); c.to_csv(out / f"region_composite_{name}.csv", index=False)
        print(c.pivot_table(index=["spec", "var"], columns="h", values=["b", "p_wcb"]).round(3))
        if name == "pooled":
            s = seasonal(D); s.to_csv(out / f"region_seasonal_{name}.csv", index=False)
            print(s.pivot_table(index=["spec", "var"], columns="h", values=["b", "p_wcb"], sort=False).round(3))


if __name__ == "__main__":
    main()
