"""Density scores of the comparison models, rolling origins and regime
agreement: Tables S23, S27 and S28.

For each retrained variant in $COMPARISON_MODELS_ROOT (default models/comparison/: K = 1,
neighbour definitions, rolling origins), the shipped paper model and a
heteroskedastic ARIMAX-Gaussian, computes:
  * density scores (NLL, CRPS, panel MCB, PIT bootstrap p) on the
    2020-01..2025-06 window (rolling origins: their own 3-year test window,
    with an ARIMAX-hetero fitted on the same origin as comparator);
  * admin2-month signals (U, H, D, kappa), written to
    outputs/intermediate/signals/<variant>_admin2.csv;
  * joint Path B regressions (h=1..4, admin2 and admin1, WCB p);
  * agreement of the four-quadrant regime classification with the paper's;
  * out-of-sample crisis signatures for rolling origins.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from sahel_signals.gpu_setup import configure_device
configure_device()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sahel_signals.config import load_config  # noqa: E402
from sahel_signals.regional import variants as V, panel as P, estimate as E, inference as I  # noqa: E402
from sahel_signals.evaluation.calibration_tests import panel_mean_ecdf_test  # noqa: E402

SIG = ["U_a", "H_a", "D_a", "kappa_a"]
NN = [f"lag{l}_return_price_nearest_market_{k}" for k in (1, 2, 3) for l in (1, 2)]
CRISES = {"2005": ("2005-03", "2005-11", ["Niger"]), "2008": ("2007-06", "2008-09", ["Burkina", "Mali", "Niger"]),
          "2012": ("2011-06", "2012-09", ["Burkina", "Mali", "Niger"]), "2018": ("2017-03", "2018-12", ["Burkina", "Mali"]),
          "2022": ("2020-06", "2022-12", ["Burkina", "Mali", "Niger"])}


def pit_p(pit, market, dates):
    try:
        r = panel_mean_ecdf_test(pit, market, time_labels=np.asarray(dates).astype(str), n_boot=499,
                                 null_type="bootstrap", seed=42)
        return float(r.pvalue)
    except Exception as e:  # pragma: no cover
        print("pit test failed", e); return np.nan


def arimax_het(train, test, features):
    S06 = V._load_script("06_fig2_density_benchmark")
    order = (1, 0, 1)
    m = S06.PooledARIMAXHeteroskedasticGaussian(order=order)
    m.fit(train, horizon=1, target_col="return_price", features=features)
    d = m.predict_density(test)
    return d.mu, d.sigma


def regime_labels(mk, med):
    x = mk.merge(med, on="Country")
    hiD = x["D"] >= x["D_med"]; hiH = x["H"] >= x["H_med"]
    lab = np.select([~hiD & ~hiH, ~hiD & hiH, hiD & ~hiH, hiD & hiH], ["Eq", "Routine", "NewEq", "Alert"])
    return pd.Series(lab, index=mk.index)


def joint_regs(cfg, ad, tag, W2=None):
    df = P.build(cfg, ad)
    rows = []
    for unit, D in (("admin2", df), ("admin1", P.to_admin1(df, SIG + [f"y_mean_{k}" for k in range(4)] + [f"rcsi_mean_lead_{k}" for k in range(4)]))):
        W = I.draw_weights(D["ent_cl"].nunique(), 9999, 42)
        for k in range(4):
            r = E.fit(D, f"y_mean_{k}", SIG, wcb=SIG, weights=W, prev=f"rcsi_mean_lead_{k}")
            wj = E.wald(r, SIG)
            for x in SIG:
                rows.append(dict(variant=tag, unit=unit, h=k + 1, var=x, b=r["b"][x], se=r["se"][x], p_wcb=r["wcb"][x],
                                 me_sd_pp=100 * r["me_sd"][x], r2w=r["r2w"], n=r["n"], n_cl=r["n_cl"], wald=wj[0], wald_p=wj[1]))
    return rows


MR = __import__("os").environ.get("COMPARISON_MODELS_ROOT", "models/comparison")


def main():
    cfg = load_config(); root = Path(cfg.root)
    out = root / "outputs/intermediate"; (out / "signals").mkdir(parents=True, exist_ok=True)
    rows = V.all_rows(cfg).dropna(subset=["return_price"])
    feats = [f for f in cfg.all_features if f in rows.columns]
    ma = V.market_admin_map(cfg)
    tr = rows[rows.orig_split == "train"]; trva = rows[rows.orig_split.isin(["train", "validation"])]
    test = rows[rows.orig_split.isin(["test", "extended"])]
    base_lines = V.baselines_from(tr)
    variants = sys.argv[1:] or ["paper", "K1", "nn0", "nn1", "arimax_het",
                                "o2011", "o2014", "o2017"]
    sfx = ("_" + "-".join(a.replace("/", "_") for a in sys.argv[1:])) if sys.argv[1:] else ""
    sfx = "_" + MR.replace("/", "_") + sfx
    scores, regs, agree, sigs_oos = [], [], [], []
    # paper market-level signals (for regime agreement)
    paper_mk = None
    pm_path = root / "outputs/tables/food_price_signals_market_by_row.csv"
    if pm_path.exists():
        paper_mk = pd.read_csv(pm_path, parse_dates=["Date"])
        pre = paper_mk[paper_mk.Date < "2020-01-01"]
        med = pre.groupby("Country")[["D", "H"]].median().rename(columns={"D": "D_med", "H": "H_med"}).reset_index()
        paper_te = paper_mk[paper_mk.Date >= "2020-01-01"].copy()
        paper_te["reg"] = regime_labels(paper_te, med)
    for v in variants:
        print("====", v, flush=True)
        if v in ("paper", "K1", "nn0", "nn1", "hav3", "cty3", "tt3", "ttc3"):
            d = root / "models/mdn_h1" if v == "paper" else root / MR / v
            art = V.load_art(d) if v != "paper" else V.s07().load_mdn(cfg, 1)
            allr = rows
            vb = v.split("/")[-1]
            if vb in ("hav3", "cty3", "tt3", "ttc3"):
                sys.path.insert(0, str(root / "scripts/model"))
                from comparison_variants import geo_neighbour_features
                nb = None
                if vb in ("tt3", "ttc3"):
                    tt = pd.read_csv(root / "data/derived/market_travel_time.csv")
                    tt = tt[tt.from_market != tt.to_market]
                    if vb == "ttc3":
                        tt = tt[tt.from_country == tt.to_country]
                    nb = {m: list(g.sort_values(["minutes", "km_great_circle"]).to_market.head(3))
                          for m, g in tt.groupby("from_market")}
                allr, _ = geo_neighbour_features(rows, within_country=(vb == "cty3"), nb_ids=nb)
            a, m, b, sub = V.mixture_params(art, allr)
            mk, ad = V.signals_from_params("laplace", a, m, b, sub, base_lines, ma)
            te = (sub.Date >= "2020-01-01").to_numpy()
            sc = V.scores("laplace", a[te], m[te], b[te], sub.loc[te, "return_price"].to_numpy(), sub.loc[te, "market"].to_numpy())
            sc["p_boot"] = pit_p(sc.pop("pit"), sub.loc[te, "market"].to_numpy(), sub.loc[te, "Date"].to_numpy())
            scores.append(dict(variant=v, window="2020-01..2025-06", **sc))
            ad.to_csv(out / "signals" / f"{v.replace('/', '_')}_admin2.csv", index=False)
            mk.to_csv(out / "signals" / f"{v.replace('/', '_')}_market.csv", index=False)
            regs += joint_regs(cfg, ad, v)
            if paper_mk is not None:
                x = mk[mk.Date >= "2020-01-01"].copy()
                x["reg"] = regime_labels(x, med)
                j = paper_te[["Country", "market", "Date", "reg"]].merge(x[["Country", "market", "Date", "reg"]],
                                                                          on=["Country", "market", "Date"], suffixes=("_p", "_v"))
                po = float((j.reg_p == j.reg_v).mean())
                pe = sum((j.reg_p == c).mean() * (j.reg_v == c).mean() for c in ["Eq", "Routine", "NewEq", "Alert"])
                agree.append(dict(variant=v, n=len(j), agreement=po, cohen_kappa=(po - pe) / (1 - pe),
                                  alert_agreement=float(((j.reg_p == "Alert") == (j.reg_v == "Alert")).mean())))
        elif v == "arimax_het":
            mu, s = arimax_het(trva, rows, feats)
            ok = np.isfinite(mu) & np.isfinite(s)
            sub = rows[ok].reset_index(drop=True); mu, s = mu[ok], s[ok]
            a = np.ones((len(mu), 1)); m = mu[:, None]; b = s[:, None]
            mk, ad = V.signals_from_params("gaussian", a, m, b, sub, base_lines, ma)
            te = (sub.Date >= "2020-01-01").to_numpy()
            sc = V.scores("gaussian", a[te], m[te], b[te], sub.loc[te, "return_price"].to_numpy(), sub.loc[te, "market"].to_numpy())
            sc["p_boot"] = pit_p(sc.pop("pit"), sub.loc[te, "market"].to_numpy(), sub.loc[te, "Date"].to_numpy())
            scores.append(dict(variant=v, window="2020-01..2025-06", **sc))
            ad.to_csv(out / "signals" / f"{v.replace('/', '_')}_admin2.csv", index=False)
            regs += joint_regs(cfg, ad, v)
        elif v.startswith("o"):
            o = int(v[1:])
            art = V.load_art(root / MR / v)
            a, m, b, sub = V.mixture_params(art, rows)
            trn = rows[rows.Date < f"{o-2}-01-01"]
            bl = V.baselines_from(trn)
            win = ((sub.Date >= f"{o}-01-01") & (sub.Date < f"{o+3}-01-01")).to_numpy()
            y = sub.loc[win, "return_price"].to_numpy(); mkt = sub.loc[win, "market"].to_numpy()
            sc = V.scores("laplace", a[win], m[win], b[win], y, mkt)
            sc["p_boot"] = pit_p(sc.pop("pit"), mkt, sub.loc[win, "Date"].to_numpy())
            scores.append(dict(variant=v, window=f"{o}-01..{o+2}-12", **sc))
            # ARIMAX-het fitted at the same origin
            mu, s = arimax_het(rows[rows.Date < f"{o}-01-01"], sub[win], feats)
            okk = np.isfinite(mu)
            sa = V.scores("gaussian", np.ones((okk.sum(), 1)), mu[okk, None], s[okk, None], y[okk], mkt[okk])
            sa["p_boot"] = pit_p(sa.pop("pit"), mkt[okk], sub.loc[win, "Date"].to_numpy()[okk])
            scores.append(dict(variant=f"{v}_arimax_het", window=f"{o}-01..{o+2}-12", **sa))
            # out-of-sample crisis signatures in this window
            mk, _ = V.signals_from_params("laplace", a, m, b, sub, bl, ma)
            mk = mk.rename(columns={})
            crisis = pd.Series(None, index=mk.index, dtype=object)
            for cid, (s0, s1, cs) in CRISES.items():
                msk = (mk.Date >= s0) & (mk.Date <= pd.Period(s1).end_time) & mk.Country.isin(cs)
                crisis[msk] = cid
            mk["crisis"] = crisis
            nonc = mk[mk.crisis.isna() & (mk.Date < f"{o+3}-01-01")]
            for cid, (s0, s1, cs) in CRISES.items():
                c = mk[(mk.crisis == cid)]
                c_oos = c[(c.Date >= f"{o}-01-01") & (c.Date < f"{o+3}-01-01")]
                if len(c_oos) < 20:
                    continue
                for s_ in ["U", "H", "D", "kappa"]:
                    z = (c_oos[s_].mean() - nonc[s_].mean()) / nonc[s_].std()
                    sigs_oos.append(dict(origin=o, crisis=cid, signal=s_, n=len(c_oos), z_lift=z))
        else:
            raise SystemExit(f"unknown variant {v!r} (held-out markets are evaluated by the "
                             "admin2-blocked spatial holdout, scripts/analysis/34_spatial_holdout.py)")
        pd.DataFrame(scores).to_csv(out / f"comparison_density_scores{sfx}.csv", index=False)
        pd.DataFrame(regs).to_csv(out / f"comparison_variant_regressions{sfx}.csv", index=False)
        pd.DataFrame(agree).to_csv(out / f"comparison_regime_agreement{sfx}.csv", index=False)
        pd.DataFrame(sigs_oos).to_csv(out / f"comparison_oos_crisis_signatures{sfx}.csv", index=False)
    print(pd.DataFrame(scores).round(4).to_string())


if __name__ == "__main__":
    main()
