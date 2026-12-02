"""Household associations across density models, Tables S24-S26: every
density model at the region level, with the region-pooling rule of script 26.

For each retrained model, this script computes the region-month signals from
the equal-weight mixture of the region's market forecasts (the rule of
script 26 / region.py) and estimates the main-text designs:

  * one signal at a time (Table 2 design), mean rCSI, h = 1-4;
  * the four signals jointly (Table 1, Path B), h = 1-4.

Usage:
    COMPARISON_MODELS_ROOT=models/comparison uv run python scripts/analysis/33_comparison_model_regressions.py [variants...]
Variants: paper, K1, nn0, nn1,
hav3, cty3, tt3, ttc3, arimax_het (default: all).  arimax_het is the
heteroskedastic Gaussian ARIMAX of script 32, fitted on train + validation rows.  One CSV per variant:
outputs/intermediate/comparison_regressions/<variant>.csv; merged file comparison_region_regressions.csv.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

from sahel_signals.config import load_config
from sahel_signals.regional import estimate as E
from sahel_signals.regional import inference as I
from sahel_signals.regional import region as R
from sahel_signals.regional import variants as V

SIG = ["U_a", "H_a", "D_a", "kappa_a"]
MR = os.environ.get("COMPARISON_MODELS_ROOT", "models/comparison")
ALL = ["paper", "K1", "nn0", "nn1",
       "hav3", "cty3", "tt3", "ttc3", "arimax_het"]
B = 9999


def model_dir(root, v):
    if v == "paper":
        return None
    return root / MR / v


def fit_and_write(cfg, ad, v, f):
    sig = ad.rename(columns={"admin2_norm": "region"})
    sig["Date"] = pd.to_datetime(sig["Date"])
    D = R.build(cfg, sig).dropna(subset=SIG)
    W = I.draw_weights(D["ent_cl"].nunique(), B, 41)
    res = []
    for k in range(4):
        y, prev = f"y_mean_{k}", f"rcsi_mean_lead_{k}"
        for x in SIG:
            r = E.fit(D, y, [x], wcb=[x], keep=SIG, weights=W, prev=prev)
            res.append(dict(variant=v, spec="single", h=k + 1, var=x, b=r["b"][x], p_wcb=r["wcb"][x],
                            me_wsd_pp=100 * r["me_wsd"][x], n=r["n"], n_cl=r["n_cl"]))
        r = E.fit(D, y, SIG, wcb=SIG, keep=SIG, weights=W, prev=prev)
        for x in SIG:
            res.append(dict(variant=v, spec="joint", h=k + 1, var=x, b=r["b"][x], p_wcb=r["wcb"][x],
                            me_wsd_pp=100 * r["me_wsd"][x], n=r["n"], n_cl=r["n_cl"]))
    pd.DataFrame(res).to_csv(f, index=False)


def main():
    cfg = load_config()
    root = Path(cfg.root)
    out = root / "outputs/intermediate/comparison_regressions"
    out.mkdir(parents=True, exist_ok=True)
    rows = V.all_rows(cfg).dropna(subset=["return_price"])
    tr = rows[rows.orig_split == "train"]
    base_lines = V.baselines_from(tr)
    trva = rows[rows.orig_split.isin(["train", "validation"])]
    feats = [f for f in cfg.all_features if f in rows.columns]
    mu = R.market_units(cfg)
    reg_map = mu[["Country", "market", "Date"]].assign(admin2=mu["region"])
    for v in (sys.argv[1:] or ALL):
        f = out / f"{v}.csv"
        if f.exists():
            print("skip", v)
            continue
        print("====", v, flush=True)
        if v == "arimax_het":
            import numpy as np
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "comparison_model_scores", root / "scripts/analysis/32_comparison_model_scores.py")
            scores = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(scores)
            arimax_het = scores.arimax_het
            mu_, s_ = arimax_het(trva, rows, feats)
            ok = np.isfinite(mu_) & np.isfinite(s_)
            sub = rows[ok].reset_index(drop=True)
            keep = (pd.to_datetime(sub["Date"]) >= "2020-01-01").to_numpy()
            sub = sub[keep].reset_index(drop=True)
            mu_, s_ = mu_[ok][keep], s_[ok][keep]
            _, ad = V.signals_from_params("gaussian", np.ones((len(mu_), 1)), mu_[:, None], s_[:, None],
                                          sub, base_lines, reg_map)
            fit_and_write(cfg, ad, v, f)
            continue
        d = model_dir(root, v)
        art = V.s07().load_mdn(cfg, 1) if d is None else V.load_art(d)
        allr = rows
        if v in ("hav3", "cty3", "tt3", "ttc3"):
            sys.path.insert(0, str(root / "scripts/model"))
            from comparison_variants import geo_neighbour_features
            nb = None
            if v in ("tt3", "ttc3"):
                tt = pd.read_csv(root / "data/derived/market_travel_time.csv")
                tt = tt[tt.from_market != tt.to_market]
                if v == "ttc3":
                    tt = tt[tt.from_country == tt.to_country]
                nb = {m: list(g.sort_values(["minutes", "km_great_circle"]).to_market.head(3))
                      for m, g in tt.groupby("from_market")}
            allr, _ = geo_neighbour_features(rows, within_country=(v == "cty3"), nb_ids=nb)
        a, m, b, sub = V.mixture_params(art, allr)
        keep = (pd.to_datetime(sub["Date"]) >= "2020-01-01").to_numpy()
        sub = sub[keep].reset_index(drop=True)
        _, ad = V.signals_from_params("laplace", a[keep], m[keep], b[keep], sub, base_lines, reg_map)
        fit_and_write(cfg, ad, v, f)
    fs = sorted(out.glob("*.csv"))
    pd.concat([pd.read_csv(x) for x in fs]).to_csv(root / "outputs/intermediate/comparison_region_regressions.csv", index=False)
    print("merged", len(fs))


if __name__ == "__main__":
    main()
