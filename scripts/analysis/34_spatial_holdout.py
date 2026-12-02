"""Spatial holdout, Tables S29 and S30: the Fig. 2 density evaluation under a
spatial + temporal split.

The paper's evaluation (scripts/analysis/06, Fig. 2, Tables S5-S6) trains on
all markets in 2003-2019 and tests on the SAME markets in 2020-2025: it
assesses how well each method forecasts next month's price-return
distribution in markets it was trained on.  This script repeats that
evaluation on a split that also holds out markets, to assess how well each
method forecasts next month's price-return distribution in markets it has
NEVER seen.

Split (src/sahel_signals/regional/spatial.py), three disjoint groups of
markets by whole admin2 unit:
  training     ~60 % of markets   Apr 2003 - Jan 2017
  validation   ~20 % of markets   Feb 2017 - Dec 2019
  test         ~20 % of markets   Jan 2020 - Jun 2025 (same window as Fig. 2)
Neighbour inputs are constructed so that no price of a held-out market enters
the data of an earlier stage.

Every method is retrained on this split, as in the paper:
  * MDN            the paper's full protocol (scripts/model/train_comparison_models.sh
                   spatial): 100-trial search fitted on the training set and
                   selected on the validation set, knee of the NLL-MMD Pareto
                   front, refit on training + validation;
  * ARIMAX-homo,   the two Fig. 2 benchmarks, fitted on training + validation
    ARIMAX-het     with the same inputs and the ARMA order selected on them
                   (as in script 06).
All three are scored on the test markets as in Fig. 2: mean NLL, CRPS, panel
MCB, PIT calibration test (panel block bootstrap), Diebold-Mariano tests of
the MDN against each benchmark (monthly mean NLL differential), and scores
by distance from each test market to the nearest training or validation
market.

Output: outputs/intermediate/spatial_holdout_scores.csv, spatial_holdout_by_distance.csv,
        spatial_holdout_split.csv (market -> group, distance)
Run (after training): SPATIAL_MODELS_ROOT=models/comparison uv run python scripts/analysis/34_spatial_holdout.py
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from sahel_signals.gpu_setup import configure_device
configure_device()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats as st  # noqa: E402
from scipy.stats import norm  # noqa: E402

from sahel_signals.config import load_config  # noqa: E402
from sahel_signals.evaluation import density_metrics as dm  # noqa: E402
from sahel_signals.models.arimax_baseline import (  # noqa: E402
    PooledARIMAXGaussian, PooledARIMAXHeteroskedasticGaussian, select_arma_order)
from sahel_signals.regional import spatial as SP, variants as V  # noqa: E402

MR = os.environ.get("SPATIAL_MODELS_ROOT", "models/comparison")
HERE = Path(__file__).resolve().parent
KEY = ["Country", "market", "Date"]


def _scores_module():
    spec = importlib.util.spec_from_file_location("comparison_model_scores", HERE / "32_comparison_model_scores.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _frame(sub, nll, crps, pit):
    return pd.DataFrame({"Country": sub["Country"].to_numpy(), "market": sub["market"].to_numpy(),
                         "Date": pd.to_datetime(sub["Date"]).to_numpy(),
                         "nll": nll, "crps": crps, "pit": np.clip(pit, 1e-6, 1 - 1e-6)})


def score_mdn(art, df):
    a, m, b, sub = V.mixture_params(art, df)
    y = sub["return_price"].to_numpy()
    return _frame(sub, dm._laplace_mixture_nll(a, m, b, y),
                  dm._laplace_mixture_crps_mc(a, m, b, y, n_samples=400, seed=11),
                  dm._laplace_mixture_pit(a, m, b, y))


def score_arimax(model, df, features):
    sub = df.dropna(subset=features + ["return_price"]).reset_index(drop=True)
    d = model.predict_density(sub)
    mu, s = np.asarray(d.mu, float), np.asarray(d.sigma, float)
    y = sub["return_price"].to_numpy(float)
    return _frame(sub, -norm.logpdf(y, mu, s), dm._gaussian_crps(mu, s, y), norm.cdf(y, mu, s))


def dm_test(diff: pd.Series):
    """Diebold-Mariano on a monthly series of mean loss differentials
    (Newey-West, lag 1).  Negative statistic: first model better."""
    d = diff.to_numpy(float); T = len(d); e = d - d.mean()
    s = np.mean(e ** 2) + 2 * 0.5 * np.mean(e[1:] * e[:-1])
    stat = d.mean() / np.sqrt(s / T)
    return float(stat), float(2 * st.t.sf(abs(stat), T - 1))


def main():
    cfg = load_config(); root = Path(cfg.root)
    out = root / "outputs/intermediate"; out.mkdir(parents=True, exist_ok=True)
    SC = _scores_module()
    S06 = V._load_script("06_fig2_density_benchmark")
    rows = V.all_rows(cfg).dropna(subset=["return_price"])
    train, valid, test, m = SP.split_data(cfg, rows)
    art = V.load_art(root / MR / "spatial")
    feats = art["features"]
    trva = pd.concat([train, valid]).dropna(subset=feats + ["return_price"])
    order = select_arma_order(trva, target_col="return_price", features=feats)
    homo = PooledARIMAXGaussian(order=order)
    homo.fit(trva, horizon=1, target_col="return_price", features=feats)
    het = PooledARIMAXHeteroskedasticGaussian(order=order)
    het.fit(trva, horizon=1, target_col="return_price", features=feats)
    sc = {"MDN": score_mdn(art, test),
          "ARIMAX-homo": score_arimax(homo, test, feats),
          "ARIMAX-het": score_arimax(het, test, feats)}
    common = sc["MDN"][KEY]
    for s in sc.values():
        common = common.merge(s[KEY], on=KEY)
    sc = pd.concat([s.merge(common, on=KEY).assign(model=k) for k, s in sc.items()], ignore_index=True)
    dist = SP.distance_to_known(m)
    sc["km_to_training"] = sc["market"].map(dist)
    res = []
    for name, g in sc.groupby("model", sort=False):
        res.append(dict(model=name, NLL=g["nll"].mean(), CRPS=g["crps"].mean(),
                        MCB_panel=S06._mean_ecdf_deviation(g["pit"].to_numpy(), g["market"].to_numpy()),
                        PIT_p=SC.pit_p(g["pit"].to_numpy(), g["market"].to_numpy(), g["Date"].to_numpy()),
                        n=len(g), n_markets=g["market"].nunique(), arma_order=str(order)))
    res = pd.DataFrame(res)
    w = sc.pivot_table(index=["market", "Date"], columns="model", values="nll").reset_index()
    for b in ("ARIMAX-homo", "ARIMAX-het"):
        stat, p = dm_test((w["MDN"] - w[b]).groupby(w["Date"]).mean())
        res.loc[res.model == "MDN", f"DM_vs_{b}"] = stat
        res.loc[res.model == "MDN", f"DM_p_vs_{b}"] = p
    res.to_csv(out / "spatial_holdout_scores.csv", index=False)
    bands = pd.cut(sc["km_to_training"], [-1, 50, 100, 200, 1e4],
                   labels=["<=50 km", "50-100 km", "100-200 km", ">200 km"])
    bd = (sc.groupby([bands, "model"], observed=True)
            .agg(NLL=("nll", "mean"), CRPS=("crps", "mean"), n=("nll", "size"), markets=("market", "nunique"))
            .reset_index())
    bd.to_csv(out / "spatial_holdout_by_distance.csv", index=False)
    sp = m.assign(km_to_training=m["market"].map(dist))
    sp.to_csv(out / "spatial_holdout_split.csv", index=False)
    with pd.option_context("display.width", 220):
        print(sp.groupby(["group", "Country"]).size().unstack(fill_value=0))
        print(f"rows: train {len(train)}, validation {len(valid)}, test {len(common)}")
        print(res.round(4).to_string(index=False))
        print(bd.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
