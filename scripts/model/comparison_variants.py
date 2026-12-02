"""MDN comparison-model variants: feature definitions and quick refits.

Defines the neighbour-lag feature set (``NN``) and ``geo_neighbour_features``,
which rebuilds the neighbour-lag features from market coordinates; both are
used by train_comparison_model.py and by the comparison-model analyses
(scripts/analysis/32-33).  Run as a script, it refits each variant once with
the trial-94 hyperparameters and the protocol in
src/sahel_signals/regional/variants.py (no hyperparameter search; the full
protocol is in train_comparison_model.py):

  base     K=4, paper features           (protocol-matched comparator)
  K1       K=1 single Laplace
  nn0      no neighbour-market lags
  nn1      nearest neighbour only
  o2011 / o2014 / o2017   rolling origins: train to origin-3y, validate
                          on the next 2y, test on the following 3y
  fold0..fold4            market holdout: 5 market folds (stratified by
                          country); train on 4 folds, evaluate on the 5th
Outputs: models_quick_refits/<variant>/ (model + info.json)

Run:  uv run python scripts/model/comparison_variants.py base K1 ...
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from sahel_signals.gpu_setup import configure_device
configure_device()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sahel_signals.config import load_config  # noqa: E402
from sahel_signals.regional import variants as V  # noqa: E402

NN = [f"lag{l}_return_price_nearest_market_{k}" for k in (1, 2, 3) for l in (1, 2)]


def geo_neighbour_features(df, within_country=False, k=3, max_km=None, nb_ids=None):
    """Rebuild the 6 neighbour-lag features from market coordinates with the
    paper's construction (neighbour price forward-filled, deflated by the own
    market's CPI, log return within market, lags 1-2).
    within_country=True keeps only same-country markets (borders cut household
    access).  nb_ids (dict market -> list) overrides the distance ranking
    (used for travel-time neighbours)."""
    from math import radians, sin, cos, atan2, sqrt
    co = df.groupby("market")[["Country", "latitude", "longitude"]].first()

    def hav(a, b):
        la1, lo1, la2, lo2 = map(radians, (a.latitude, a.longitude, b.latitude, b.longitude))
        h = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
        return 2 * 6371.0 * atan2(sqrt(h), sqrt(1 - h))
    if nb_ids is None:
        nb_ids = {}
        for m, a in co.iterrows():
            c = [(hav(a, b), o) for o, b in co.iterrows() if o != m
                 and (not within_country or b.Country == a.Country)]
            c = sorted(c)
            nb_ids[m] = [o for d, o in c[:k] if max_km is None or d <= max_km]
    w = (df.pivot_table(index="Date", columns="market", values="price").sort_index().ffill())
    out = df.sort_values(["Country", "market", "Date"]).copy()
    for j in range(k):
        nbp = np.array([w.at[d, nb_ids[m][j]] if j < len(nb_ids[m]) else np.nan
                        for m, d in zip(out.market, out.Date)], dtype=float)
        rp = pd.Series(nbp / out["CPI"].to_numpy(), index=out.index)
        ret = rp.groupby([out.Country, out.market]).transform(lambda x: np.log(x / x.shift(1)))
        for L in (1, 2):
            col = f"lag{L}_return_price_nearest_market_{j+1}"
            out[col] = ret.groupby([out.Country, out.market]).shift(L).fillna(0.0) if True else None
    return out.loc[df.index], nb_ids


def main():
    cfg = load_config()
    root = Path(cfg.root)
    hp = V.hparams94(cfg)
    rows = V.all_rows(cfg)
    feats = [f for f in cfg.all_features if f in rows.columns]
    num = [f for f in cfg.numeric_features if f in feats]
    target = "return_price"
    rows = rows.dropna(subset=[target]).copy()
    tr = rows[rows.orig_split == "train"]; va = rows[rows.orig_split == "validation"]
    outdir = root / "models_quick_refits"
    todo = sys.argv[1:] or ["base", "K1", "nn0", "nn1", "o2011", "o2014", "o2017"] + [f"fold{i}" for i in range(5)]
    for v in todo:
        t0 = time.time()
        f, K, a, b = feats, 4, tr, va
        if v == "K1":
            K = 1
        elif v == "nn0":
            f = [x for x in feats if x not in NN]
        elif v == "nn1":
            f = [x for x in feats if x not in NN[2:]]
        elif v.startswith("o"):
            o = int(v[1:])
            a = rows[rows.Date < f"{o-2}-01-01"]
            b = rows[(rows.Date >= f"{o-2}-01-01") & (rows.Date < f"{o}-01-01")]
        elif v.startswith("fold"):
            i = int(v[4:])
            mk = rows[["Country", "market"]].drop_duplicates().sort_values(["Country", "market"]).reset_index(drop=True)
            mk["fold"] = mk.groupby("Country").cumcount() % 5
            held = set(mk.loc[mk.fold == i, "market"])
            a = tr[~tr.market.isin(held)]; b = va[~va.market.isin(held)]
        a = a.dropna(subset=f); b = b.dropna(subset=f)
        art = V.fit_mdn(a, b, f, [x for x in num if x in f], target, K, hp)
        art["info"]["variant"] = v
        art["info"]["seconds"] = time.time() - t0
        V.save_art(art, outdir / v)
        print(v, art["info"], flush=True)


if __name__ == "__main__":
    main()
