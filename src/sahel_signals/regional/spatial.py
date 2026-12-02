"""Spatial + temporal split of the data (spatial holdout, Tables S29-S30).

The paper's split trains on all markets in 2003-2019 and tests on the SAME
markets in 2020-2025: it assesses how well a method forecasts next month's
price-return distribution in markets it was trained on.  This split holds out
markets as well as time, to assess how well a method -- retrained on it --
forecasts that distribution in markets it has never seen.

Three disjoint groups of markets, each used in its own period:
  training     ~60 % of markets   Apr 2003 - Jan 2017  (orig_split train)
  validation   ~20 % of markets   Feb 2017 - Dec 2019  (orig_split validation)
  test         ~20 % of markets   Jan 2020 - Jun 2025  (test + extended)
The hyperparameter search fits on the training set and selects on the
validation set (markets the model has not seen, as in the test); the final
refit uses training + validation, as for the paper's main model.

Markets are grouped by whole admin2 unit, so markets of the same city or
department are never split between groups (Bamako's 8 markets, the two
markets of Niamey, Mopti, Segou, ...).  Assignment, within each country:
admin2 units sorted by number of markets (descending, then name), each given
to the group furthest below its target share of that country's markets
(ties: training, validation, test).  Deterministic.

No price of a market enters the data before that market's group is used.
Each market's inputs include the lagged returns of its 3 nearest markets
(great-circle, across borders, the paper's rule), re-chosen here:
  * training markets:   3 nearest among training markets;
  * validation markets: 3 nearest among training markets;
  * test markets:       3 nearest among training + validation markets
                        (the markets the final model was trained on).
Neighbour features are then built as in the paper (price forward-filled
within the neighbour's series, deflated by the own market's CPI, log return,
lags 1 and 2; ``geo_neighbour_features`` in scripts/model/comparison_variants.py).

Used by: scripts/model/train_comparison_model.py (variant ``spatial``, MDN with
the full protocol) and scripts/analysis/34_spatial_holdout.py (evaluation
of the MDN and the Fig. 2 benchmarks on the test markets).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.data.load_hfid import _normalize_admin_name

SHARES = {"train": 0.6, "validation": 0.2, "test": 0.2}
N_NB = 3


def market_table(cfg) -> pd.DataFrame:
    """One row per market: Country, market, admin2_norm, latitude, longitude."""
    from sahel_signals.regional.variants import s07
    ma = s07().load_market_admin2(cfg)[["Country", "market", "admin2"]].dropna()
    ma["admin2_norm"] = ma["admin2"].apply(_normalize_admin_name)
    m = (ma.groupby(["Country", "market"])["admin2_norm"]
           .agg(lambda s: s.mode().iat[0]).reset_index())
    co = pd.read_csv(Path(cfg.root) / "data/derived/markets.csv")
    m = m.merge(co[["Country", "market", "latitude", "longitude"]], on=["Country", "market"], how="left")
    if m[["latitude", "longitude"]].isna().any().any():
        raise ValueError("markets without coordinates: "
                         f"{m.loc[m.latitude.isna(), 'market'].tolist()}")
    return m.sort_values(["Country", "market"]).reset_index(drop=True)


def assign_groups(m: pd.DataFrame) -> pd.DataFrame:
    """Add column ``group`` in {train, validation, test}, by whole admin2 unit."""
    m = m.copy()
    names = list(SHARES)
    units = (m.groupby(["Country", "admin2_norm"]).size().rename("n").reset_index()
               .sort_values(["Country", "n", "admin2_norm"], ascending=[True, False, True]))
    group_of = {}
    for c, g in units.groupby("Country", sort=True):
        total = g["n"].sum()
        load = dict.fromkeys(names, 0)
        for _, u in g.iterrows():
            deficit = {k: SHARES[k] * total - load[k] for k in names}
            best = max(names, key=lambda k: (deficit[k], -names.index(k)))
            group_of[(c, u["admin2_norm"])] = best
            load[best] += u["n"]
    m["group"] = [group_of[(c, a)] for c, a in zip(m["Country"], m["admin2_norm"])]
    return m


def haversine_km(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def _nearest(m, a, allowed, n=N_NB):
    cand = m[m["market"].isin(allowed) & (m["market"] != a["market"])]
    d = haversine_km(a["latitude"], a["longitude"], cand["latitude"].to_numpy(), cand["longitude"].to_numpy())
    return list(cand["market"].to_numpy()[np.argsort(d, kind="stable")][:n])


def neighbour_ids(m: pd.DataFrame) -> dict:
    tr = set(m.loc[m["group"] == "train", "market"])
    trva = tr | set(m.loc[m["group"] == "validation", "market"])
    return {a["market"]: _nearest(m, a, trva if a["group"] == "test" else tr) for _, a in m.iterrows()}


def distance_to_known(m: pd.DataFrame) -> pd.Series:
    """For each test market: km to the nearest training or validation market."""
    known = m[m["group"] != "test"]
    te = m[m["group"] == "test"]
    d = [haversine_km(r.latitude, r.longitude, known.latitude.to_numpy(), known.longitude.to_numpy()).min()
         for r in te.itertuples()]
    return pd.Series(d, index=te["market"].to_numpy(), name="km_to_training")


def split_data(cfg, rows: pd.DataFrame):
    """Build the neighbour features and return (train, validation, test,
    market table).  ``rows``: all splits (variants.all_rows)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "comparison_variants", Path(cfg.root) / "scripts/model/comparison_variants.py")
    CV = importlib.util.module_from_spec(spec); spec.loader.exec_module(CV)
    m = assign_groups(market_table(cfg))
    rr, _ = CV.geo_neighbour_features(rows, nb_ids=neighbour_ids(m))
    grp = rr["market"].map(dict(zip(m["market"], m["group"])))
    train = rr[(grp == "train") & (rr["orig_split"] == "train")]
    valid = rr[(grp == "validation") & (rr["orig_split"] == "validation")]
    test = rr[(grp == "test") & rr["orig_split"].isin(["test", "extended"])]
    return train, valid, test, m
