"""Helpers shared by the household-coping regressions.

Historical-novelty exposure (pre-test admin2 mean of the regime distance D)
used in the admin2 exposure design (scripts/analysis/17, Table S13).
"""

from __future__ import annotations


import pandas as pd


def build_novelty_exposure(admin2_signals: pd.DataFrame) -> pd.DataFrame:
    """AE_nov = admin2 mean of regime-distance D over the PRE-TEST window
    ('historical D'), z-scored across admin2."""
    s = admin2_signals.copy()
    if "split" in s.columns:
        pre = s[s["split"].isin(["train", "validation", "val"])]
    else:
        pre = s[pd.to_datetime(s["Date"]) < "2020-01-01"]
    if len(pre) == 0:
        pre = s[pd.to_datetime(s["Date"]) < "2020-01-01"]
    nov = (pre.groupby(["Country", "admin2_norm"])["D_a"].mean()
              .reset_index().rename(columns={"D_a": "AE_nov"}))
    v = nov["AE_nov"]
    mu, sd = float(v.mean()), float(v.std(ddof=1))
    nov["AE_nov_z"] = (v - mu) / sd if sd > 0 else 0.0
    return nov
