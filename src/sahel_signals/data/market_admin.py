"""One verified market -> admin1 / admin2 map.

``data/reference/market_admin.csv`` holds, for each of the 57 panel markets,
its admin1 and admin2 in WFP spelling, the source and, for the four markets
on which the processed panel and the raw WFP files disagreed (Dori, Sabon
Machi, Tounfafi, Ouagadougou), the evidence for the choice.  Script 07
(``load_market_admin2``), script 14 (``aggregate_to_admin2``) and
``sahel_signals.regional.region.market_units`` (through script 07) all read
this table, so
every admin2 analysis uses the same map.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from sahel_signals.data.load_hfid import _normalize_admin_name


def load_market_admin(cfg) -> pd.DataFrame:
    """Columns Country, market, admin1, admin2, admin2_norm."""
    t = pd.read_csv(Path(cfg.root) / "data/reference/market_admin.csv")
    if t.duplicated(["Country", "market"]).any():
        raise ValueError("market_admin.csv: duplicated (Country, market)")
    t["admin2_norm"] = t["admin2"].apply(_normalize_admin_name)
    return t[["Country", "market", "admin1", "admin2", "admin2_norm"]]
