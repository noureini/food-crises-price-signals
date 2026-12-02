"""
Deterministic calendar features for Sahel millet price forecasting.

Two feature families produced, both fully deploy-ready (computed from
(Year, Month) alone, no external data dependencies):

1. Ramadan indicator  `is_ramadan`
   Binary flag for months in which any part of Ramadan falls.
   Source: astronomical tables for 2003-2030.  Demand-side shock:
   household food spending rises during the pre-iftar weeks.

2. Sahel millet harvest phase  `season_phase`
   4-way categorical over the annual millet cycle in Burkina / Mali
   / Niger, following FAO Crop Calendar for Sahelian millet:

        Phase        Months          Price dynamic
        ────────────────────────────────────────────────────────
        lean         Jun – Aug       Stocks depleted; highest prices
        harvest      Sep – Nov       New harvest hits markets
        post_harvest Dec – Feb       Stocks built; lowest prices
        planting     Mar – May       Growing-season starting

Encoding: 3 one-hot dummies (lean, harvest, post_harvest),
``planting`` is the reference category (all three = 0).

Reference:
- FAO Crop Calendar Sahel: https://www.fao.org/giews/countrybrief/
- Gilbert et al. 2017 *Food Policy*, "Food price seasonality in Africa"

Run
---
uv run python -m sahel_signals.data.calendar_features
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from sahel_signals.config import load_config, setup_logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Ramadan start dates (UTC), hand-tabulated from astronomical sources.
# Each year lists (start_date, end_date) for Ramadan.  Dates from
# ummah.com / US Naval Observatory tables.
# Used only for computing which Gregorian (Year, Month) a Ramadan month
# overlaps — robust to typical ±1-day calendar ambiguity.
# ─────────────────────────────────────────────────────────────────────
RAMADAN_WINDOWS = [
    ("2003-10-27", "2003-11-25"),
    ("2004-10-15", "2004-11-13"),
    ("2005-10-04", "2005-11-02"),
    ("2006-09-24", "2006-10-23"),
    ("2007-09-13", "2007-10-12"),
    ("2008-09-01", "2008-09-30"),
    ("2009-08-22", "2009-09-20"),
    ("2010-08-11", "2010-09-09"),
    ("2011-08-01", "2011-08-30"),
    ("2012-07-20", "2012-08-18"),
    ("2013-07-09", "2013-08-07"),
    ("2014-06-28", "2014-07-27"),
    ("2015-06-18", "2015-07-17"),
    ("2016-06-06", "2016-07-05"),
    ("2017-05-27", "2017-06-24"),
    ("2018-05-16", "2018-06-14"),
    ("2019-05-06", "2019-06-04"),
    ("2020-04-24", "2020-05-23"),
    ("2021-04-13", "2021-05-12"),
    ("2022-04-02", "2022-05-01"),
    ("2023-03-23", "2023-04-21"),
    ("2024-03-11", "2024-04-09"),
    ("2025-03-01", "2025-03-30"),
    ("2026-02-18", "2026-03-19"),
    ("2027-02-08", "2027-03-09"),
    ("2028-01-28", "2028-02-26"),
    ("2029-01-16", "2029-02-14"),
    ("2030-01-06", "2030-02-04"),
]


# ─────────────────────────────────────────────────────────────────────
# Sahel millet harvest phase
# ─────────────────────────────────────────────────────────────────────
# Annual cycle for Sahelian pearl millet:
#   Mar–May planting → Jun–Aug growing + lean season
#                   → Sep–Nov harvest → Dec–Feb post-harvest
#
# The lean season (Jun–Aug) coincides with the growing season: household
# stocks from the previous harvest are depleted, but the new harvest is
# not yet on the market.  This is when millet prices peak across the
# Sahel (see Gilbert et al. 2017 Food Policy).
#
# The "planting" phase (Mar–May) is set as the REFERENCE category:
#   is_lean = is_harvest = is_post_harvest = 0 → planting implicitly.
# Parsimonious 3-dummy encoding avoids perfect collinearity.
MONTH_TO_PHASE = {
    # Jan-Feb: post-harvest (lowest prices)
    1: "post_harvest", 2: "post_harvest",
    # Mar-May: planting (reference)
    3: "planting", 4: "planting", 5: "planting",
    # Jun-Aug: lean season (peak prices)
    6: "lean", 7: "lean", 8: "lean",
    # Sep-Nov: harvest (prices falling)
    9: "harvest", 10: "harvest", 11: "harvest",
    # Dec: post-harvest begins
    12: "post_harvest",
}


# ─────────────────────────────────────────────────────────────────────
# Feature computation
# ─────────────────────────────────────────────────────────────────────

def compute_is_ramadan(periods: pd.Series) -> pd.Series:
    """
    Binary flag: does Ramadan (any part of it) fall in this (year, month)?

    Parameters
    ----------
    periods : pd.Series of datetime64[ns]
        First-day-of-month dates (or any date within the month).

    Returns
    -------
    pd.Series of int, same index.
    """
    periods = pd.to_datetime(periods)
    month_start = periods.dt.to_period("M").dt.start_time
    month_end   = periods.dt.to_period("M").dt.end_time

    windows = [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in RAMADAN_WINDOWS]
    out = pd.Series(0, index=periods.index, dtype=int)
    for start, end in windows:
        # Month overlaps Ramadan if month_end >= ramadan_start AND
        # month_start <= ramadan_end.
        mask = (month_end >= start) & (month_start <= end)
        out.loc[mask] = 1
    return out.rename("is_ramadan")


def compute_season_phase(periods: pd.Series) -> pd.DataFrame:
    """
    Three one-hot dummies for Sahel millet harvest phase:
      is_lean, is_harvest, is_post_harvest
    (planting is the implicit reference — all three = 0.)

    Returns a DataFrame with 3 columns.
    """
    months = pd.to_datetime(periods).dt.month
    phase = months.map(MONTH_TO_PHASE)
    out = pd.DataFrame({
        "is_lean":         (phase == "lean").astype(int),
        "is_harvest":      (phase == "harvest").astype(int),
        "is_post_harvest": (phase == "post_harvest").astype(int),
    })
    return out


# ─────────────────────────────────────────────────────────────────────
# Orchestration — build a full (Year, Month) × features table
# ─────────────────────────────────────────────────────────────────────

def build_calendar_table(
    start_year: int = 2003, end_year: int = 2030,
) -> pd.DataFrame:
    """
    Pre-compute calendar features for every (Year, Month) in the range.
    Output can then be left-joined onto the panel by (Year, Month).
    """
    periods = pd.date_range(
        f"{start_year}-01-01", f"{end_year}-12-01", freq="MS",
    )
    df = pd.DataFrame({"period": periods})
    df["Year"]  = df["period"].dt.year
    df["Month"] = df["period"].dt.month

    df["is_ramadan"] = compute_is_ramadan(df["period"]).values
    phase = compute_season_phase(df["period"])
    df = pd.concat([df, phase.reset_index(drop=True)], axis=1)

    return df[["Year", "Month", "is_ramadan",
               "is_lean", "is_harvest", "is_post_harvest"]]


def build_all(cfg=None) -> pd.DataFrame:
    """Top-level entry point — writes the calendar table to interim/."""
    if cfg is None:
        cfg = load_config()
    out = build_calendar_table()
    save_path = Path(cfg.paths.interim.market_calendar)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(save_path, index=False)
    logger.info("Saved %d-row calendar table to %s", len(out), save_path)

    print("\n" + "=" * 64)
    print("Calendar features — one-time build (2003-2030)")
    print("=" * 64)
    print(f"  Rows: {len(out)}")
    print(f"  Ramadan months: {out['is_ramadan'].sum()} / {len(out)}")
    for col in ["is_lean", "is_harvest", "is_post_harvest"]:
        print(f"  {col:<20s}: {out[col].sum()} / {len(out)}")
    print(f"  (planting is reference = all 3 dummies == 0)")
    print(f"\n  → {save_path}")
    return out


def main():
    setup_logging()
    build_all()


if __name__ == "__main__":
    main()
