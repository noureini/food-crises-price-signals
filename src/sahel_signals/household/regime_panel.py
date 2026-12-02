"""Helpers shared by the household-coping regressions.

Admin2-month regime panel: density signals and rolling moments, with
quadrant thresholds fixed at within-country training+validation medians
(used by scripts/analysis/20, 21 and 29: Table S14, Fig. S6, Table S34).
"""

from __future__ import annotations


from pathlib import Path


import pandas as pd


from sahel_signals.household import rolling as s65


TRAIN_SPLITS = ("train", "validation")


def train_medians(full: pd.DataFrame, cols) -> dict:
    """Within-country medians computed on the TRAINING+VALIDATION rows.

    This is the paper's regime taxonomy rule (Fig. 4, Fig. S8; scripts/analysis/
    11 and 12): thresholds are fixed on the pre-test window and
    then applied out of sample.  Computing them on the test window instead
    would let the classification peek at the evaluation period.
    """
    tr = full[full["split"].isin(TRAIN_SPLITS)]
    # Per-column dropna (not a joint one) so the (D_a, H_a) medians match
    # scripts/analysis/14_path_a_exceedance.py exactly: that script conditions only on
    # D_a/H_a being observed, not on the rolling moments also being available.
    return {c: tr.dropna(subset=[c]).groupby("Country")[c].median() for c in cols}


def apply_quad(df: pd.DataFrame, med: dict, xcol: str, ycol: str) -> pd.Series:
    """Quadrant 0..3 using fixed within-country training medians.

    `>=` (not `>`) matches the regime taxonomy of Fig. 4 and Fig. S8, which
    assigns the median itself to the ``high'' side."""
    xhi = (df[xcol] >= df["Country"].map(med[xcol])).astype(int)
    yhi = (df[ycol] >= df["Country"].map(med[ycol])).astype(int)
    return (xhi * 2 + yhi).astype(int)


def _roll_to_admin2(mp: pd.DataFrame) -> pd.DataFrame:
    """Admin2-month rolling moments over ALL splits: the training rows are
    needed to freeze the quadrant thresholds before the evaluation window."""
    mp = s65.compute_rolling_stats(mp.copy(), window=12)
    mp["Date"] = pd.to_datetime(mp["Date"])
    return (mp.groupby(["Country", "admin2_norm", "Date"])[["r_std", "r_kurt"]]
              .mean().reset_index())


def build_panel(cfg, mp0: pd.DataFrame) -> pd.DataFrame:
    """FULL admin2-month panel (ALL splits) with density signals and rolling
    moments.  Callers freeze the quadrant thresholds on train+validation and
    then restrict the analysis to test+extended."""
    root = Path(cfg.root)
    sig = pd.read_csv(root / "outputs/tables/food_price_signals_admin2_by_month.csv")
    sig["Date"] = pd.to_datetime(sig["Date"])
    roll = _roll_to_admin2(mp0)
    # NOT dropna'd here: `train_medians` needs the widest per-column support
    # (scripts/analysis/14 (Path A) conditions only on D_a/H_a). Callers drop
    # for the analysis.
    return sig.merge(roll, on=["Country", "admin2_norm", "Date"], how="left")
