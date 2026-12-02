"""
Load and filter HFID (Household Food Insecurity Dynamics) data.

The HFID provides monthly food security indicators at the admin1/admin2
level, including IPC phase classifications and food consumption scores.
"""

from __future__ import annotations

import logging
import unicodedata
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

SAHEL_COUNTRIES = {"Burkina Faso", "Mali", "Niger"}

# Mapping from HFID country names to our panel country names
COUNTRY_MAP = {
    "Burkina Faso": "Burkina",
    "Mali": "Mali",
    "Niger": "Niger",
}


# ─────────────────────────────────────────────────────────────────────
# Mojibake fixes: UTF-8 bytes that were once re-decoded as Mac-Roman
# leave a trail of characters like "√©" instead of "é".  We map the
# common patterns back to their intended Latin characters BEFORE
# NFKD-normalising, so admin names like "Kantch√©", "Boulkiemd√â",
# "Comm√éune" are harmonised with HFID's clean GADM names.
#
# The mapping is two-character combinations → single Latin letter
# (case-preserving where possible).  Comprehensive enough for the
# Sahel admin2 mismatches we've observed; extend if needed.
# ─────────────────────────────────────────────────────────────────────
_MOJIBAKE_FIXES = {
    "√á": "C",  "√ß": "c",
    "√â": "E",  "√©": "e",  "√®": "e",  "√ª": "e",
    "√Å": "A",  "√°": "a",  "√†": "a",  "√¢": "a",
    "√é": "I",  "√Æ": "i",  "√Ø": "i",  "√ì": "I",
    "√î": "O",  "√¥": "o",  "√ñ": "O",
    "√ô": "U",  "√∫": "u",  "√π": "u",
    "√ë": "N",  "√±": "n",
}


def _fix_mojibake(text: str) -> str:
    """Undo common UTF-8 → Mac-Roman → re-encoded mojibake patterns.

    Applied before NFKD normalisation so that corrupted accented
    characters (e.g., "√©" in "Kantch√©") map to their intended
    base letters the same way true accented characters do.
    """
    for bad, good in _MOJIBAKE_FIXES.items():
        if bad in text:
            text = text.replace(bad, good)
    return text


# Explicit mapping for admin2 names that differ between our WFP-
# derived panel (test_df) and the GADM-based HFID.  The KEY is the
# NORMALISED name used in test_df (after mojibake fix + NFKD + upper);
# the VALUE is the NORMALISED name used in HFID.  Both must match
# post-normalisation for the merge to succeed.
#
# Mapping philosophy — three tiers:
#   (a) Spelling variants: same geographic unit, different transliteration
#       (e.g., "DOUTCHI" vs "DOGON-DOUTCHI", "GUIDAN ROUMJI" vs "GROUMDJI")
#   (b) Commune → historical department:  WFP market data uses post-2011
#       commune names; GADM / HFID uses pre-2011 ~36-department admin2.
#       These mappings lift the commune up to its parent department.
#       The food-security reading for the department will reflect the
#       wider area, so MDN-vs-ground-truth correlations for these
#       markets will be attenuated relative to tighter spatial matches.
#   (c) Unmapped: no reasonable aggregate equivalent in HFID admin2.
#
_ADMIN2_ALIAS_TEST_TO_HFID = {
    # Niger — spelling variants (tier a)
    "DOUTCHI":       "DOGON-DOUTCHI",
    "TCHINTABARA":   "TCHIN-TABARADE",
    "GUIDAN ROUMJI": "GROUMDJI",
    # Niger — commune → parent department (tier b)
    "DUNGASS":       "MAGARIA",   # Dungass commune ∈ Magaria dept
    "KANTCHE":       "MATAMEYE",  # Kantché commune ∈ Matameye dept
    "TAGAZAR":       "OUALLAM",   # Tagazar commune ∈ Ouallam dept
    "TAKIETA":       "MIRRIAH",   # Takieta commune ∈ Mirriah dept
    # Niger — unmapped (tier c):  TILLABERI commune does not map
    # cleanly to any HFID admin2 (the HFID snapshot does not include a
    # "Tillabéri" department at admin2 level in our data range).
}


def _normalize_admin_name(name: str) -> str:
    """
    Normalise admin names for matching:
        (1) fix mojibake (UTF-8-as-Mac-Roman corruption patterns)
        (2) NFKD decompose & strip combining (accent) marks
        (3) strip whitespace, uppercase
        (4) apply explicit test_df → HFID alias map
    """
    if pd.isna(name):
        return ""
    s = _fix_mojibake(str(name))
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.strip().upper()
    return _ADMIN2_ALIAS_TEST_TO_HFID.get(s, s)


def load_hfid(path: Path) -> pd.DataFrame:
    """
    Load HFID data, filter to Sahel countries, and parse dates.

    Returns
    -------
    pd.DataFrame with columns including:
        year_month, Country, ADMIN1, ADMIN2, admin1_norm, admin2_norm,
        ipc_phase_fews, fcs_rt mean, rcsi_rt mean, etc.
    """
    logger.info("Loading HFID from %s", path)
    df = pd.read_csv(path)

    # Filter to Sahel
    df = df[df["ADMIN0"].isin(SAHEL_COUNTRIES)].copy()
    logger.info("HFID Sahel subset: %d rows", len(df))

    # Map country names
    df["Country"] = df["ADMIN0"].map(COUNTRY_MAP)

    # Parse year-month
    df["year_month_dt"] = pd.to_datetime(df["year_month"], format="%Y-%m")
    df["Year"] = df["year_month_dt"].dt.year
    df["Month"] = df["year_month_dt"].dt.month

    # Normalize admin names for matching
    df["admin1_norm"] = df["ADMIN1"].apply(_normalize_admin_name)
    df["admin2_norm"] = df["ADMIN2"].apply(_normalize_admin_name)

    # Binary crisis indicators are computed downstream per-outcome
    # where multiple definitions (FEWS / IPC-CH) are compared
    # side-by-side.  A convenience `ipc_crisis` column based on
    # ipc_phase_fews (phase >= 3) is also exposed, preserving NaN where
    # no assessment is available.
    import numpy as np  # local import to keep top-of-file minimal
    df["ipc_crisis"] = np.where(
        df["ipc_phase_fews"].isna(),
        np.nan,
        (df["ipc_phase_fews"] >= 3).astype(float),
    )

    logger.info("HFID date range: %s to %s", df["year_month"].min(), df["year_month"].max())
    logger.info("HFID countries: %s", df["Country"].value_counts().to_dict())

    return df
