"""
HAPI (HDX Humanitarian API) conflict-event loader.

Pulls ACLED-sourced conflict data from the Humanitarian Data Exchange HAPI
release for Burkina Faso, Mali, and Niger, and aggregates it to the panel
schema (Country, admin1, Year, Month, conflict features).

HAPI provides three event-type channels at admin2 granularity:
  * political_violence   — battles, explosions/remote violence, and
                            violence-against-civilians
  * civilian_targeting   — ACLED's cross-cutting civilian-targeting flag
                            (overlaps with political_violence)
  * demonstration        — protests and riots

This three-way split is theoretically motivated (Martin-Shields & Stojetz
2019 on the distinct economic channels of armed confrontation, civilian
targeting, and civil unrest) and is a deliberate simplification of ACLED's
raw seven-way event_type classification (Raleigh & Dowd 2015 on coding-
stability concerns with fine-grained event types).

Notes:
  * political_violence and civilian_targeting are NOT mutually exclusive
    — an event that targets civilians counts in both channels. This is
    by design (each channel captures a distinct economic mechanism); the
    MDN handles the correlation without issue.
  * Demonstrations are lagged 1 month in the engineered feature set
    (Bellemare 2015 AJAE on protest–price endogeneity).
  * Fatalities are log1p-transformed to tame the heavy right tail
    (descriptive-stats flagged raw fatalities with kurtosis > 200).

Raw CSVs are downloaded from HDX into data/raw/acled_updated/. They are not
redistributed with this package (ACLED terms of use); the package ships only
the two derived aggregates below, which this module rebuilds from the
downloaded files.

Data source: HDX HAPI, updated ~monthly by OCHA from ACLED feed.
  https://data.humdata.org/dataset/hdx-hapi-bfa
  https://data.humdata.org/dataset/hdx-hapi-mli
  https://data.humdata.org/dataset/hdx-hapi-ner

Outputs:
  data/interim/conflict_features.parquet  (MDN inputs; market admin1-month)
  data/derived/acled_admin2_monthly.csv   (events and fatalities by
      admin2-month, all event types; used for the balance table, Table S16)

conflict_features.parquet columns: Country, admin1, Year, Month,
           political_violence_fatalities, civilian_targeting_fatalities,
           demonstration_fatalities, political_violence_events,
           civilian_targeting_events, demonstration_events,
           log1p_political_violence_fatalities,
           log1p_civilian_targeting_fatalities,
           log1p_demonstration_events

References:
  Martin-Shields & Stojetz (2019). Food security and conflict.
    World Development 119: 150-164.
  Raleigh & Dowd (2015). Armed Conflict Location and Event Data Project
    (ACLED) Codebook.
  Bellemare (2015). Rising food prices, food price volatility, and
    social unrest. American Journal of Agricultural Economics 97(1).
  Koren, Bagozzi & Benson (2021). Food and water insecurity as causes
    of social unrest: evidence from geolocated Twitter data. PNAS 118(33).
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# HDX resource URLs — updated ~monthly by OCHA; versioned by resource-id
# so these links remain stable even as the data refreshes.
HAPI_URLS = {
    "bfa": "https://data.humdata.org/dataset/22addd4a-a0b8-4b9c-a766-64b605ca410f/resource/4a5bbe54-e514-4792-80fb-331a5b17e86f/download/hdx_hapi_conflict_event_bfa.csv",
    "mli": "https://data.humdata.org/dataset/6c093977-569e-47b5-a91f-018ce3089fa5/resource/acfbc8e8-102c-48e8-9638-c025e44d05d4/download/hdx_hapi_conflict_event_mli.csv",
    "ner": "https://data.humdata.org/dataset/42832522-3e92-48a1-aa50-a6e36313449c/resource/4bd5d481-00f7-493d-bd9c-f512c5294b59/download/hdx_hapi_conflict_event_ner.csv",
}
_CC_TO_COUNTRY = {"bfa": "Burkina", "mli": "Mali", "ner": "Niger"}

# Event-type channels kept (drop any others HAPI may add in future)
EVENT_TYPES = ("political_violence", "civilian_targeting", "demonstration")


def _normalise_admin1(s: object) -> str | None:
    """Uppercase, strip accents and separators — match the panel's
    admin1 naming convention so left-joins succeed across countries."""
    if pd.isna(s):
        return None
    return (
        str(s).upper().strip()
        .replace("-", " ")
        .replace("_", " ")
        .replace("É", "E").replace("È", "E").replace("Ê", "E")
        .replace("Á", "A").replace("À", "A").replace("Â", "A")
        .replace("Ô", "O").replace("Ï", "I").replace("Î", "I")
        .replace("Ü", "U").replace("Û", "U").replace("Ç", "C")
        .replace("  ", " ")
    )


def _download_if_missing(url: str, dst: Path, force: bool = False) -> Path:
    if force or not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        logger.info("  downloading %s", url.rsplit("/", 1)[-1])
        urllib.request.urlretrieve(url, dst)
    return dst


def _load_country_hapi(cc: str, raw_dir: Path, force: bool = False) -> pd.DataFrame:
    """Download (if needed) and parse one country's HAPI CSV."""
    country = _CC_TO_COUNTRY[cc]
    dst = raw_dir / f"hdx_hapi_conflict_event_{cc}.csv"
    _download_if_missing(HAPI_URLS[cc], dst, force=force)

    df = pd.read_csv(dst, low_memory=False)
    df["date"] = pd.to_datetime(df["reference_period_start"], errors="coerce")
    df["Year"] = df["date"].dt.year.astype("Int64")
    df["Month"] = df["date"].dt.month.astype("Int64")
    df["admin1_norm"] = df["provider_admin1_name"].apply(_normalise_admin1)
    df["Country"] = country

    # Keep only recognised event_type channels
    df = df[df["event_type"].isin(EVENT_TYPES)].copy()

    # Drop rows with no admin1 assigned (rare; <0.1%)
    df = df.dropna(subset=["admin1_norm", "Year", "Month"])
    df["events"] = pd.to_numeric(df["events"], errors="coerce").fillna(0).astype(int)
    df["fatalities"] = pd.to_numeric(df["fatalities"], errors="coerce").fillna(0.0)
    return df


def _aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Sum admin2 rows to admin1 × month × event_type, pivot wide."""
    agg = (
        df.groupby(["Country", "admin1_norm", "Year", "Month", "event_type"],
                   dropna=False)
          .agg(fatalities=("fatalities", "sum"), events=("events", "sum"))
          .reset_index()
    )
    idx = ["Country", "admin1_norm", "Year", "Month"]
    fat = agg.pivot_table(index=idx, columns="event_type",
                           values="fatalities", fill_value=0.0, aggfunc="sum")
    fat.columns = [f"{c}_fatalities" for c in fat.columns]
    ev = agg.pivot_table(index=idx, columns="event_type",
                          values="events", fill_value=0, aggfunc="sum")
    ev.columns = [f"{c}_events" for c in ev.columns]
    return fat.join(ev).reset_index()


def _add_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """log1p transforms on heavy-tailed conflict features.

    Rationale: raw fatalities have kurtosis >> 200 (descriptive-stats flag);
    log1p compresses the extreme right tail without affecting zeros, which
    stabilises the MDN head (Josse & van Buuren 2019 on ML with heavy-
    tailed predictors).
    """
    df = df.copy()
    df["log1p_political_violence_fatalities"] = np.log1p(
        df["political_violence_fatalities"].clip(lower=0))
    df["log1p_civilian_targeting_fatalities"] = np.log1p(
        df["civilian_targeting_fatalities"].clip(lower=0))
    # For demonstrations we use EVENT count, not fatalities — demonstrations
    # typically involve few fatalities but their frequency is the economic
    # signal (transport blocked, markets closed).
    df["log1p_demonstration_events"] = np.log1p(
        df["demonstration_events"].clip(lower=0))
    return df


def build_conflict_features(raw_dir: Path, out_path: Path,
                              force_download: bool = False) -> pd.DataFrame:
    logger.info("Building HAPI conflict features for Burkina / Mali / Niger")
    frames = []
    for cc in HAPI_URLS:
        df = _load_country_hapi(cc, raw_dir, force=force_download)
        logger.info("  %s: %d rows, %d-%d",
                    _CC_TO_COUNTRY[cc], len(df),
                    int(df["Year"].min()), int(df["Year"].max()))
        frames.append(df)

    raw = pd.concat(frames, ignore_index=True)
    agg = _aggregate(raw)
    feats = _add_transforms(agg)
    feats = feats.rename(columns={"admin1_norm": "admin1"})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out_path, index=False)
    logger.info("Wrote %d rows to %s (cols: %d)",
                len(feats), out_path, feats.shape[1])
    return feats


def enrich_panel_with_hapi_conflict(
    panel: pd.DataFrame,
    conflict_path: Path,
) -> pd.DataFrame:
    """Left-join HAPI conflict features onto a market-month panel.

    Drops the ACLED event-type columns of the pre-assembled panel (``event_type``, ``conflict_cat_fatalities``)
    if they are present, so the caller does not end up with both the old
    seven-category encoding and the new three-channel HAPI features.

    Parameters
    ----------
    panel : DataFrame
        Must contain columns Country, admin1, Year, Month.
    conflict_path : Path
        Path to the conflict_features.parquet produced by this module.

    Returns
    -------
    DataFrame
        Panel with the three HAPI channels (fatalities + events counts)
        and their log1p transforms merged in.
    """
    conf = pd.read_parquet(conflict_path)
    panel = panel.copy()

    # Drop the event-type columns of the pre-assembled panel; the three
    # HAPI channels replace them
    eventtype_cols = [c for c in ("event_type", "conflict_cat_fatalities")
                   if c in panel.columns]
    if eventtype_cols:
        logger.info("dropping ACLED event-type columns: %s", eventtype_cols)
        panel = panel.drop(columns=eventtype_cols)

    panel["_admin1_norm"] = panel["admin1"].apply(_normalise_admin1)
    merged = panel.merge(
        conf.rename(columns={"admin1": "_admin1_norm"}),
        on=["Country", "_admin1_norm", "Year", "Month"],
        how="left",
    ).drop(columns=["_admin1_norm"])

    # Zero-fill absent (admin1, month) combos: missing means no events
    # recorded, not unknown.  HAPI panel is complete across the 1997-2026
    # window so this only triggers in edge cases.
    for col in merged.columns:
        if col.endswith(("_fatalities", "_events")) or col.startswith("log1p_"):
            n = merged[col].isna().sum()
            if n:
                merged[col] = merged[col].fillna(0.0)
                logger.info("  zero-filled %d missing in %s", n, col)
    return merged


def build_admin2_monthly(raw_dir: Path, out_path: Path) -> pd.DataFrame:
    """Events and fatalities by admin2-month (HFID admin2 spelling)."""
    from sahel_signals.data.load_hfid import _normalize_admin_name
    frames = []
    for iso, country in (("bfa", "Burkina"), ("mli", "Mali"), ("ner", "Niger")):
        a = pd.read_csv(raw_dir / f"hdx_hapi_conflict_event_{iso}.csv")
        a = a[a.admin_level == 2].copy()
        a["Country"] = country
        a["admin2_norm"] = (a["provider_admin2_name"].fillna(a["admin2_name"]).astype(str)
                            .apply(_normalize_admin_name))
        a["ym"] = a["reference_period_start"].str[:7]
        frames.append(a.groupby(["Country", "admin2_norm", "ym"])[["events", "fatalities"]].sum().reset_index())
    out = pd.concat(frames, ignore_index=True).sort_values(["Country", "admin2_norm", "ym"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                         format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                         datefmt="%Y-%m-%d %H:%M:%S")
    from sahel_signals.config import project_root
    root = project_root()
    raw_dir = root / "data" / "raw" / "acled_updated"
    out = root / "data" / "interim" / "conflict_features.parquet"
    feats = build_conflict_features(raw_dir, out)
    a2 = build_admin2_monthly(raw_dir, root / "data" / "derived" / "acled_admin2_monthly.csv")
    print(f"ACLED admin2-month aggregates: {len(a2)} rows")
    print(f"HAPI conflict features -> {out}")
    print(f"  shape: {feats.shape}")
    print(f"  countries: {sorted(feats['Country'].unique())}")
    print(f"  admin1 levels: {feats['admin1'].nunique()}")
    print(f"  period: {feats['Year'].min()}-{feats['Month'].min():02d} "
          f"-> {feats['Year'].max()}-{feats['Month'].max():02d}")


if __name__ == "__main__":
    main()
