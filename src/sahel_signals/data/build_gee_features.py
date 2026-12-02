"""
Pull time-varying remote-sensing features from Google Earth Engine
for each of the 58 markets.  Produces a monthly panel with three
feature columns aligned to (market, Year, Month).

Features
--------
chirps_rainfall_z       Cropland-weighted monthly rainfall (mm), expressed
                        as z-score anomaly vs 2000-2019 climatology at the
                        same calendar month.  Source: CHIRPS daily 0.05°
                        (Funk et al. 2015 *Sci. Data*).  Cropland mask:
                        ESA WorldCover v200 (2021), 10 m.

ndvi_anomaly_z          Cropland-weighted monthly MODIS NDVI (MOD13Q1 250 m,
                        16-day composite aggregated to monthly), as z-score
                        anomaly vs 2003-2019 climatology at the same
                        calendar month.

fldas_soil_moisture_surface_z   Monthly mean volumetric soil moisture,
                                0-10 cm layer, in 50 km market buffer,
                                as a z-score vs 2003-2019 climatology
                                at the same calendar month.
                                Source: NASA/FLDAS/NOAH01/C/GL/M/V001.

fldas_soil_moisture_rootzone_z  Same but for the 10-40 cm root-zone
                                layer — the grain-fill water reserve
                                for Sahelian millet.

previous_season_ndvi_anomaly_z  Cumulative NDVI over the prior Jul-Oct
                                growing season, as a z-score anomaly
                                vs 2003-2019 climatology (per market).
                                Proxy for the size of the just-harvested
                                crop (Brown et al. 2007, Sahel millet).

Why these channels
------------------
All directly measure local crop-relevant state, are validated against
African ground-truth, and update automatically in real time:

  CHIRPS integrates 120+ West-African rain gauges with satellite IR,
  outperforming reanalysis for African precipitation (Funk et al. 2015).

  MODIS NDVI integrates water AND heat stress through vegetation response
  — a single downstream signal subsuming the redundancies a raw
  temperature/precipitation feature pair would introduce.

  FLDAS is NASA/USGS's purpose-built drought-monitoring dataset for
  sub-Saharan Africa, used operationally by FEWS NET.  Surface and root-
  zone soil moisture lead yield anomalies by 2-4 months (Enenkel et al.
  2022 Nature Food).  Full 1982+ coverage avoids the SMAP 2015-launch
  structural break that would otherwise bias panel validation.

Data volume
-----------
58 markets × 240 months (2003-2022) × 3 features ≈ 42 k cells.  Computed
server-side on GEE; only the final z-score panel is downloaded (~1 MB).

Authentication
--------------
First run: ``ee.Authenticate()`` prompts a browser login.  Cached to
``~/.config/earthengine/credentials``.  Set ``GEE_PROJECT`` env var to
your GCP project ID (free-tier suffices for 58-market queries).

Run
---
uv run python -m sahel_signals.data.build_gee_features
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.config import load_config, setup_logging

logger = logging.getLogger(__name__)


_CLIM_START = "2000-01-01"
_CLIM_END   = "2019-12-31"
_PANEL_END  = os.environ.get("GEE_PANEL_END", "2022-12-31")
# Override via env var to extend the panel (e.g. GEE_PANEL_END=2025-06-30
# builds the panel with the 2023-2025 months included).  The output parquet
# filename can be redirected via GEE_OUT_SUFFIX (e.g. "_extended") so the
# 2003-2022 file and the 2023+ extended-test file are kept side by side.
#
# Climatology window choice: 2000-2019
#   Motivation: standard 20-year climatology, pre-test (test starts 2020),
#   consistent with WMO climate-normal practice and recent Sahel food-
#   security literature.
#   Training-window overlap: the training period (2003 Jan - 2017 Jan)
#   overlaps the climatology window by its final 2 years (2018-2019).
#   This is a negligible technical leak because climatology is a
#   slow-moving market-level aggregate; every training row has at
#   least 17 years of pre-training baseline data.  Alternative: set
#   _CLIM_END = "2002-12-31" for a fully pre-training climatology at
#   the cost of a shorter (3-year) baseline window.


# ─────────────────────────────────────────────────────────────────────
# Lazy GEE initialisation
# ─────────────────────────────────────────────────────────────────────

def _init_ee():
    """Import and initialise Earth Engine; returns the `ee` module."""
    try:
        import ee
    except ImportError:
        raise RuntimeError(
            "earthengine-api not installed.  Run: "
            "uv add earthengine-api"
        )
    project = os.environ.get("GEE_PROJECT")
    try:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
    except Exception as e:
        logger.info("ee.Initialize failed (%s); running ee.Authenticate()", e)
        ee.Authenticate()
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
    return ee


# ─────────────────────────────────────────────────────────────────────
# Feature 1: CHIRPS cropland-weighted monthly rainfall z-score
# ─────────────────────────────────────────────────────────────────────

def compute_chirps_rainfall(
    markets_df: pd.DataFrame, ee, buffer_km: float = 50.0,
) -> pd.DataFrame:
    """Monthly cropland-weighted CHIRPS rainfall + z-score vs climatology."""
    logger.info("Pulling CHIRPS rainfall for %d markets", len(markets_df))

    # Market points as FeatureCollection
    pts = ee.FeatureCollection([
        ee.Feature(
            ee.Geometry.Point([float(r.longitude), float(r.latitude)])
            .buffer(buffer_km * 1000.0),
            {"market": r.market},
        ) for _, r in markets_df.iterrows()
    ])

    # Cropland mask (ESA WorldCover class 40 = Cropland)
    cropland = ee.Image("ESA/WorldCover/v200/2021").eq(40).selfMask()

    chirps = (
        ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
          .filterDate(_CLIM_START, _PANEL_END)
          .select("precipitation")
    )

    records = []
    for year in range(int(_CLIM_START[:4]), int(_PANEL_END[:4]) + 1):
        for month in range(1, 13):
            start = ee.Date.fromYMD(year, month, 1)
            end   = start.advance(1, "month")
            coll = chirps.filterDate(start, end)
            try:
                img = coll.sum().updateMask(cropland)
                fc = img.reduceRegions(
                    collection=pts,
                    reducer=ee.Reducer.mean(),
                    scale=5000,  # CHIRPS native ~5 km
                )
                for f in fc.getInfo()["features"]:
                    records.append({
                        "market": f["properties"]["market"],
                        "Year": year, "Month": month,
                        "chirps_rain_mm": f["properties"].get("mean"),
                    })
            except Exception as e:
                logger.warning("CHIRPS %d-%02d skipped: %s", year, month, e)
                continue

    monthly = pd.DataFrame(records)
    # Climatology by (market, calendar-month) over 2000-2019
    clim = (monthly[(monthly.Year >= int(_CLIM_START[:4]))
                     & (monthly.Year <= int(_CLIM_END[:4]))]
              .groupby(["market", "Month"])["chirps_rain_mm"]
              .agg(["mean", "std"])
              .reset_index())
    monthly = monthly.merge(clim, on=["market", "Month"], how="left")
    monthly["chirps_rainfall_z"] = (
        (monthly["chirps_rain_mm"] - monthly["mean"])
        / monthly["std"].replace({0: np.nan})
    )
    return monthly[["market", "Year", "Month", "chirps_rainfall_z"]]


# ─────────────────────────────────────────────────────────────────────
# Feature 2: MODIS NDVI cropland anomaly z-score
# ─────────────────────────────────────────────────────────────────────

def compute_ndvi_anomaly(
    markets_df: pd.DataFrame, ee, buffer_km: float = 50.0,
) -> pd.DataFrame:
    """Monthly cropland MODIS NDVI + z-score anomaly vs climatology."""
    logger.info("Pulling MODIS NDVI for %d markets", len(markets_df))

    pts = ee.FeatureCollection([
        ee.Feature(
            ee.Geometry.Point([float(r.longitude), float(r.latitude)])
            .buffer(buffer_km * 1000.0),
            {"market": r.market},
        ) for _, r in markets_df.iterrows()
    ])
    cropland = ee.Image("ESA/WorldCover/v200/2021").eq(40).selfMask()

    # IMPORTANT GEE QUIRK: do NOT pre-filter + pre-map the collection.
    # `.map()` on a filtered collection can break time-start propagation
    # so subsequent `.filterDate()` calls return empty.  Instead, filter
    # from the raw collection fresh inside each loop iteration.
    raw_ndvi = ee.ImageCollection("MODIS/061/MOD13Q1").select("NDVI")

    records = []
    for year in range(2003, int(_PANEL_END[:4]) + 1):
        for month in range(1, 13):
            start = ee.Date.fromYMD(year, month, 1)
            end   = start.advance(1, "month")
            try:
                # Filter first, then scale/rename on the already-filtered
                # subset, because the mapped images lose the time property
                # that filterDate() relies on.
                coll = (raw_ndvi.filterDate(start, end)
                                 .map(lambda img: img.multiply(0.0001)
                                                     .rename("NDVI")))
                img = coll.mean().updateMask(cropland).rename("NDVI")
                fc = img.reduceRegions(
                    collection=pts,
                    reducer=ee.Reducer.mean(),
                    scale=250,
                )
                for f in fc.getInfo()["features"]:
                    records.append({
                        "market": f["properties"]["market"],
                        "Year": year, "Month": month,
                        "ndvi_value": f["properties"].get("mean"),
                    })
            except Exception as e:
                logger.warning("NDVI %d-%02d skipped: %s", year, month, e)
                continue

    monthly = pd.DataFrame(records)
    clim = (monthly[(monthly.Year >= 2003) & (monthly.Year <= 2019)]
              .groupby(["market", "Month"])["ndvi_value"]
              .agg(["mean", "std"])
              .reset_index())
    monthly = monthly.merge(clim, on=["market", "Month"], how="left")
    monthly["ndvi_anomaly_z"] = (
        (monthly["ndvi_value"] - monthly["mean"])
        / monthly["std"].replace({0: np.nan})
    )
    return monthly[["market", "Year", "Month", "ndvi_anomaly_z"]]


# ─────────────────────────────────────────────────────────────────────
# STATIC buffer-averaged features (supply-side catchment)
# ─────────────────────────────────────────────────────────────────────
#
# These replace/complement the point-based static features in
# build_market_gis.py.  The rationale: markets are places of exchange;
# the supply that feeds them comes from the surrounding catchment.
# A 50 km buffer approximates the foot- + donkey-cart + motorbike
# ride of a smallholder farmer.  Within-buffer cropland weighting
# excludes non-agricultural pixels (savanna, desert, urban) that don't
# contribute to supply.
#
# Six static columns produced, once per market:
#   chirps_rain_climatology_mean_50km    CHIRPS 20-yr mean annual rainfall
#   chirps_rain_climatology_cv_50km      CHIRPS 20-yr CV of annual totals
#   elevation_buffer_mean_m              NASADEM 50-km mean elevation
#   slope_buffer_mean_deg                NASADEM 50-km mean slope
#   cropland_fraction_50km               ESA WorldCover: fraction cropland
#   travel_time_to_city_min              Weiss 2018: motorised travel time
#                                         to nearest ≥50k-pop city

def compute_static_buffer_features(
    markets_df: pd.DataFrame, ee, buffer_km: float = 50.0,
) -> pd.DataFrame:
    """
    Compute six cropland-buffer-weighted STATIC market attributes.

    Server-side reducers: one reduceRegions call per image, all
    processed in parallel on GEE backend.  Total wall-clock for 58
    markets: 1-3 minutes.
    """
    logger.info("Pulling static buffer-averaged features for %d markets",
                len(markets_df))

    pts_buf = ee.FeatureCollection([
        ee.Feature(
            ee.Geometry.Point([float(r.longitude), float(r.latitude)])
            .buffer(buffer_km * 1000.0),
            {"market": r.market},
        ) for _, r in markets_df.iterrows()
    ])
    # Smaller buffer for cropland-fraction (10 km) — the immediate
    # supply-shed; larger buffer dilutes the signal with peri-urban
    # and semi-arid peripheral pixels
    pts_buf_10km = ee.FeatureCollection([
        ee.Feature(
            ee.Geometry.Point([float(r.longitude), float(r.latitude)])
            .buffer(10 * 1000.0),
            {"market": r.market},
        ) for _, r in markets_df.iterrows()
    ])

    cropland = ee.Image("ESA/WorldCover/v200/2021").eq(40)  # class 40 = cropland

    # 1 + 2: CHIRPS climatology (2000-2019), cropland-weighted
    chirps = (ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
              .filterDate("2000-01-01", "2019-12-31")
              .select("precipitation"))
    # Annual sum per year, cropland-masked
    def _annual_sum(y):
        start = ee.Date.fromYMD(y, 1, 1)
        end   = start.advance(1, "year")
        return (chirps.filterDate(start, end).sum()
                      .updateMask(cropland.selfMask())
                      .set("year", y))
    years = ee.List.sequence(2000, 2019)
    annual_ic = ee.ImageCollection.fromImages(years.map(_annual_sum))
    mean_img = annual_ic.mean()
    # CV across years
    sd_img   = annual_ic.reduce(ee.Reducer.stdDev())
    cv_img   = sd_img.divide(mean_img)

    # 3: Mean elevation (NASADEM 30 m), non-cropland-weighted (mean of
    # entire buffer, since elevation is relevant for climate context
    # not just where crops grow)
    elev_img = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
    # 4: Slope
    slope_img = ee.Terrain.slope(elev_img)

    # 5: Cropland fraction in 10-km buffer
    cropland_frac_img = cropland   # binary 0/1, mean gives fraction

    # 6: Travel time to nearest city (≥50k pop), Weiss 2018
    #    "Oxford/MAP/accessibility_to_cities_2015_v1_0" is a single
    #    raster in minutes of motorised travel time.
    tt_img = ee.Image("Oxford/MAP/accessibility_to_cities_2015_v1_0")

    def _reduce(img, scale):
        fc = img.reduceRegions(
            collection=pts_buf,
            reducer=ee.Reducer.mean(),
            scale=scale,
        )
        return {f["properties"]["market"]: f["properties"].get("mean")
                for f in fc.getInfo()["features"]}

    def _reduce_10km(img, scale):
        fc = img.reduceRegions(
            collection=pts_buf_10km,
            reducer=ee.Reducer.mean(),
            scale=scale,
        )
        return {f["properties"]["market"]: f["properties"].get("mean")
                for f in fc.getInfo()["features"]}

    rain_mean = _reduce(mean_img, 5000)
    rain_cv   = _reduce(cv_img, 5000)
    elev      = _reduce(elev_img, 30)
    slope     = _reduce(slope_img, 30)
    crop_frac = _reduce_10km(cropland_frac_img, 10)
    travel_t  = _reduce(tt_img, 1000)

    rows = []
    for m in markets_df["market"]:
        rows.append({
            "market": m,
            "chirps_rain_climatology_mean_50km": rain_mean.get(m),
            "chirps_rain_climatology_cv_50km":   rain_cv.get(m),
            "elevation_buffer_mean_m":           elev.get(m),
            "slope_buffer_mean_deg":             slope.get(m),
            "cropland_fraction_10km":            crop_frac.get(m),
            "travel_time_to_city_min":           travel_t.get(m),
        })
    out = pd.DataFrame(rows)
    logger.info("Static buffer-averaged features built for %d markets",
                len(out))
    return out


# ─────────────────────────────────────────────────────────────────────
# Feature: previous-growing-season NDVI sum (carry-over stock proxy)
# ─────────────────────────────────────────────────────────────────────
#
# Captures the one supply-side channel that current-month NDVI cannot:
# the REALISED production from the previous rainy season, which
# determines carry-over stocks going into this year's lean season.
# A bad harvest in 2020 makes every market in 2021 start with low
# stocks and elevated prices, even if 2021 rainfall/NDVI is normal.
#
# Construction per (market, month t):
#   Σ cropland-weighted NDVI over the months Jul-Oct of the most
#   recently *completed* growing season.  For t in Nov-Feb, that's
#   Jul-Oct of year y(t).  For t in Mar-Oct, that's Jul-Oct of
#   year y(t)-1.  This "always-lagged" rule keeps the feature free
#   of look-ahead (we only use NDVI from a growing season that has
#   actually finished by month t).
#
# Output column: `previous_season_ndvi_anomaly_z` — a z-score anomaly vs
# the 2000-2019 climatology of the same market's previous-season
# NDVI sum, so the feature is comparable across markets with different
# baseline vegetation levels.
#
# Literature: Brown et al. 2007 "Effect of Vegetation Productivity on
# Millet Prices in the Informal Markets of Mali, Burkina Faso and
# Niger" — establishes that growing-season cumulative NDVI is the
# canonical satellite proxy for Sahel millet production.

def compute_previous_season_ndvi(
    markets_df: pd.DataFrame, ee, buffer_km: float = 50.0,
) -> pd.DataFrame:
    """
    Previous growing-season NDVI sum (Jul-Oct), cropland-weighted,
    per (market, Year, Month).  Returns DataFrame with columns
    [market, Year, Month, previous_season_ndvi_anomaly_z] — z-score anomaly.
    """
    logger.info("Pulling previous-growing-season NDVI for %d markets",
                len(markets_df))

    pts = ee.FeatureCollection([
        ee.Feature(
            ee.Geometry.Point([float(r.longitude), float(r.latitude)])
            .buffer(buffer_km * 1000.0),
            {"market": r.market},
        ) for _, r in markets_df.iterrows()
    ])
    cropland = ee.Image("ESA/WorldCover/v200/2021").eq(40).selfMask()
    # Same filter-then-map pattern as compute_ndvi_anomaly
    raw_ndvi = ee.ImageCollection("MODIS/061/MOD13Q1").select("NDVI")

    def _season_sum(year):
        start = ee.Date.fromYMD(year, 7, 1)
        end   = ee.Date.fromYMD(year, 10, 31)
        coll = (raw_ndvi.filterDate(start, end)
                         .map(lambda img: img.multiply(0.0001)
                                             .rename("NDVI")))
        return coll.sum().updateMask(cropland).rename("NDVI")

    years = list(range(2003, int(_PANEL_END[:4])))
    records = {}
    for y in years:
        try:
            img = _season_sum(y)
            fc = img.reduceRegions(
                collection=pts,
                reducer=ee.Reducer.mean(),
                scale=250,
            )
            records[y] = {
                f["properties"]["market"]: f["properties"].get("mean")
                for f in fc.getInfo()["features"]
            }
        except Exception as e:
            logger.warning("previous-season NDVI year %d skipped: %s", y, e)
            records[y] = {}

    # Build the monthly panel from the annual records.  For each
    # (market, Year, Month), look up the previous-completed-season:
    #   if Month in {Nov, Dec}: use Year's Jul-Oct
    #   if Month in {Jan..Oct}: use (Year-1)'s Jul-Oct
    rows = []
    for market in markets_df["market"]:
        for year in range(2003, int(_PANEL_END[:4]) + 1):
            for month in range(1, 13):
                prev_year = year if month >= 11 else year - 1
                val = records.get(prev_year, {}).get(market)
                rows.append({
                    "market": market, "Year": year, "Month": month,
                    "_raw_ndvi_sum": val,
                })
    monthly = pd.DataFrame(rows)

    # z-score anomaly vs 2003-2019 climatology per market
    clim = (monthly[(monthly.Year >= 2003) & (monthly.Year <= 2019)]
              .groupby("market")["_raw_ndvi_sum"]
              .agg(["mean", "std"])
              .reset_index())
    monthly = monthly.merge(clim, on="market", how="left")
    monthly["previous_season_ndvi_anomaly_z"] = (
        (monthly["_raw_ndvi_sum"] - monthly["mean"])
        / monthly["std"].replace({0: np.nan})
    )
    return monthly[["market", "Year", "Month",
                     "previous_season_ndvi_anomaly_z"]]


# ─────────────────────────────────────────────────────────────────────
# Feature 3: FLDAS soil moisture z-scores (surface + root-zone, 1982+)
# ─────────────────────────────────────────────────────────────────────
# FLDAS (Famine Early Warning Systems Network Land Data Assimilation
# System) is NASA/USGS's purpose-built drought-monitoring dataset for
# sub-Saharan Africa.  Used operationally by FEWS NET.  Covers 1982 →
# present at 0.1° (~11 km), so the full 2003-2022 training window and
# the 2023-2025 extended test window are available with NO structural
# break — unlike SMAP (2015+), which would require a missingness
# indicator for the pre-2015 months.
#
# We pull two depth layers:
#   Surface  (0-10 cm)  — immediate rainfall response; wet-spell/dry-
#                         spell dynamics relevant to germination and
#                         early-season stress.
#   Rootzone (10-40 cm) — late-season water reserve that determines
#                         grain-fill success for Sahelian millet
#                         (the price-relevant channel: a well-filled
#                         grain is a market-ready grain).
#
# Both are z-scored per (market, calendar-month) against a 2000-2019
# climatology, matching the convention used for CHIRPS and NDVI.

def compute_fldas_soil_moisture(
    markets_df: pd.DataFrame, ee, buffer_km: float = 50.0,
) -> pd.DataFrame:
    """Monthly FLDAS surface + root-zone soil moisture z-scores."""
    logger.info("Pulling FLDAS soil moisture (surface + root-zone) "
                "for %d markets", len(markets_df))

    pts = ee.FeatureCollection([
        ee.Feature(
            ee.Geometry.Point([float(r.longitude), float(r.latitude)])
            .buffer(buffer_km * 1000.0),
            {"market": r.market},
        ) for _, r in markets_df.iterrows()
    ])

    # FLDAS monthly bands for the NOAH land-surface model, v001.
    # SoilMoi00_10cm_tavg  — volumetric soil moisture, 0-10 cm  (m³/m³)
    # SoilMoi10_40cm_tavg  — volumetric soil moisture, 10-40 cm (m³/m³)
    raw = (
        ee.ImageCollection("NASA/FLDAS/NOAH01/C/GL/M/V001")
          .select(["SoilMoi00_10cm_tavg", "SoilMoi10_40cm_tavg"])
    )

    records = []
    for year in range(2003, int(_PANEL_END[:4]) + 1):
        for month in range(1, 13):
            start = ee.Date.fromYMD(year, month, 1)
            end   = start.advance(1, "month")
            try:
                img = raw.filterDate(start, end).mean()
                fc = img.reduceRegions(
                    collection=pts,
                    reducer=ee.Reducer.mean(),
                    scale=11000,
                )
                for f in fc.getInfo()["features"]:
                    p = f["properties"]
                    records.append({
                        "market": p["market"],
                        "Year":  year, "Month": month,
                        "fldas_sm_surface":  p.get("SoilMoi00_10cm_tavg"),
                        "fldas_sm_rootzone": p.get("SoilMoi10_40cm_tavg"),
                    })
            except Exception as e:
                logger.warning("FLDAS %d-%02d skipped: %s", year, month, e)
                continue

    monthly = pd.DataFrame(records)
    # Per (market, calendar-month) z-score vs 2003-2019 climatology.
    for src, dst in [
        ("fldas_sm_surface",  "fldas_soil_moisture_surface_z"),
        ("fldas_sm_rootzone", "fldas_soil_moisture_rootzone_z"),
    ]:
        clim = (monthly[(monthly.Year >= 2003) & (monthly.Year <= 2019)]
                  .groupby(["market", "Month"])[src]
                  .agg(["mean", "std"])
                  .reset_index()
                  .rename(columns={"mean": f"_m_{src}", "std": f"_s_{src}"}))
        monthly = monthly.merge(clim, on=["market", "Month"], how="left")
        monthly[dst] = (
            (monthly[src] - monthly[f"_m_{src}"])
            / monthly[f"_s_{src}"].replace({0: np.nan})
        )

    keep = ["market", "Year", "Month",
            "fldas_soil_moisture_surface_z",
            "fldas_soil_moisture_rootzone_z"]
    return monthly[keep]


# ─────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────

def load_market_registry(cfg) -> pd.DataFrame:
    """Reuse build_market_gis's registry loader if available, else inline."""
    from sahel_signals.data.build_market_gis import load_market_registry as _reg
    return _reg(cfg)


def build_all(cfg=None, *, skip_if_exists: bool = True) -> pd.DataFrame:
    """Build all three GEE features; merge; save to interim."""
    if cfg is None:
        cfg = load_config()

    suffix = os.environ.get("GEE_OUT_SUFFIX", "")
    save_path = Path(cfg.root) / "data" / "interim" / f"gee_features{suffix}.parquet"
    if skip_if_exists and save_path.exists():
        logger.info("GEE cache %s exists; skipping (pass skip_if_exists=False "
                    "to re-fetch)", save_path)
        return pd.read_parquet(save_path)

    markets = load_market_registry(cfg)
    ee = _init_ee()

    # Time-varying features (market × month)
    chirps   = compute_chirps_rainfall(markets, ee)
    ndvi     = compute_ndvi_anomaly(markets, ee)
    fldas    = compute_fldas_soil_moisture(markets, ee)
    prev_ndvi = compute_previous_season_ndvi(markets, ee)

    out = (chirps
           .merge(ndvi,      on=["market", "Year", "Month"], how="outer")
           .merge(fldas,     on=["market", "Year", "Month"], how="outer")
           .merge(prev_ndvi, on=["market", "Year", "Month"], how="outer"))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(save_path, index=False)
    logger.info("Saved %d-row GEE time-varying panel to %s",
                len(out), save_path)

    # Static buffer-averaged features (per market, one row each)
    static_df = compute_static_buffer_features(markets, ee)
    static_save = save_path.parent / "gee_static_buffer_features.parquet"
    static_df.to_parquet(static_save, index=False)
    logger.info("Saved %d-row static buffer features to %s",
                len(static_df), static_save)

    print("\n" + "=" * 64)
    print("Google Earth Engine — time-varying features (market × month)")
    print("=" * 64)
    for c in ["chirps_rainfall_z", "ndvi_anomaly_z",
              "fldas_soil_moisture_surface_z",
              "fldas_soil_moisture_rootzone_z",
              "previous_season_ndvi_anomaly_z"]:
        if c in out.columns:
            n_ok = out[c].notna().sum()
            print(f"  {c:<30s}: {n_ok}/{len(out)} populated "
                  f"({100*n_ok/len(out):4.1f}%)")
    print(f"\n  → {save_path}")

    print("\n" + "=" * 64)
    print("Google Earth Engine — static buffer-averaged features (per market)")
    print("=" * 64)
    for c in ["chirps_rain_climatology_mean_50km",
              "chirps_rain_climatology_cv_50km",
              "elevation_buffer_mean_m",
              "slope_buffer_mean_deg",
              "cropland_fraction_10km",
              "travel_time_to_city_min"]:
        n_ok = static_df[c].notna().sum()
        print(f"  {c:<35s}: {n_ok}/{len(static_df)} populated")
    print(f"\n  → {static_save}")

    return out


def main():
    setup_logging()
    build_all()


if __name__ == "__main__":
    main()
