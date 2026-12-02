"""
Build static GIS features per market — one-time computation, produces
one row per market in ``data/interim/market_gis_features.parquet``.

Features produced
-----------------
rainfall_annual_mean   mm   20-year mean annual rainfall at market
                            (derived from the NASA POWER monthly data
                            fetched by scripts/acquire/fetch_nasa_power.py;
                            climatology window 2000-2019 — pre-test-set,
                            no leakage).
rainfall_cv            -    Coefficient of variation of annual rainfall
                            over the same 20-year window.  Higher CV →
                            more production-risk → expected fatter return tails.
elevation_m            m    SRTM 30 m elevation at market (via srtm.py).
dist_to_capital_km     km   Haversine distance to own country's capital
                            (Ouagadougou / Bamako / Niamey).
dist_to_border_km      km   Great-circle distance to nearest international
                            border (Natural Earth 10 m admin-0 dataset,
                            own country excluded).
pop_density_25km       pp/km²  Mean population density within a 25 km
                            buffer from WorldPop 2020 1 km raster.

Run
---
uv run python -m sahel_signals.data.build_market_gis

Dependencies
------------
pip install srtm.py geopandas rasterio shapely  (already in pyproject.toml)

Downloads expected in data/raw/gis/
-----------------------------------
ne_10m_admin_0_countries.*     Natural Earth 10 m cultural (5 MB)
worldpop_2020_1km.tif          WorldPop 2020 1 km WAF or global (200 MB+)

If either is missing, the corresponding feature column is written as NaN
(model imputes or drops at training time).
"""

from __future__ import annotations

import logging
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from sahel_signals.config import load_config, setup_logging

logger = logging.getLogger(__name__)


# ── Capital coordinates (lat, lon) ─────────────────────────────────
CAPITAL_COORDS = {
    "Burkina": (12.3714, -1.5197),   # Ouagadougou
    "Mali":    (12.6392, -8.0029),   # Bamako
    "Niger":   (13.5125,  2.1125),   # Niamey
}


# ─────────────────────────────────────────────────────────────────────
# Helper: Haversine distance in km
# ─────────────────────────────────────────────────────────────────────

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two (lat, lon) points in kilometres."""
    R = 6371.0  # Earth radius km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = (sin(dlat / 2.0) ** 2
         + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2.0) ** 2)
    return 2.0 * R * asin(sqrt(a))


# ─────────────────────────────────────────────────────────────────────
# Feature 1 + 2: rainfall climatology from existing NASA POWER monthly
# ─────────────────────────────────────────────────────────────────────

def compute_rainfall_climatology(
    nasa_power_path,
    years_range: tuple[int, int] = (2000, 2019),
) -> pd.DataFrame:
    """
    Per-market rainfall climatology from NASA POWER monthly data.

    Climatology window 2000-2019 is pre-test (test starts 2020), so no
    look-ahead leakage.

    If the NASA POWER CSV does not exist yet, logs a warning and returns
    an empty 3-column frame — downstream code will populate the
    rainfall columns with NaN, leaving the other GIS features usable.
    Run ``scripts/acquire/fetch_nasa_power.py`` and then this module
    (``python -m sahel_signals.data.build_market_gis``) to fill them.

    Returns
    -------
    DataFrame columns: market, rainfall_annual_mean, rainfall_cv.
    """
    nasa_power_path = Path(nasa_power_path)
    if not nasa_power_path.exists():
        logger.warning(
            "NASA POWER monthly CSV not found at %s — "
            "rainfall climatology skipped.  Run scripts/acquire/fetch_nasa_power.py "
            "to populate (takes ~15 min for 58 markets × 20 years).",
            nasa_power_path,
        )
        return pd.DataFrame(columns=["market",
                                      "rainfall_annual_mean",
                                      "rainfall_cv"])

    logger.info("Computing rainfall climatology from %s (%d-%d)",
                nasa_power_path, *years_range)
    clim = pd.read_csv(nasa_power_path)
    yr_lo, yr_hi = years_range
    clim = clim[(clim["year"] >= yr_lo) & (clim["year"] <= yr_hi)].copy()
    if clim.empty:
        logger.warning(
            "No NASA POWER rows in %s; did scripts/acquire/fetch_nasa_power.py "
            "run with start_year<=%d?  Returning empty climatology.",
            years_range, yr_lo,
        )
        return pd.DataFrame(columns=["market",
                                      "rainfall_annual_mean",
                                      "rainfall_cv"])

    # Annual total rainfall per (market, year)
    annual = (
        clim.groupby(["market", "year"])["PRECTOTCORR_SUM"]
            .sum()
            .reset_index(name="annual_mm")
    )
    # Climatology: mean and CV of annual totals per market
    out = (
        annual.groupby("market")["annual_mm"]
              .agg(rainfall_annual_mean="mean",
                   _sd=lambda x: x.std(ddof=1))
              .reset_index()
    )
    out["rainfall_cv"] = out["_sd"] / out["rainfall_annual_mean"]
    out = out.drop(columns="_sd")
    logger.info("  → %d markets × annual rainfall stats computed", len(out))
    return out[["market", "rainfall_annual_mean", "rainfall_cv"]]


# ─────────────────────────────────────────────────────────────────────
# Feature 3: elevation via srtm.py (cached lookup)
# ─────────────────────────────────────────────────────────────────────

def compute_elevation(markets: pd.DataFrame) -> pd.Series:
    """
    Per-market elevation from SRTM 30 m via the ``srtm.py`` package.

    srtm.py caches downloaded tiles under ~/.srtm by default; first run
    may take a few seconds per tile.  Returns NaN for markets outside
    SRTM coverage (it covers all of West Africa).
    """
    try:
        import srtm
    except ImportError:
        logger.warning("srtm.py not installed — elevation_m will be NaN. "
                       "Install via `uv add srtm.py` to populate.")
        return pd.Series([np.nan] * len(markets), name="elevation_m")

    logger.info("Fetching SRTM elevation for %d markets", len(markets))
    elev_data = srtm.get_data()
    out = []
    for _, r in markets.iterrows():
        try:
            v = elev_data.get_elevation(float(r.latitude), float(r.longitude))
            out.append(float(v) if v is not None else np.nan)
        except Exception as e:
            logger.warning("elevation failed for %s: %s", r.market, e)
            out.append(np.nan)
    return pd.Series(out, index=markets.index, name="elevation_m")


# ─────────────────────────────────────────────────────────────────────
# Feature 4: distance to own country's capital
# ─────────────────────────────────────────────────────────────────────

def compute_dist_to_capital(markets: pd.DataFrame) -> pd.Series:
    """Haversine distance to Ouagadougou / Bamako / Niamey per market."""
    def _d(row):
        cap = CAPITAL_COORDS.get(row.country_label)
        if cap is None:
            return np.nan
        return haversine_km(row.latitude, row.longitude, cap[0], cap[1])
    return markets.apply(_d, axis=1).rename("dist_to_capital_km")


# ─────────────────────────────────────────────────────────────────────
# Feature 5: distance to nearest international border
# ─────────────────────────────────────────────────────────────────────

# Country-code lookup: our 3-letter labels → Natural Earth SOVEREIGNT field
_NE_SOVEREIGN = {
    "Burkina": "Burkina Faso",
    "Mali":    "Mali",
    "Niger":   "Niger",
}
# Sahel / West-Africa neighbours to consider as borderable
_NEIGHBOUR_SOVEREIGNS = [
    "Burkina Faso", "Mali", "Niger",
    "Benin", "Togo", "Ghana", "Ivory Coast", "Cote d'Ivoire",
    "Nigeria", "Chad", "Algeria", "Libya",
    "Senegal", "Mauritania", "Guinea",
]


def compute_dist_to_border(
    markets: pd.DataFrame, ne_path: Path,
) -> pd.Series:
    """
    Distance in km from each market to the nearest international border,
    excluding the market's own country boundary.

    Uses Natural Earth 10 m admin-0 cultural dataset (~5 MB shapefile).
    If the shapefile is missing, returns NaN and logs a warning.
    """
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError:
        logger.warning("geopandas not installed — dist_to_border_km NaN")
        return pd.Series([np.nan] * len(markets),
                         index=markets.index, name="dist_to_border_km")
    if not ne_path.exists():
        logger.warning("Natural Earth shapefile not found at %s — "
                       "dist_to_border_km NaN.  Download with: "
                       "`python -m sahel_signals.data.download_gis`", ne_path)
        return pd.Series([np.nan] * len(markets),
                         index=markets.index, name="dist_to_border_km")

    logger.info("Loading Natural Earth admin-0 from %s", ne_path)
    gdf = gpd.read_file(ne_path)
    # UTM zone 32N covers all of Burkina/Mali/Niger adequately; use for metric distance
    gdf_m = gdf.to_crs(32632)
    # Filter to WAF neighbourhood for speed
    gdf_m = gdf_m[gdf_m["SOVEREIGNT"].isin(_NEIGHBOUR_SOVEREIGNS)]

    out = []
    for _, r in markets.iterrows():
        own_name = _NE_SOVEREIGN.get(r.country_label)
        pt_wgs = gpd.GeoSeries([Point(r.longitude, r.latitude)],
                                crs=4326).to_crs(32632).iloc[0]
        # Boundaries of every foreign country's polygon
        foreign = gdf_m[gdf_m["SOVEREIGNT"] != own_name]
        if foreign.empty:
            out.append(np.nan); continue
        # Minimum distance from market point to any foreign boundary
        dists = foreign.geometry.boundary.distance(pt_wgs)
        out.append(float(dists.min()) / 1000.0)  # metres → km

    return pd.Series(out, index=markets.index, name="dist_to_border_km")


# ─────────────────────────────────────────────────────────────────────
# Feature 6: population density in 25 km buffer (WorldPop 2020 1 km)
# ─────────────────────────────────────────────────────────────────────

def compute_pop_density(
    markets: pd.DataFrame, worldpop_dir: Path, radius_km: float = 25.0,
) -> pd.Series:
    """
    Mean population density within a ``radius_km`` buffer around each
    market, from per-country WorldPop 2020 1 km UN-adjusted rasters.

    Expects three country-level raster files under ``worldpop_dir``:
        worldpop_bfa.tif  (Burkina Faso)
        worldpop_mli.tif  (Mali)
        worldpop_ner.tif  (Niger)

    If the per-country raster for a market's country is missing, that
    market's pop_density_25km is NaN.  Use
    ``python -m sahel_signals.data.download_gis`` to fetch.
    """
    try:
        import rasterio
        import geopandas as gpd
        from rasterio.mask import mask as rio_mask
        from shapely.geometry import Point
    except ImportError:
        logger.warning("rasterio/geopandas not installed — pop_density_25km NaN")
        return pd.Series([np.nan] * len(markets),
                         index=markets.index, name="pop_density_25km")

    code_map = {"Burkina": "bfa", "Mali": "mli", "Niger": "ner"}
    raster_paths = {c: worldpop_dir / f"worldpop_{code_map[c]}.tif"
                    for c in code_map}

    missing = [c for c, p in raster_paths.items() if not p.exists()]
    if missing:
        logger.warning("Missing WorldPop rasters for %s — those markets' "
                       "pop_density_25km will be NaN.  Run "
                       "`python -m sahel_signals.data.download_gis`.",
                       missing)

    logger.info("Computing population density in %.0f km buffer (per-country)",
                radius_km)

    # Cache rasters opened per country so we don't reopen 58 times
    opened = {}
    for c, p in raster_paths.items():
        if p.exists():
            opened[c] = rasterio.open(p)

    out = []
    try:
        for _, r in markets.iterrows():
            src = opened.get(r.country_label)
            if src is None:
                out.append(np.nan); continue
            pt = gpd.GeoSeries([Point(r.longitude, r.latitude)],
                                crs=4326).to_crs(32632)
            buf_wgs = pt.buffer(radius_km * 1000.0).to_crs(4326)
            try:
                img, _ = rio_mask(src, buf_wgs.geometry, crop=True)
                vals = img[0].astype(float)
                nodata = src.nodata
                if nodata is not None:
                    vals = vals[vals != nodata]
                vals = vals[np.isfinite(vals)]
                out.append(float(np.nanmean(vals)) if vals.size else np.nan)
            except Exception as e:
                logger.warning("pop density failed for %s: %s", r.market, e)
                out.append(np.nan)
    finally:
        for src in opened.values():
            src.close()

    return pd.Series(out, index=markets.index, name="pop_density_25km")


# ─────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────

def load_market_registry(
    cfg, commodity_filter: str = "Millet",
) -> pd.DataFrame:
    """
    One row per market in the paper's curated panel.  Columns: market,
    latitude, longitude, country_label.

    Source priority (first available wins):
      1. Merged panel parquet ``data/interim/price_panel_merged.parquet``
         — the paper's curated 57-58 market subset (preferred).
      2. Raw WFP price CSVs filtered by ``commodity_filter`` — fallback
         if the panel hasn't been built yet.  Note: this gives the full
         market universe (~270 markets), not the paper's curated subset.
    """
    from pathlib import Path

    # Preferred: use the paper's curated panel if it exists
    panel_path = Path(cfg.paths.interim.panel)
    if panel_path.exists():
        logger.info("Using panel-derived market registry (%s)", panel_path)
        panel = pd.read_parquet(panel_path)
        country_col = "Country" if "Country" in panel.columns else "country_label"
        out = (panel[[country_col, "market", "latitude", "longitude"]]
               .drop_duplicates()
               .rename(columns={country_col: "country_label"})
               .reset_index(drop=True))
        out["latitude"]  = pd.to_numeric(out["latitude"], errors="coerce")
        out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")
        out = out.dropna(subset=["latitude", "longitude"])
        logger.info("  → %d markets across %d countries",
                    len(out), out["country_label"].nunique())
        return out.reset_index(drop=True)

    logger.warning("Panel not found at %s — falling back to raw WFP CSVs "
                   "(produces full market universe, not paper subset). "
                   "Run scripts/data/01_build_panel.py first for the curated "
                   "58-market list.",
                   panel_path)

    rows = []
    for country, path_attr in [("Burkina", "wfp_bfa"),
                                ("Mali",    "wfp_mli"),
                                ("Niger",   "wfp_ner")]:
        df = pd.read_csv(getattr(cfg.paths.raw, path_attr),
                         skiprows=[1])   # HDX-style 2nd header row
        if commodity_filter is not None and "commodity" in df.columns:
            n_before = df["market"].nunique()
            df = df[df["commodity"].str.strip().str.lower()
                     == commodity_filter.strip().lower()]
            logger.info("  %s: filtered %d → %d markets (commodity == %r)",
                        country, n_before, df["market"].nunique(),
                        commodity_filter)
        cols = df[["market", "latitude", "longitude"]].drop_duplicates()
        cols["country_label"] = country
        rows.append(cols)
    out = pd.concat(rows, ignore_index=True)
    out["latitude"]  = pd.to_numeric(out["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")
    out = out.dropna(subset=["latitude", "longitude"])
    out = out.drop_duplicates(
        subset=["country_label", "market", "latitude", "longitude"]
    )
    return out.reset_index(drop=True)


def build_all(cfg=None) -> pd.DataFrame:
    """Top-level entry point — computes all 6 static GIS features."""
    if cfg is None:
        cfg = load_config()

    markets = load_market_registry(cfg)
    logger.info("Market registry: %d markets across %d countries",
                len(markets), markets["country_label"].nunique())

    out = markets.copy()

    # (1 + 2) Rainfall climatology from NASA POWER
    rain = compute_rainfall_climatology(cfg.paths.interim.nasa_power_monthly)
    out = out.merge(rain, on="market", how="left")

    # (3) Elevation via SRTM
    out["elevation_m"] = compute_elevation(out).values

    # (4) Distance to capital (pure haversine, no external data)
    out["dist_to_capital_km"] = compute_dist_to_capital(out).values

    # (5) Distance to nearest international border (Natural Earth)
    ne_path = Path(cfg.paths.raw_gis.ne_countries)
    out["dist_to_border_km"] = compute_dist_to_border(out, ne_path).values

    # (6) Population density within 25 km buffer (WorldPop per country)
    wp_dir = Path(cfg.paths.raw_gis.worldpop_2020).parent
    out["pop_density_25km"] = compute_pop_density(out, wp_dir).values

    # Save
    save_path = Path(cfg.paths.interim.market_gis)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    keep = ["market", "country_label", "latitude", "longitude",
            "rainfall_annual_mean", "rainfall_cv",
            "elevation_m", "dist_to_capital_km",
            "dist_to_border_km", "pop_density_25km"]
    out[keep].to_parquet(save_path, index=False)
    logger.info("Saved %d-row market-GIS parquet to %s", len(out), save_path)

    # Print per-feature non-null count for the user
    print("\n" + "=" * 64)
    print("Static GIS features per market  (one-time build)")
    print("=" * 64)
    for col in keep[4:]:  # skip market/country/lat/lon
        n_ok = out[col].notna().sum()
        print(f"  {col:<25s}: {n_ok}/{len(out)} markets populated "
              f"(mean = {out[col].mean():.2f})")
    print(f"\n  → {save_path}")
    return out[keep]


def main():
    setup_logging()
    build_all()


if __name__ == "__main__":
    main()
