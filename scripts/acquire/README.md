# Rebuilding the derived inputs (optional)

`python reproduce.py` starts from the files shipped in `data/raw/`,
`data/interim/` and `data/derived/`. The `data/interim/` files are *derived inputs*: market-level
features computed from public APIs, some of which need an account (Google
Earth Engine) or return slightly different values when re-queried (revised
satellite products, re-coded conflict events). They are shipped so that the
paper can be reproduced offline and exactly. This folder documents how they
were built, for anyone who wants to rebuild or update them.

Install the extra dependencies first:

```bash
uv sync --extra acquire
```

Run from the repository root, in this order:

| Step | Command | Writes | Needs |
|---|---|---|---|
| GIS rasters and shapefiles | `uv run python -m sahel_signals.data.download_gis` | `data/raw/gis/` | internet |
| Static market GIS features | `uv run python -m sahel_signals.data.build_market_gis` | `data/interim/market_gis_features.parquet` | internet (SRTM) |
| Calendar (Ramadan, harvest) | `uv run python -m sahel_signals.data.calendar_features` | `data/interim/market_calendar_features.parquet` | — |
| Macro (FAO cereal index, Brent, CPI) | `uv run python -m sahel_signals.data.fetch_macro_features` | `data/interim/macro_features.parquet` | internet |
| Substitute cereal prices | `uv run python -m sahel_signals.data.fetch_substitute_prices` | `data/interim/substitute_prices*.parquet` | `data/raw/wfp*/` |
| Conflict (HDX HAPI / ACLED) | `uv run python -m sahel_signals.data.fetch_hapi_conflict` | `data/interim/conflict_features.parquet`, `data/derived/acled_admin2_monthly.csv` | internet; downloads the raw ACLED/HAPI files to `data/raw/acled_updated/` (not redistributed in this package; only the derived aggregates ship) |
| NASA POWER climate | `uv run python scripts/acquire/fetch_nasa_power.py` | `data/raw/climate/nasa_power_monthly.csv` | internet |
| NASA POWER, 2023-2025 | `uv run python -m sahel_signals.data.fetch_nasa_power_extended` | `data/raw/climate/nasa_power_monthly_extended.csv` | internet |
| Extended price panel (2023-2025) | `uv run python -m sahel_signals.data.build_panel_extended` | `data/interim/price_panel_extended.parquet` | `data/raw/wfp_updated/` |
| Remote sensing (CHIRPS, MODIS NDVI, FLDAS, static buffers) | `uv run python -m sahel_signals.data.build_gee_features` | `data/interim/gee_*.parquet` | Google Earth Engine account |
| Travel time between markets | `uv run python scripts/acquire/market_travel_time_gee.py` | `data/derived/market_travel_time.csv` | Google Earth Engine account |
| District characteristics: downloads | `uv run python scripts/acquire/district_characteristics_fetch.py` | rasters and boundaries in `data/derived/covariates/` (not versioned) | internet; Google Earth Engine account |
| District characteristics: zonal statistics | `uv run python scripts/acquire/district_characteristics_build.py` | `data/derived/covariates/admin2_characteristics.csv` | the downloads above |

Google Earth Engine: authenticate once with
`uv run earthengine authenticate`, then set `GEE_PROJECT=<your-cloud-project>`.
The 2023-2025 extension is built with `GEE_PANEL_END=2025-06-30` and
`GEE_OUT_SUFFIX=_extended`.

After rebuilding any of these inputs, rerun `python reproduce.py`. Results
can differ slightly from the paper's if the upstream providers have
revised their data since the files were retrieved (see `data/README.md` for
retrieval dates).
