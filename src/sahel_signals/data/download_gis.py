"""
Auto-download helper for the GIS datasets needed by build_market_gis.py.

Downloads (if not already present):
  1. Natural Earth 10 m admin-0 countries       → data/raw/gis/ne_10m_admin_0_countries.*
  2. WorldPop 2020 1 km population density      → data/raw/gis/worldpop_bfa.tif
                                                    data/raw/gis/worldpop_mli.tif
                                                    data/raw/gis/worldpop_ner.tif
                                                 (country-level files, ~50-100 MB each,
                                                  much smaller than the global mosaic)

Idempotent: skips any file that already exists and has non-zero size.

Run
---
uv run python -m sahel_signals.data.download_gis
"""

from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

from sahel_signals.config import load_config, setup_logging

logger = logging.getLogger(__name__)


NE_URL = ("https://naciscdn.org/naturalearth/10m/cultural/"
          "ne_10m_admin_0_countries.zip")

WORLDPOP_URLS = {
    "bfa": "https://data.worldpop.org/GIS/Population_Density/"
           "Global_2000_2020_1km_UNadj/2020/BFA/bfa_pd_2020_1km_UNadj.tif",
    "mli": "https://data.worldpop.org/GIS/Population_Density/"
           "Global_2000_2020_1km_UNadj/2020/MLI/mli_pd_2020_1km_UNadj.tif",
    "ner": "https://data.worldpop.org/GIS/Population_Density/"
           "Global_2000_2020_1km_UNadj/2020/NER/ner_pd_2020_1km_UNadj.tif",
}


def _download(url: str, dest: Path) -> bool:
    """Download url → dest.  Returns True on success, False on failure."""
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("  ✔ already present: %s (%.1f MB)",
                    dest.name, dest.stat().st_size / 1e6)
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("  ↓ downloading %s → %s", url, dest)
    try:
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        urllib.request.urlretrieve(url, tmp)
        shutil.move(tmp, dest)
        logger.info("    done  (%.1f MB)", dest.stat().st_size / 1e6)
        return True
    except Exception as e:
        logger.error("    FAILED: %s", e)
        if dest.with_suffix(dest.suffix + ".tmp").exists():
            dest.with_suffix(dest.suffix + ".tmp").unlink()
        return False


def download_natural_earth(gis_dir: Path) -> bool:
    logger.info("Natural Earth admin-0 10 m:")
    dest_zip = gis_dir / "ne_10m_admin_0_countries.zip"
    shp_test = gis_dir / "ne_10m_admin_0_countries.shp"
    if shp_test.exists():
        logger.info("  ✔ unzipped shapefile already present")
        return True
    if not _download(NE_URL, dest_zip):
        return False
    # Unzip
    logger.info("  unzipping …")
    with zipfile.ZipFile(dest_zip, "r") as z:
        z.extractall(gis_dir)
    logger.info("  done")
    return True


def download_worldpop(gis_dir: Path) -> dict[str, Path]:
    """Download per-country WorldPop rasters.  Returns country-code → path."""
    logger.info("WorldPop 2020 1 km population density (per-country):")
    out = {}
    for code, url in WORLDPOP_URLS.items():
        dest = gis_dir / f"worldpop_{code}.tif"
        ok = _download(url, dest)
        if ok:
            out[code] = dest
    return out


def main():
    setup_logging()
    cfg = load_config()
    gis_dir = Path(cfg.root) / "data" / "raw" / "gis"
    gis_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 64)
    print("Downloading GIS auxiliary data")
    print("=" * 64)

    ne_ok = download_natural_earth(gis_dir)
    wp_paths = download_worldpop(gis_dir)

    print("\nSummary:")
    print(f"  Natural Earth: {'OK' if ne_ok else 'FAILED'}")
    print(f"  WorldPop per-country: {len(wp_paths)}/{len(WORLDPOP_URLS)} succeeded")
    for code, path in wp_paths.items():
        print(f"    {code}: {path}  ({path.stat().st_size/1e6:.1f} MB)")

    if ne_ok and len(wp_paths) == len(WORLDPOP_URLS):
        print("\n✓ All GIS data in place.  Run "
              "`python -m sahel_signals.data.build_market_gis` next.")
    else:
        print("\n⚠  Some downloads failed — run this module again to retry. "
              "You can also place files manually under data/raw/gis/.")


if __name__ == "__main__":
    main()
