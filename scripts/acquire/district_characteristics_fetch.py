"""Public inputs for the district characteristics of the 131 HFID admin2 units
(SI Table S16) used in the balance table of included vs excluded admin2 units.

Downloads, once:
  1. Official admin2 boundaries (OCHA COD-AB, HDX) for Burkina Faso, Mali and
     Niger: the shapefile archive of each country's cod-ab package.
  2. FAO GAUL 2015 level-2 boundaries for the three countries (Earth Engine),
     used only to map Niger's post-2011 departments to the 36 departments
     reported by HFID.
  3. Two 1 km rasters on the 1/120-degree grid, window lon -12.5..16.5,
     lat 9..25.5 (Earth Engine):
       accessibility_2015_sahel.tif  travel time to the nearest city of
                                     50,000 or more (minutes; Weiss et al. 2018)
       cropland_frac_sahel.tif       share of 10 m ESA WorldCover 2020 pixels
                                     classified as cropland (class 40)
Population comes from the WorldPop 2020 1 km rasters already in data/raw/gis.
Zonal statistics are computed by district_characteristics_build.py, which does not
need Earth Engine or the internet.

Run:  uv run --with earthengine-api --with rasterio --with requests python
        scripts/acquire/district_characteristics_fetch.py --project GCP_PROJECT
Output: data/derived/covariates/
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.io import MemoryFile
from rasterio.transform import Affine

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/derived/covariates"

RES = 1 / 120
GRID_X0, GRID_Y0 = -180.0, 85.0
COL0, ROW0 = 20100, 7140          # lon -12.5, lat 25.5
WIDTH, HEIGHT = 3480, 1980        # to lon 16.5, lat 9.0
NODATA = -9999.0
TILE = 580                        # tiles of at most 580 x 495 pixels

ACCESS_ASSETS = [("Oxford/MAP/accessibility_to_cities_2015_v1_0", "accessibility"),
                 ("projects/malariaatlasproject/assets/accessibility/accessibility_to_cities/2015_v1_0", None)]
COUNTRIES = {"bfa": "Burkina Faso", "mli": "Mali", "ner": "Niger"}


# ---------------------------------------------------------------- COD-AB
def fetch_codab():
    for iso in COUNTRIES:
        dest = OUT / f"cod_ab_{iso}.zip"
        if dest.exists():
            print("exists", dest); continue
        meta = requests.get("https://data.humdata.org/api/3/action/package_show",
                            params={"id": f"cod-ab-{iso}"}, timeout=120).json()["result"]
        res = meta["resources"]
        def score(r):
            n = (r.get("name", "") + " " + r.get("url", "")).lower()
            f = (r.get("format") or "").lower()
            return (".zip" in n and ("shp" in n or f == "shp"), ".zip" in n, "adm" in n)
        res = sorted(res, key=score, reverse=True)
        r = res[0]
        print(f"{iso}: {r.get('name')} <- {r['url']}")
        with requests.get(r["url"], stream=True, timeout=600) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(1 << 20):
                    f.write(chunk)
        (OUT / f"cod_ab_{iso}_source.json").write_text(json.dumps(
            {"package": f"cod-ab-{iso}", "dataset_date": meta.get("dataset_date"),
             "resource": r.get("name"), "url": r["url"], "last_modified": r.get("last_modified")}, indent=1))


# ---------------------------------------------------------------- Earth Engine
def fetch_gaul(ee):
    dest = OUT / "gaul2015_adm2.geojson"
    if dest.exists():
        print("exists", dest); return
    fc = (ee.FeatureCollection("FAO/GAUL/2015/level2")
          .filter(ee.Filter.inList("ADM0_NAME", list(COUNTRIES.values())))
          .map(lambda f: f.simplify(100))
          .select(["ADM0_NAME", "ADM1_NAME", "ADM2_NAME", "ADM2_CODE"]))
    dest.write_text(json.dumps(fc.getInfo()))
    print("wrote", dest)


def fetch_window(ee, image, col, row, w, h, depth=0):
    """Array for one grid window; split it in two if Earth Engine refuses or times out."""
    x0, y0 = GRID_X0 + col * RES, GRID_Y0 - row * RES
    try:
        url = image.getDownloadURL({"crs": "EPSG:4326", "crs_transform": [RES, 0, x0, 0, -RES, y0],
                                    "dimensions": f"{w}x{h}", "format": "GEO_TIFF"})
        with urllib.request.urlopen(url, timeout=900) as resp:
            content = resp.read()
    except Exception as e:  # size limit, computation timeout, HTTP 4xx/5xx
        if max(w, h) < 32 or depth > 8:
            raise
        print(f"  split {w}x{h} at col {col} row {row}: {str(e)[:120]}", flush=True)
        time.sleep(2)
        if w >= h:
            a = fetch_window(ee, image, col, row, w // 2, h, depth + 1)
            b = fetch_window(ee, image, col + w // 2, row, w - w // 2, h, depth + 1)
            return np.hstack([a, b])
        a = fetch_window(ee, image, col, row, w, h // 2, depth + 1)
        b = fetch_window(ee, image, col, row + h // 2, w, h - h // 2, depth + 1)
        return np.vstack([a, b])
    with MemoryFile(content) as mem, mem.open() as src:
        t = src.transform
        if src.width != w or src.height != h or abs(t.c - x0) > 1e-6 or abs(t.f - y0) > 1e-6:
            raise RuntimeError(f"unexpected grid from Earth Engine: {src.width}x{src.height} {t}")
        return src.read(1)


def fetch_raster(ee, image, dest):
    if dest.exists():
        print("exists", dest); return
    arr = np.full((HEIGHT, WIDTH), NODATA, dtype="float32")
    th = int(np.ceil(HEIGHT / 4))
    tiles = [(r0, c0, min(TILE, WIDTH - c0), min(th, HEIGHT - r0))
             for r0 in range(0, HEIGHT, th) for c0 in range(0, WIDTH, TILE)]

    def one(t):  # tiles are fetched in parallel (cropland windows take ~20 s each)
        r0, c0, w, h = t
        arr[r0:r0 + h, c0:c0 + w] = fetch_window(ee, image, COL0 + c0, ROW0 + r0, w, h)
        print(f"  {dest.name}: rows {r0}-{r0 + h} cols {c0}-{c0 + w} done", flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, tiles))
    tr = Affine(RES, 0, GRID_X0 + COL0 * RES, 0, -RES, GRID_Y0 - ROW0 * RES)
    with rasterio.open(dest, "w", driver="GTiff", width=WIDTH, height=HEIGHT, count=1, dtype="float32",
                       crs="EPSG:4326", transform=tr, nodata=NODATA, compress="deflate") as dst:
        dst.write(arr, 1)
    print("wrote", dest, flush=True)


def access_image(ee):
    for asset, band in ACCESS_ASSETS:
        try:
            img = ee.Image(asset)
            img = img.select(band) if band else img.select([0])
            v = img.reduceRegion(ee.Reducer.first(), ee.Geometry.Point([2.1, 13.5]), 1000).getInfo()
            if v and list(v.values())[0] is not None:
                print("accessibility asset:", asset, v)
                return img.unmask(NODATA, False).toFloat()
        except Exception as e:
            print("asset failed:", asset, str(e)[:150])
    raise RuntimeError("no readable accessibility asset")


def cropland_image(ee):
    wc = ee.ImageCollection("ESA/WorldCover/v100").first().select("Map")
    frac = (wc.eq(40).toFloat()
            .reduceResolution(ee.Reducer.mean(), False, 65535)  # ~10,000 10 m pixels per 1 km cell
            .reproject(crs="EPSG:4326", crsTransform=[RES, 0, GRID_X0, 0, -RES, GRID_Y0]))
    return frac.unmask(NODATA, False).toFloat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fetch_codab()
    import ee
    ee.Initialize(project=a.project) if a.project else ee.Initialize()
    fetch_gaul(ee)
    fetch_raster(ee, access_image(ee), OUT / "accessibility_2015_sahel.tif")
    fetch_raster(ee, cropland_image(ee), OUT / "cropland_frac_sahel.tif")
    print("done")


if __name__ == "__main__":
    main()
