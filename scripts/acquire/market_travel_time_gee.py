"""Market-to-market motorised travel time (input to the travel-time
market-connection variants of the comparison models, SI S22-S24).

Neighbours by household accessibility: for every market, the least-cost
travel time (minutes) to every other market over the Malaria Atlas Project
2019 motorised friction surface (minutes per metre, ~1 km).  The friction band
is downloaded once from Earth Engine for a Sahel window and the least-cost
paths are computed locally with skimage.graph.MCP_Geometric, because
ee.Image.cumulativeCost is too slow for 57 sources at 1 km.  Borders are not
penalised by the surface itself; the output flags cross-border pairs, and the
within-country variant (ttc3 in scripts/model/train_comparison_model.py)
restricts neighbours to the same country.

Paths are confined to the download window.  Pixels without friction data get a
very large cost, and pairs that can only be joined across them are left missing.

The download needs an authenticated Earth Engine account (the same one used by
src/sahel_signals/data/build_gee_features.py); once the GeoTIFF exists, Earth
Engine is not needed.

Input:  data/derived/markets.csv (market, Country, latitude, longitude)
Output: data/derived/friction_2019_sahel.tif (friction band, EPSG:4326)
        data/derived/market_travel_time.csv
        (from_market, to_market, from_country, to_country, minutes, km_great_circle)

Run:  uv run --with scikit-image --with rasterio python scripts/acquire/market_travel_time_gee.py [--project GCP_PROJECT]
Then: bash scripts/model/train_comparison_models.sh tt3
"""
import argparse
import time
import urllib.request
from math import radians, sin, cos, atan2, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from skimage.graph import MCP_Geometric

ROOT = Path(__file__).resolve().parents[2]
TIF = ROOT / "data/derived/friction_2019_sahel.tif"

# Oxford/MAP/friction_surface_2019 is deprecated, and Earth Engine reports it as
# corrupted (every pixel read fails), so we use its named successor.
ASSET = "projects/malariaatlasproject/assets/accessibility/friction_surface/2019_v5_1"
BAND = "friction"

# Native grid of the asset, and the window snapped to it (lon -12.5..16.5, lat 9..24).
RES = 1 / 120
GRID_X0, GRID_Y0 = -180.0, 85.0
COL0, ROW0 = 20100, 7320
WIDTH, HEIGHT = 3480, 1800

NODATA = -9999.0
R_M = 6371000.0
NODATA_COST = 1e6       # minutes per pixel for cells without friction data
UNREACHED_MINUTES = 1e5  # a path at or above this crossed a no-data cell


def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(radians, (a1, o1, a2, o2))
    h = sin((a2 - a1) / 2) ** 2 + cos(a1) * cos(a2) * sin((o2 - o1) / 2) ** 2
    return 2 * 6371.0 * atan2(sqrt(h), sqrt(1 - h))


def fetch_tile(ee, image, col, row, w, h):
    """Return the friction array for one grid window, halving it if EE refuses the size."""
    x0, y0 = GRID_X0 + col * RES, GRID_Y0 - row * RES
    try:
        url = image.getDownloadURL({"bands": [BAND], "crs": "EPSG:4326",
                                    "crs_transform": [RES, 0, x0, 0, -RES, y0],
                                    "dimensions": f"{w}x{h}", "format": "GEO_TIFF"})
    except ee.EEException as e:
        if "must be less than or equal" not in str(e) or max(w, h) < 64:
            raise
        if w >= h:
            left = fetch_tile(ee, image, col, row, w // 2, h)
            right = fetch_tile(ee, image, col + w // 2, row, w - w // 2, h)
            return np.hstack([left, right])
        top = fetch_tile(ee, image, col, row, w, h // 2)
        bottom = fetch_tile(ee, image, col, row + h // 2, w, h - h // 2)
        return np.vstack([top, bottom])
    with urllib.request.urlopen(url, timeout=600) as resp:
        content = resp.read()
    with MemoryFile(content) as mem, mem.open() as src:
        got = src.transform
        if src.width != w or src.height != h or abs(got.c - x0) > 1e-6 or abs(got.f - y0) > 1e-6 or abs(got.a - RES) > 1e-9:
            raise RuntimeError(f"unexpected grid from Earth Engine: {src.width}x{src.height} {got}")
        return src.read(1)


def download_friction(project):
    import ee  # only needed for the one-off download
    ee.Initialize(project=project) if project else ee.Initialize()
    image = ee.Image(ASSET).select(BAND).unmask(NODATA, False).toFloat()
    arr = fetch_tile(ee, image, COL0, ROW0, WIDTH, HEIGHT)
    transform = Affine(RES, 0, GRID_X0 + COL0 * RES, 0, -RES, GRID_Y0 - ROW0 * RES)
    with rasterio.open(TIF, "w", driver="GTiff", width=WIDTH, height=HEIGHT, count=1, dtype="float32",
                       crs="EPSG:4326", transform=transform, nodata=NODATA, compress="deflate") as dst:
        dst.write(arr.astype("float32"), 1)
    print(f"wrote {TIF}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=None)
    args = ap.parse_args()
    if not TIF.exists():
        download_friction(args.project)

    with rasterio.open(TIF) as src:
        fric = src.read(1).astype("float64")
        west, north = src.transform.c, src.transform.f
    invalid = ~np.isfinite(fric) | (fric <= 0)
    print(f"grid {fric.shape}; no-data share {invalid.mean():.3%}", flush=True)

    # Cost per pixel (minutes) = friction (min/m) x pixel size (m), where the
    # pixel size is the mean of the N-S size and the latitude-corrected E-W size.
    rows = np.arange(fric.shape[0])
    lat = north - (rows + 0.5) * RES
    dy = R_M * np.radians(RES)
    dx = dy * np.cos(np.radians(lat))
    cost = fric * (0.5 * (dx + dy))[:, None]
    cost[invalid] = NODATA_COST

    mk = pd.read_csv(ROOT / "data/derived/markets.csv")
    mk["row"] = np.floor((north - mk.latitude) / RES).astype(int)
    mk["col"] = np.floor((mk.longitude - west) / RES).astype(int)
    outside = mk[(mk.row < 0) | (mk.row >= fric.shape[0]) | (mk.col < 0) | (mk.col >= fric.shape[1])]
    if len(outside):
        raise RuntimeError(f"markets outside the window: {list(outside.market)}")

    # A market that falls on a no-data pixel is moved to the nearest valid pixel.
    for i, r in mk.iterrows():
        if invalid[r.row, r.col]:
            rr, cc = np.nonzero(~invalid[max(r.row - 5, 0):r.row + 6, max(r.col - 5, 0):r.col + 6])
            if not len(rr):
                print(f"WARNING: no valid pixel near {r.market}", flush=True)
                continue
            rr, cc = rr + max(r.row - 5, 0), cc + max(r.col - 5, 0)
            k = np.argmin((rr - r.row) ** 2 + (cc - r.col) ** 2)
            mk.loc[i, ["row", "col"]] = [rr[k], cc[k]]
            print(f"moved {r.market} to nearest valid pixel", flush=True)

    ends = list(zip(mk.row, mk.col))
    mcp = MCP_Geometric(cost, fully_connected=True)
    out, t0 = [], time.time()
    for n, r in enumerate(mk.itertuples(), 1):
        cum, _ = mcp.find_costs(starts=[(r.row, r.col)], ends=ends, find_all_ends=True)
        for o in mk.itertuples():
            minutes = float(cum[o.row, o.col])
            if not np.isfinite(minutes) or minutes >= UNREACHED_MINUTES:
                minutes = np.nan
            out.append(dict(from_market=r.market, to_market=o.market, from_country=r.Country,
                            to_country=o.Country, minutes=minutes,
                            km_great_circle=hav(r.latitude, r.longitude, o.latitude, o.longitude)))
        print(f"{n}/{len(mk)} {r.market} ({time.time() - t0:.0f}s)", flush=True)
    out = pd.DataFrame(out)
    out.to_csv(ROOT / "data/derived/market_travel_time.csv", index=False)
    print(f"wrote {len(out)} pairs; missing minutes: {out.minutes.isna().sum()}")


if __name__ == "__main__":
    main()
