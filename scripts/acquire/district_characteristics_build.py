"""District characteristics of all 131 HFID admin2 units in Burkina Faso,
Mali and Niger, used in the balance table of included vs excluded units
(Table S16).

Characteristics (one value per admin2 unit, official COD-AB boundaries):
  pop_2020           population, WorldPop 2020 (1 km density x pixel area)
  log_pop            log of pop_2020
  access_min_popw    travel time to the nearest city of 50,000 or more,
                     population-weighted mean (minutes; Weiss et al. 2018)
  access_min_area    the same, area mean
  cropland_share     share of the unit's area classified as cropland in
                     ESA WorldCover 2020 (10 m, aggregated to 1 km)
  dist_capital_km    great-circle distance from the unit's centroid to the
                     national capital
  area_km2           area of the unit

HFID reports the admin2 units in place before the recent reforms (45
provinces in Burkina Faso, 50 cercles in Mali, 36 departments in Niger),
while the current COD-AB has 47, 160 and 67 units, and the old units are
not unions of the new ones in every case.  The old units are therefore the
GAUL 2015 level-2 polygons (Niamey's three communes merged), clipped to the
COD-AB national boundary; the COD-AB units inside each are listed in
source_units.  GAUL names are matched to HFID names (ALIAS for spellings).

Inputs: data/derived/covariates/ (district_characteristics_fetch.py),
        data/raw/gis/worldpop_{bfa,mli,ner}.tif, data/raw/hfid/HFID_hv1.csv
Output: data/derived/covariates/admin2_characteristics.csv
        (Country, admin1_norm, admin2_norm, source units, characteristics)

Run: uv run --with geopandas --with rasterio python scripts/acquire/district_characteristics_build.py
"""
from __future__ import annotations

import zipfile
from math import radians, sin, cos, atan2, sqrt
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds

from sahel_signals.data.load_hfid import _normalize_admin_name

ROOT = Path(__file__).resolve().parents[2]
COV = ROOT / "data/derived/covariates"
ISO = {"bfa": "Burkina", "mli": "Mali", "ner": "Niger"}
HFID_COUNTRY = {"Burkina Faso": "Burkina", "Mali": "Mali", "Niger": "Niger"}
CAPITAL = {"Burkina": (12.3714, -1.5197), "Mali": (12.6392, -8.0029), "Niger": (13.5116, 2.1254)}
R_KM = 6371.0088

# HFID spelling -> boundary spelling (after _normalize_admin_name), filled from the
# unmatched names printed on the first run.
ALIAS: dict[tuple[str, str], str] = {
    ("Burkina", "KOMANDJOARI"): "KOMONJDJARI",
    ("Niger", "BOBOYE"): "BIRNI N'GAOURE", ("Niger", "DOGON-DOUTCHI"): "DOGONDOUTCHI",
    ("Niger", "BKONNI"): "BIRNI N'KONNI", ("Niger", "TCHIN-TABARADE"): "TCHIN TABARADENE",
    ("Niger", "TILLABERY"): "TILLABERI", ("Niger", "MATAMEYE"): "MATAMEY", ("Niger", "MIRRIAH"): "MIRIA",
}


def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(radians, (a1, o1, a2, o2))
    h = sin((a2 - a1) / 2) ** 2 + cos(a1) * cos(a2) * sin((o2 - o1) / 2) ** 2
    return 2 * R_KM * atan2(sqrt(h), sqrt(1 - h))


def read_codab(iso):
    z = COV / f"cod_ab_{iso}.zip"
    names = zipfile.ZipFile(z).namelist()
    shp = [n for n in names if n.lower().endswith(f"{iso}_admin2.shp")]
    if not shp:
        raise RuntimeError(f"no admin2 shapefile in {z}: {names[:20]}")
    g = gpd.read_file(f"zip://{z}!{shp[0]}").to_crs(4326)
    g["adm2"] = g["adm2_name1"].fillna(g["adm2_name"]) if "adm2_name1" in g else g["adm2_name"]
    g["adm1"] = g["adm1_name1"].fillna(g["adm1_name"]) if "adm1_name1" in g else g["adm1_name"]
    g["pcode"] = g["adm2_pcode"]
    g["Country"] = ISO[iso]
    return g[["Country", "adm1", "adm2", "pcode", "geometry"]]


def old_units(g, country):
    """HFID-era admin2 units: GAUL 2015 level-2 polygons (Niamey's three
    communes merged), clipped to the COD-AB national boundary."""
    gaul = gpd.read_file(COV / "gaul2015_adm2.geojson").to_crs(4326)
    gaul = gaul[gaul.ADM0_NAME == country][["ADM1_NAME", "ADM2_NAME", "geometry"]].copy()
    gaul.loc[gaul.ADM2_NAME.str.startswith("Commune"), "ADM2_NAME"] = "Niamey"
    gaul = gaul.dissolve(by="ADM2_NAME", aggfunc={"ADM1_NAME": "first"}).reset_index()
    outline = g.geometry.union_all()
    gaul["geometry"] = gaul.geometry.intersection(outline)
    # current COD-AB units whose representative point falls in each old unit
    pts = g.copy(); pts["geometry"] = g.representative_point()
    j = gpd.sjoin(pts, gaul[["ADM2_NAME", "geometry"]], how="left", predicate="within")
    src = j.groupby("ADM2_NAME")["adm2"].apply(lambda s: "; ".join(sorted(s)))
    gaul["source_units"] = gaul.ADM2_NAME.map(src).fillna("")
    gaul["Country"] = g["Country"].iloc[0]
    gaul = gaul.rename(columns={"ADM1_NAME": "adm1", "ADM2_NAME": "adm2"})
    gaul["pcode"] = ""
    return gaul[["Country", "adm1", "adm2", "source_units", "pcode", "geometry"]]


def pixel_area_km2(transform, rows):
    lat = transform.f + (rows + 0.5) * transform.e
    return (R_KM * np.radians(abs(transform.e))) * (R_KM * np.radians(transform.a)) * np.cos(np.radians(lat))


def zonal(geom, src, arr=None):
    """Values, pixel areas and centre coordinates of the cells of src whose centre lies in geom."""
    win = from_bounds(*geom.bounds, transform=src.transform).round_offsets().round_lengths()
    win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
    a = src.read(1, window=win, masked=True) if arr is None else None
    tr = src.window_transform(win)
    m = ~geometry_mask([geom], out_shape=(int(win.height), int(win.width)), transform=tr, all_touched=False)
    rr, cc = np.nonzero(m)
    vals = np.ma.filled(a[rr, cc].astype(float), np.nan)
    area = pixel_area_km2(tr, rr)
    x = tr.c + (cc + 0.5) * tr.a
    y = tr.f + (rr + 0.5) * tr.e
    return vals, area, x, y


def sample(src, x, y, arr):
    r, c = rasterio.transform.rowcol(src.transform, x, y)
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < arr.shape[0]) & (c >= 0) & (c < arr.shape[1])
    v = np.full(len(x), np.nan)
    v[ok] = arr[r[ok], c[ok]]
    return v


def main():
    units = []
    for iso in ISO:
        g = read_codab(iso)
        print(iso, len(g), "COD-AB admin2 units")
        g = old_units(g, {"bfa": "Burkina Faso", "mli": "Mali", "ner": "Niger"}[iso])
        print("  ->", len(g), "GAUL 2015 level-2 units")
        units.append(g)
    U = gpd.GeoDataFrame(pd.concat(units, ignore_index=True), crs=4326)
    U["admin2_norm"] = U["adm2"].astype(str).apply(_normalize_admin_name)

    acc_src = rasterio.open(COV / "accessibility_2015_sahel.tif")
    acc = acc_src.read(1).astype(float); acc[acc < 0] = np.nan
    crop_src = rasterio.open(COV / "cropland_frac_sahel.tif")
    rows = []
    for i, u in U.iterrows():
        geom = u.geometry
        with rasterio.open(ROOT / f"data/raw/gis/worldpop_{[k for k, v in ISO.items() if v == u.Country][0]}.tif") as wp:
            dens, area, x, y = zonal(geom, wp)
        dens = np.where(np.isfinite(dens) & (dens >= 0), dens, 0.0)
        pop = dens * area
        a = sample(acc_src, x, y, acc)
        okp = np.isfinite(a) & (pop > 0)
        cvals, carea, cx, cy = zonal(geom, crop_src)
        cvals[cvals < 0] = np.nan
        okc = np.isfinite(cvals)
        aa = sample(acc_src, cx, cy, acc)
        oka = np.isfinite(aa)
        cen = gpd.GeoSeries([geom], crs=4326).to_crs(6933).centroid.to_crs(4326).iloc[0]
        lat0, lon0 = CAPITAL[u.Country]
        rows.append(dict(pop_2020=pop.sum(),
                         access_min_popw=np.sum(a[okp] * pop[okp]) / pop[okp].sum() if okp.any() else np.nan,
                         access_min_area=np.sum(aa[oka] * carea[oka]) / carea[oka].sum() if oka.any() else np.nan,
                         cropland_share=np.sum(cvals[okc] * carea[okc]) / carea[okc].sum() if okc.any() else np.nan,
                         dist_capital_km=hav(cen.y, cen.x, lat0, lon0),
                         area_km2=gpd.GeoSeries([geom], crs=4326).to_crs(6933).area.iloc[0] / 1e6))
    U = pd.concat([U.drop(columns="geometry").reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    U["log_pop"] = np.log(U["pop_2020"])

    # match to the HFID universe
    h = pd.read_csv(ROOT / "data/raw/hfid/HFID_hv1.csv", usecols=["year_month", "ADMIN0", "ADMIN1", "ADMIN2", "rcsi_rt mean"])
    h = h[h.ADMIN0.isin(HFID_COUNTRY) & h["rcsi_rt mean"].notna() & h.year_month.between("2020-10", "2023-12")]
    hf = h[["ADMIN0", "ADMIN1", "ADMIN2"]].drop_duplicates()
    hf["Country"] = hf.ADMIN0.map(HFID_COUNTRY)
    hf["admin2_norm"] = hf.ADMIN2.apply(_normalize_admin_name)
    hf["admin1_norm"] = hf.ADMIN1.apply(_normalize_admin_name)
    hf["key"] = [ALIAS.get((c, a), a) for c, a in zip(hf.Country, hf.admin2_norm)]
    m = hf.merge(U.rename(columns={"admin2_norm": "key"}), on=["Country", "key"], how="left", indicator=True)
    miss = m[m._merge == "left_only"]
    if len(miss):
        print("UNMATCHED HFID units:")
        for c, g in miss.groupby("Country"):
            cand = sorted(set(U.loc[U.Country == c, "admin2_norm"]) - set(hf.loc[hf.Country == c, "key"]))
            print(f"  {c}: {list(g.admin2_norm)}\n    unused boundary names: {cand}")
    dup = m[m.duplicated(["Country", "admin2_norm"], keep=False)]
    if len(dup):
        print("DUPLICATE matches:", dup[["Country", "admin2_norm", "adm2"]].to_string())
    out = m.drop(columns=["_merge", "key", "ADMIN0", "ADMIN1", "ADMIN2"])
    out.to_csv(COV / "admin2_characteristics.csv", index=False)
    print(f"wrote {COV / 'admin2_characteristics.csv'}: {len(out)} units, {out.pop_2020.notna().sum()} with values")
    print(out.groupby("Country")[["pop_2020", "access_min_popw", "cropland_share", "dist_capital_km"]].median().round(2))


if __name__ == "__main__":
    main()
