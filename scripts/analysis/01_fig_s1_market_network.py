"""
Analysis step 1 -- SI Fig. S1 (market network)

Maps the 57 markets and the three neighbour markets whose prices enter
each market's inputs (data/reference/market_neighbours_used.csv).

Inputs (read):
    data/processed/test.parquet
    data/processed/train.parquet
    data/processed/validation.parquet
    data/raw/gis/ne_10m_admin_0_countries.shp

Outputs (written):
    outputs/figures/FigS1_market_network.pdf
    outputs/figures/FigS1_market_network.png
    outputs/tables/market_nearest_neighbors.csv

Run:
    uv run python scripts/analysis/01_fig_s1_market_network.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Spatial-link map of the 57 WFP markets and their three nearest neighbours.

Visualises the spatial structure that underlies the multi-task
extension: for each market, draws a line to each of its three nearest
other-markets (Haversine distance on the sphere).  Within-country and
cross-country neighbour edges are distinguished by line style so the
reader can immediately see why Niger (geographically compact, mostly
intra-country neighbour links) benefits from the shared-encoder
extension while Mali and Burkina (whose nearest neighbours more often
cross borders) do not.

Outputs
-------
    outputs/figures/FigS1_market_network.png
    outputs/figures/FigS1_market_network.pdf
    outputs/tables/market_nearest_neighbors.csv
"""

from __future__ import annotations


from pathlib import Path

import matplotlib.patches as mpatches

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

from sahel_signals.config import load_config, setup_logging

from sahel_signals.visualization.style import set_pnas_style

# Country colours (consistent with other figures)
COUNTRY_COLOR = {
    "Burkina": "#1f77b4",   # blue
    "Mali":    "#d62728",   # red
    "Niger":   "#2ca02c",   # green
}

def _haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two points in degrees."""
    R = 6371.0088
    lat1r, lon1r = np.radians(lat1), np.radians(lon1)
    lat2r, lon2r = np.radians(lat2), np.radians(lon2)
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

def _compute_nearest_neighbors(markets_df: pd.DataFrame, k: int = 3):
    """Return (edges_df, nn_lookup).

    edges_df : rows of (src_market, src_country, nn_rank, dst_market,
               dst_country, distance_km, same_country)
    """
    n = len(markets_df)
    lat = markets_df["latitude"].to_numpy()
    lon = markets_df["longitude"].to_numpy()
    # Pairwise Haversine
    D = _haversine(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    np.fill_diagonal(D, np.inf)  # exclude self

    order = np.argsort(D, axis=1)  # ascending, so col 0 = nearest
    rows = []
    for i in range(n):
        for rank in range(k):
            j = order[i, rank]
            rows.append({
                "src_market":   markets_df.iloc[i]["market"],
                "src_country":  markets_df.iloc[i]["Country"],
                "nn_rank":      rank + 1,
                "dst_market":   markets_df.iloc[j]["market"],
                "dst_country":  markets_df.iloc[j]["Country"],
                "distance_km":  float(D[i, j]),
                "same_country": markets_df.iloc[i]["Country"]
                                 == markets_df.iloc[j]["Country"],
            })
    return pd.DataFrame(rows)

def _used_neighbor_edges(markets_df: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Edges (same columns as ``_compute_nearest_neighbors``) for the
    neighbours actually used in the model inputs, plus their match share."""
    used = pd.read_csv(root / "data/reference/market_neighbours_used.csv")
    m = markets_df.set_index("market")
    rows = []
    for _, r in used.sort_values(["market", "k"]).iterrows():
        a, b = m.loc[r["market"]], m.loc[r["neighbour"]]
        d = float(_haversine(a["latitude"], a["longitude"], b["latitude"], b["longitude"]))
        rows.append({"src_market": r["market"], "src_country": a["Country"], "nn_rank": int(r["k"]),
                     "dst_market": r["neighbour"], "dst_country": b["Country"], "distance_km": d,
                     "same_country": a["Country"] == b["Country"], "match_share": r["match_share"]})
    out = pd.DataFrame(rows)
    order = {mk: i for i, mk in enumerate(markets_df["market"])}
    return out.sort_values(["src_market", "nn_rank"], key=lambda c: c.map(order) if c.name == "src_market" else c).reset_index(drop=True)


def _load_country_borders(root: Path):
    """Read Natural Earth admin-0 borders for Burkina / Mali / Niger."""
    try:
        import geopandas as gpd
    except ImportError:
        print("  [!] geopandas not installed; borders will be skipped.")
        return None

    shp = root / "data" / "raw" / "gis" / "ne_10m_admin_0_countries.shp"
    if not shp.exists():
        print(f"  [!] shapefile not at {shp}; borders skipped.")
        return None
    world = gpd.read_file(shp)

    # Natural Earth uses "ISO_A3" or "ADM0_A3" for country codes
    target = {"BFA": "Burkina", "MLI": "Mali", "NER": "Niger"}
    code_col = "ADM0_A3" if "ADM0_A3" in world.columns else "ISO_A3"
    sub = world[world[code_col].isin(target.keys())].copy()
    sub["Country"] = sub[code_col].map(target)
    return sub

def main():
    setup_logging()
    cfg = load_config()
    root = Path(cfg.root)

    # ----- 1. Unique markets with coordinates -----
    # We pool train/val/test to make sure we get coords for every market
    # used anywhere in the pipeline.
    frames = []
    for split in ("train", "validation", "test"):
        p = getattr(cfg.paths.processed, split)
        if p.exists():
            df = pd.read_parquet(p)
            frames.append(df[["market", "Country", "latitude", "longitude"]])
    all_df = pd.concat(frames, ignore_index=True)
    markets = (all_df.drop_duplicates(subset=["market"])
                     .dropna(subset=["latitude", "longitude"])
                     .sort_values(["Country", "market"])
                     .reset_index(drop=True))
    n_markets = len(markets)
    print(f"Markets with coordinates: {n_markets}")
    print("Per-country counts:",
          markets.groupby("Country").size().to_dict())

    # ----- 2. Neighbours (k=3) -----
    # The edges are the neighbours whose prices the model's inputs actually
    # use (data/reference/market_neighbours_used.csv, recovered from the
    # 2003-2022 panel; see sahel_signals.data.neighbours_used), not a
    # recomputed distance ranking: the two differ for 16 markets, mostly
    # markets with identical coordinates, where distance ties can be broken
    # either way.  Distances are great-circle distances between the markets.
    edges = _used_neighbor_edges(markets, root)

    # Cross-border summary (the scientifically interesting bit)
    print("\nCross-border neighbour links (NN rank 1-3) by source country:")
    summary = (edges.groupby("src_country")
                     .agg(total_edges=("same_country", "size"),
                          intra=("same_country", "sum"))
                     .assign(cross=lambda d: d["total_edges"] - d["intra"],
                             intra_pct=lambda d: 100 * d["intra"] / d["total_edges"]))
    print(summary.to_string())
    print()

    # ----- 3. Borders -----
    borders = _load_country_borders(root)

    # ----- 4. Plot -----
    set_pnas_style()
    fig, ax = plt.subplots(figsize=(8, 6.5))

    # Country polygons (lightly shaded)
    if borders is not None:
        for _, row in borders.iterrows():
            color = COUNTRY_COLOR.get(row["Country"], "#cccccc")
            if hasattr(row.geometry, "exterior"):
                xs, ys = row.geometry.exterior.xy
                ax.fill(xs, ys, color=color, alpha=0.08, zorder=1)
                ax.plot(xs, ys, color="#555555", linewidth=0.6, zorder=2)
            else:
                # MultiPolygon
                for poly in row.geometry.geoms:
                    xs, ys = poly.exterior.xy
                    ax.fill(xs, ys, color=color, alpha=0.08, zorder=1)
                    ax.plot(xs, ys, color="#555555", linewidth=0.6, zorder=2)

    # Edges (grey = within-country, orange dashed = cross-border)
    lookup = {m: (lat, lon) for m, lat, lon in zip(
        markets["market"], markets["latitude"], markets["longitude"]
    )}
    for _, e in edges.iterrows():
        y1, x1 = lookup[e.src_market]
        y2, x2 = lookup[e.dst_market]
        if e.same_country:
            ax.plot([x1, x2], [y1, y2],
                    color="#7f7f7f", linewidth=0.4, alpha=0.5, zorder=3)
        else:
            ax.plot([x1, x2], [y1, y2],
                    color="#ff7f0e", linewidth=0.7, alpha=0.7,
                    linestyle=(0, (3, 2)), zorder=4)

    # Markets (dots)
    for country, color in COUNTRY_COLOR.items():
        sub = markets[markets["Country"] == country]
        ax.scatter(sub["longitude"], sub["latitude"],
                   s=42, color=color, edgecolors="white", linewidths=0.8,
                   zorder=5, label=f"{country} (n={len(sub)})")

    # Country labels — placed on country centroid
    if borders is not None:
        for _, row in borders.iterrows():
            c = row.geometry.centroid
            ax.text(c.x, c.y, row["Country"],
                    fontsize=11, fontweight="bold",
                    color=COUNTRY_COLOR.get(row["Country"], "#333"),
                    alpha=0.75, ha="center", va="center", zorder=6)

    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"Market spatial network: each of {n_markets} markets "
                 f"linked to the 3 neighbours used in its inputs", fontweight="bold")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)

    # Legend: markets + edge types
    market_handles, market_labels = ax.get_legend_handles_labels()
    edge_handles = [
        mpatches.Patch(color="#7f7f7f", label="within-country NN edge"),
        mpatches.Patch(color="#ff7f0e", label="cross-border NN edge"),
    ]
    leg1 = ax.legend(handles=market_handles, labels=market_labels,
                     loc="lower left", fontsize=8, title="Markets",
                     title_fontsize=8, framealpha=0.9)
    ax.add_artist(leg1)
    ax.legend(handles=edge_handles, loc="lower right", fontsize=8,
              title="Edges", title_fontsize=8, framealpha=0.9)

    # Cross-border summary as a text box
    lines = ["NN within-country share:"]
    for country, row in summary.iterrows():
        lines.append(f"  {country}: {row['intra_pct']:.0f}%")
    ax.text(0.02, 0.97, "\n".join(lines), transform=ax.transAxes,
            fontsize=8, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#cccccc", linewidth=0.4))

    plt.tight_layout()

    out_dir = root / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        fig.savefig(out_dir / f"FigS1_market_network.{fmt}", dpi=200,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure saved: {out_dir / 'FigS1_market_network.png'}")
    print(f"              {out_dir / 'FigS1_market_network.pdf'}")

    # ----- 5. Save the edge table -----
    out_csv = root / "outputs" / "tables" / "market_nearest_neighbors.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    edges.to_csv(out_csv, index=False, float_format="%.3f")
    print(f"Edge table:   {out_csv}")

if __name__ == "__main__":
    main()
