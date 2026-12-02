"""
Shared plotting style for PNAS-quality figures.

PNAS figure guidelines:
- Single column: 8.7 cm (3.42 in) wide
- 1.5 column: 11.4 cm (4.49 in) wide
- Double column: 17.8 cm (7 in) wide
- Font: Helvetica/Arial, or serif for body text
- Minimum font size: 6-8 pt
- Line weights: >= 0.5 pt
- High DPI: 600 for final
"""

from __future__ import annotations

import matplotlib as mpl

TRAFFIC_LIGHT_COLORS = {
    "Green": "#2E7D32",
    "Yellow": "#F9A825",
    "Red": "#C62828",
}

TRAFFIC_LIGHT_ORDER = ["Green", "Yellow", "Red"]

# Multi-tier operational palette (WFP / IFRC FbF trigger menu)
TIER_COLORS = {
    "None":     "#e8e8e8",
    "Silver":   "#9e9e9e",
    "Gold":     "#F9A825",
    "Platinum": "#C62828",
}
TIER_ORDER = ["None", "Silver", "Gold", "Platinum"]

COUNTRY_COLORS = {
    "Burkina": "#1f77b4",
    "Mali": "#d62728",
    "Niger": "#2ca02c",
    "All": "#444444",
}

# Quantile colors following Wick et al. (2021)
QUANTILE_COLORS = {
    0.10: "#1f77b4",  # blue
    0.30: "#2ca02c",  # green
    0.50: "#000000",  # black
    0.70: "#d62728",  # red
    0.90: "#bcbd22",  # olive/yellow
    0.97: "#9467bd",  # purple
}

QUANTILE_MARKERS = {
    0.10: "v",
    0.30: "<",
    0.50: "o",
    0.70: ">",
    0.90: "^",
    0.97: "s",
}

FIGURE_SIZES = {
    "single_col": (3.42, 3.0),
    "1_5_col": (4.49, 3.5),
    "double_col": (7.0, 5.25),
    "double_col_square": (7.0, 7.0),
    "double_col_tall": (7.0, 8.5),
}


def set_pnas_style():
    """Apply PNAS-compatible matplotlib style."""
    mpl.rcParams.update({
        # Figure
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,

        # Fonts — Arial/Helvetica equivalent for PNAS
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,

        # Axes
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,

        # Grid
        "grid.alpha": 0.25,
        "grid.linewidth": 0.4,
        "grid.color": "#999999",

        # Ticks
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.direction": "out",
        "ytick.direction": "out",

        # Lines
        "lines.linewidth": 1.0,
        "lines.markersize": 4,

        # Legend
        "legend.frameon": False,
        "legend.handlelength": 1.5,
    })
