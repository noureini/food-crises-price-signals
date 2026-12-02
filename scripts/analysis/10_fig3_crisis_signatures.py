"""
Analysis step 10 -- Fig. 3

z-lift of each density signal during each crisis core window (Mann-Whitney
tests).

Inputs (read):
    outputs/tables/food_price_signals_market_by_row.csv

Outputs (written):
    outputs/figures/Fig3_crisis_signatures.pdf
    outputs/figures/Fig3_crisis_signatures.png
    outputs/tables/crisis_signatures.csv

Run:
    uv run python scripts/analysis/10_fig3_crisis_signatures.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Crisis signature analysis: do different documented crises activate
different density-derived signals?

This closes the argument opened by the crisis-heterogeneity analysis
(step 08):
  * Step 08 shows that the Youden-optimal price threshold varies
    across the five documented Sahel crises -- no universal tau works.
  * If that heterogeneity is REAL (not an artifact of thresholds
    themselves), then the four density-derived signals
        U_t, H_t, D_t, kappa_t
    should differ in their activation pattern across crises.

Method
------
For each of the five crises (2005, 2008, 2012, 2018, 2022) and each of
the four signals, compute the STANDARDIZED LIFT during the crisis
window for the primary-affected countries:

    z_lift(crisis, signal) = (mean(signal | crisis)  -  mu_0(signal))
                              / sigma_0(signal)

where mu_0, sigma_0 are computed over all non-crisis market-months in
the full panel (train + val + test + extended).  A z-lift > 0 means
the signal was elevated during the crisis; z-lifts differ across
crises iff the crises activate different facets of the predictive
density.

Statistical tests
  - Per signal, Kruskal-Wallis across five crisis groups: does the
    signal's crisis-period distribution depend on which crisis?
  - Per crisis, the argmax-signal tells us which facet dominated.

Output
------
    outputs/figures/Fig3_crisis_signatures.{pdf,png}
    outputs/tables/crisis_signatures.csv
"""

from __future__ import annotations


import warnings

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

try:
    import seaborn as sns
    _HAS_SEABORN = True
except ImportError:
    sns = None
    _HAS_SEABORN = False

from scipy import stats

from sahel_signals.config import load_config, setup_logging

warnings.filterwarnings("ignore", category=RuntimeWarning)

warnings.filterwarnings("ignore", category=FutureWarning)

CRISES = [
    {"id": "2005",  "label": "2005 Niger",
     "start": "2005-03", "end": "2005-11",
     "primary": ["Niger"]},
    {"id": "2008",  "label": "2008 Global food crisis",
     "start": "2007-06", "end": "2008-09",
     "primary": ["Burkina", "Mali", "Niger"]},
    {"id": "2012",  "label": "2012 Sahel drought",
     "start": "2011-06", "end": "2012-09",
     "primary": ["Burkina", "Mali", "Niger"]},
    {"id": "2018",  "label": "2018 Regional conflict",
     "start": "2017-03", "end": "2018-12",
     "primary": ["Burkina", "Mali"]},
    {"id": "2022",  "label": "2022 Compound (COVID+Ukraine)",
     "start": "2020-06", "end": "2022-12",
     "primary": ["Burkina", "Mali", "Niger"]},
]

# Row labels mark which crisis windows fall in the MDN's training/validation
# period (2003-2019) and which are out of sample.
MARK_SAMPLE = True
if MARK_SAMPLE:
    for _c in CRISES:
        _c["mark"] = "out of sample" if _c["start"] >= "2020" else "in sample"

SIGNALS = ["U", "H", "D", "kappa"]

SIGNAL_LABELS = {
    "U":     r"$\mathcal{U}_t$  upside",
    "H":     r"$H_t$  entropy",
    "D":     r"$\mathcal{D}_t$  regime dist",
    "kappa": r"$\kappa_t$  tilt",
}

def load_signals(cfg) -> pd.DataFrame:
    # Step 07 (density signals) writes the market-level signals to
    # `food_price_signals_market_by_row.csv`; the alternative name
    # `food_price_signals_by_row.csv` (without the
    # `_market_` infix) is accepted as a fallback if the first is
    # absent.
    root = Path(cfg.root)
    candidates = [
        root / "outputs/tables/food_price_signals_market_by_row.csv",
        root / "outputs/tables/food_price_signals_by_row.csv",
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path, parse_dates=["Date"])
    raise FileNotFoundError(
        f"Neither of {[str(p) for p in candidates]} exists.  "
        f"Run scripts/analysis/07_density_signals.py first."
    )

def label_crises(df: pd.DataFrame) -> pd.DataFrame:
    """Attach crisis_id to each row if it falls in a crisis window for
    a primary-affected country.  Non-crisis rows get crisis_id = None."""
    out = df.copy()
    out["crisis_id"] = None
    for c in CRISES:
        start = pd.to_datetime(c["start"])
        end = pd.to_datetime(c["end"])
        mask = ((out["Date"] >= start) & (out["Date"] <= end)
                & out["Country"].isin(c["primary"]))
        out.loc[mask, "crisis_id"] = c["id"]
    return out

def compute_lift(df: pd.DataFrame) -> pd.DataFrame:
    """Z-lift of each signal for each crisis, standardised against the
    non-crisis pool (all rows whose crisis_id is None)."""
    non_crisis = df[df["crisis_id"].isna()].copy()
    mu_0 = non_crisis[SIGNALS].mean()
    sd_0 = non_crisis[SIGNALS].std().replace(0, np.nan)

    rows = []
    for c in CRISES:
        sub = df[df["crisis_id"] == c["id"]]
        if len(sub) == 0:
            continue
        for s in SIGNALS:
            mean_c = float(sub[s].mean())
            z = (mean_c - mu_0[s]) / sd_0[s]
            # Statistical test vs non-crisis pool on THIS signal
            u_stat, p_val = stats.mannwhitneyu(
                sub[s].dropna(), non_crisis[s].dropna(),
                alternative="two-sided",
            )
            rows.append({
                "crisis_id": c["id"],
                "crisis_label": c["label"],
                "signal": s,
                "n_crisis": int(len(sub)),
                "mean_crisis": mean_c,
                "mean_non_crisis": float(mu_0[s]),
                "sd_non_crisis": float(sd_0[s]),
                "z_lift": float(z),
                "mw_p": float(p_val),
            })
    return pd.DataFrame(rows)

def kw_across_crises(df: pd.DataFrame) -> pd.DataFrame:
    """For each signal, Kruskal-Wallis across the five crisis groups.
    A significant p-value means signal activation distributions differ
    across crises (the empirical heterogeneity claim)."""
    rows = []
    for s in SIGNALS:
        groups = [df.loc[df["crisis_id"] == c["id"], s].dropna()
                   for c in CRISES]
        groups = [g for g in groups if len(g) >= 10]
        if len(groups) < 3:
            continue
        try:
            H, p = stats.kruskal(*groups)
        except ValueError:
            H, p = np.nan, np.nan
        rows.append({
            "signal": s,
            "n_crises": len(groups),
            "kruskal_H": float(H),
            "kruskal_p": float(p),
        })
    return pd.DataFrame(rows)

def build_figure(lift_df: pd.DataFrame, kw_df: pd.DataFrame,
                   out_path: Path) -> None:
    """Two-panel publication figure.

    Layout (single row):
       (a)  Z-lift heatmap (5 crises x 4 signals) -- the wide left.
       (b)  Dominant-signal bars per crisis        -- narrower right.

    The Kruskal-Wallis cross-crisis test (formerly an in-figure
    panel) lives in the figure caption / notes -- four numbers do
    not need a graphical panel.
    """
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["font.family"] = "DejaVu Sans"
    if _HAS_SEABORN:
        sns.set_theme(context="paper", style="ticks", font_scale=1.0)

    fig = plt.figure(figsize=(13.4, 5.0), constrained_layout=False)
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.55, 1.0],
        left=0.085, right=0.985, top=0.83, bottom=0.14,
        wspace=0.32,
    )
    ax_heat = fig.add_subplot(gs[0, 0])
    ax_arg  = fig.add_subplot(gs[0, 1])
    _ = kw_df  # consumed by the caption text, not the figure

    # Pivot to matrix (crises x signals)
    crisis_order = [c["id"] for c in CRISES]
    crisis_lbls  = [c["label"] for c in CRISES]
    heat_lbls = ([f"{c['label']}\n({c['mark']})" for c in CRISES] if MARK_SAMPLE else crisis_lbls)
    mat = (lift_df.pivot(index="crisis_id", columns="signal",
                          values="z_lift")
            .reindex(index=crisis_order, columns=SIGNALS))
    annot = np.array([[
        ("***" if row["mw_p"] < 0.001 else "**"
            if row["mw_p"] < 0.01 else "*"
            if row["mw_p"] < 0.05 else "")
        for s in SIGNALS
        for row in [lift_df[(lift_df["crisis_id"] == cid)
                              & (lift_df["signal"] == s)].iloc[0]]]
        for cid in crisis_order
    ])
    value_annot = np.array([[
        f"{mat.loc[cid, s]:+.2f}\n{annot[i, j]}"
        for j, s in enumerate(SIGNALS)]
        for i, cid in enumerate(crisis_order)
    ])

    # ─── Panel (a) heatmap ───────────────────────────────────────────
    if _HAS_SEABORN:
        sns.heatmap(
            mat.values, ax=ax_heat,
            cmap="RdBu_r", center=0, vmin=-2.0, vmax=2.0,
            annot=value_annot, fmt="",
            xticklabels=[SIGNAL_LABELS[s] for s in SIGNALS],
            yticklabels=heat_lbls,
            cbar_kws={"label": "z-lift vs non-crisis pool",
                       "shrink": 0.78, "pad": 0.02},
            linewidths=0.6, linecolor="white",
            annot_kws={"fontsize": 10.2, "fontweight": "semibold"},
        )
        ax_heat.set_xticklabels(
            [SIGNAL_LABELS[s] for s in SIGNALS],
            rotation=0, fontsize=10.2,
        )
        ax_heat.set_yticklabels(heat_lbls, rotation=0, fontsize=10.2)
    else:
        im = ax_heat.imshow(mat.values, cmap="RdBu_r",
                             vmin=-2.0, vmax=2.0, aspect="auto")
        ax_heat.set_xticks(range(len(SIGNALS)))
        ax_heat.set_xticklabels([SIGNAL_LABELS[s] for s in SIGNALS],
                                  rotation=0, fontsize=10.2)
        ax_heat.set_yticks(range(len(crisis_order)))
        ax_heat.set_yticklabels(heat_lbls, fontsize=10.2)
        plt.colorbar(im, ax=ax_heat, shrink=0.78, pad=0.02,
                      label="z-lift vs non-crisis pool")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax_heat.text(j, i, value_annot[i, j],
                             ha="center", va="center",
                             fontsize=10.2, fontweight="semibold")

    ax_heat.set_title(
        "(a)  Signal lift during each crisis",
        fontsize=11.6, loc="left", pad=10,
    )
    # Star-significance legend lives in the caption, not the figure.

    # ─── Panel (b) dominant signal bars ──────────────────────────────
    argmax_sig = mat.abs().idxmax(axis=1)
    argmax_val = mat.abs().max(axis=1)
    colors = {"U": "#C44E3F", "H": "#205B8F",
              "D": "#8B4F9F", "kappa": "#2E8B57"}
    bar_colors = [colors[argmax_sig.loc[cid]] for cid in crisis_order]
    ax_arg.barh(range(len(crisis_order)), argmax_val.values,
                  color=bar_colors, alpha=0.88, edgecolor="white",
                  linewidth=0.8)
    # Right-padding sized so the longest signal label fits without
    # clipping.  The longest label is "$\mathcal{D}_t$ regime dist
    # $\uparrow$" -- about 18 chars at fontsize 9.6.  We pad by an
    # absolute increment in data units (0.55 |z-lift|) on top of the
    # bar maximum, which works regardless of the bar magnitudes.
    xmax = float(argmax_val.max()) + 0.55
    for i, cid in enumerate(crisis_order):
        sig = argmax_sig.loc[cid]
        val = argmax_val.loc[cid]
        direction = r"$\uparrow$" if mat.loc[cid, sig] > 0 \
                       else r"$\downarrow$"
        ax_arg.text(val + 0.04, i,
                     f"{SIGNAL_LABELS[sig]}  {direction}",
                     va="center", ha="left", fontsize=9.6,
                     color=colors[sig], fontweight="semibold")
    ax_arg.set_yticks(range(len(crisis_order)))
    ax_arg.set_yticklabels([l.replace(" (COVID+Ukraine)", "") for l in crisis_lbls] if MARK_SAMPLE else crisis_lbls, fontsize=10.0)
    ax_arg.set_xlabel(r"$|z\text{-lift}|$  (dominant-signal magnitude)",
                       fontsize=10.0)
    ax_arg.set_xlim(0, xmax)
    ax_arg.invert_yaxis()
    ax_arg.grid(axis="x", alpha=0.22)
    ax_arg.spines["top"].set_visible(False)
    ax_arg.spines["right"].set_visible(False)
    ax_arg.set_title(
        r"(b)  Dominant signal per crisis",
        fontsize=11.4, loc="left", pad=8,
    )

    # ─── Suptitle ──────────────────────────────────────────────────
    fig.suptitle(
        "Crisis signatures: density-derived signals activate "
        "differently across the five documented Sahel crises",
        fontsize=12.8, y=0.94, x=0.5,
    )

    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    fig.savefig(out_path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

def main():
    setup_logging()
    cfg = load_config()
    root = Path(cfg.root)
    out_dir = root / "outputs"
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("  Crisis signatures:  do different crises activate different")
    print("  density-derived signals?")
    print("=" * 78)

    sig = load_signals(cfg)
    sig = label_crises(sig)
    print(f"  Total rows (train+val+test+ext): {len(sig):,}")
    print(f"  Crisis-labelled rows:")
    for c in CRISES:
        n = (sig["crisis_id"] == c["id"]).sum()
        print(f"    {c['id']:<6} ({c['label']:<32}): "
              f"n={n:>4d}  ({'/'.join(c['primary'])})")
    print(f"  Non-crisis rows: {sig['crisis_id'].isna().sum():,}")

    lift = compute_lift(sig)
    print("\n  Signal lift per crisis (z vs non-crisis pool):")
    print(f"    {'crisis':<6} {'signal':<6} {'n':>5} "
          f"{'mean_crisis':>13} {'mean_0':>8}  {'z_lift':>8}  {'MW p':>8}")
    for _, r in lift.iterrows():
        stars = ("***" if r["mw_p"] < 0.001 else "** "
                 if r["mw_p"] < 0.01 else "*  "
                 if r["mw_p"] < 0.05 else "   ")
        print(f"    {r['crisis_id']:<6} {r['signal']:<6} "
              f"{int(r['n_crisis']):>5d} "
              f"{r['mean_crisis']:>+13.4f} {r['mean_non_crisis']:>+8.4f}  "
              f"{r['z_lift']:>+8.3f}  {r['mw_p']:>8.2g}{stars}")

    kw = kw_across_crises(sig)
    print("\n  Kruskal-Wallis across crisis groups (each signal):")
    print(f"    {'signal':<6} {'n_crises':>9}  {'H':>8}  {'p':>10}")
    for _, r in kw.iterrows():
        print(f"    {r['signal']:<6} {int(r['n_crises']):>9d}  "
              f"{r['kruskal_H']:>8.2f}  {r['kruskal_p']:>10.2g}")

    # Argmax signal per crisis
    print("\n  Dominant signal per crisis (argmax |z_lift|):")
    for c in CRISES:
        sub = lift[lift["crisis_id"] == c["id"]]
        if len(sub) == 0:
            continue
        best = sub.iloc[sub["z_lift"].abs().argmax()]
        direction = "up" if best["z_lift"] > 0 else "down"
        print(f"    {c['id']:<6} ({c['label']:<32}):  "
              f"{best['signal']:<6} z={best['z_lift']:+.3f} ({direction})")

    # Save
    csv = out_dir / "tables" / "crisis_signatures.csv"
    lift.to_csv(csv, index=False, float_format="%.6g")
    fig_path = out_dir / "figures" / "Fig3_crisis_signatures.pdf"
    build_figure(lift, kw, fig_path)

    print("\n" + "=" * 78)
    print(f"Saved figure:  {fig_path}")
    print(f"Saved table:   {csv}")

    print("\n  Paper-ready takeaway:")
    n_sig_KW = int((kw["kruskal_p"] < 0.05).sum())
    print(f"    * {n_sig_KW}/{len(kw)} signals show crisis-group "
          f"heterogeneity at p<0.05 (Kruskal-Wallis).")
    dominant = {}
    for c in CRISES:
        sub = lift[lift["crisis_id"] == c["id"]]
        if len(sub) == 0:
            continue
        best = sub.iloc[sub["z_lift"].abs().argmax()]
        dominant[c["id"]] = best["signal"]
    dom_vals = set(dominant.values())
    print(f"    * Dominant signal differs across crises: "
          f"{len(dom_vals)} distinct signals across "
          f"{len(dominant)} crises  -- "
          f"{', '.join(f'{k}:{v}' for k, v in dominant.items())}")
    print(f"    * This is the empirical closing argument for the "
          f"heterogeneity claim: no single signal spans all crises, ")
    print(f"      exactly as no single price threshold does.  The four-")
    print(f"      signal vector jointly captures what scalar thresholds miss.")

if __name__ == "__main__":
    main()
