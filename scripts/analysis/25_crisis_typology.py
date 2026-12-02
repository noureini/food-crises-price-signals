"""Crisis typology: Box 1, Table S35 and Figs. S9-S10.

The types are read from the distributions of Fig. 1
--------------------------------------------------
Fig. 1 compares the distribution of monthly real price changes in a crisis
window with their distribution in normal months.  Returns are Laplace
distributed (SI S5), so each distribution is described by two numbers:
the centre m (median) and the spread b (mean absolute deviation from m).
The paper's three crisis types share one premise -- prices are pushed above
their normal range -- and differ in what happens to the SHAPE of the return
distribution:

  shock          "the return distribution opens: upper tails thicken,
                 dispersion rises" -- prices above normal, spread wider
  level          "shift the distribution upward without altering its shape" --
                 prices above normal, spread unchanged
  consolidation  "the initial price increase becomes the new normal ... the
                 density narrows around the elevated mean" -- prices above
                 normal, spread narrower
(quotes: the paper's definitions, Introduction).

Box 1 defines crisis types only: when real prices are not above normal, the
window has no crisis type.

Decision tree (no threshold: every question is answered by which of two
Laplace descriptions fits the same data better, by BIC; all closed form)
--------------------------------------------------------------------
  log-likelihood  LL = -n ln(2b) - sum |r - m| / b,  BIC = -2 LL + k ln(n)

  Q1  Are real prices above normal?  For y = log(real price / the market's
      mean in the 12 months before the crisis window): a Laplace centred at
      median(y) (2 parameters) fits better than one centred at 0 (1
      parameter), and median(y) > 0.
        no   -> no crisis type
        yes  -> Q2
  Q2  How does the shape of the return distribution change?
      normal Laplace:  m0 = median, b0 = mean |r - m0|      (normal months)
      four descriptions of the crisis returns:
        A  same as normal      m = m0, b = b0                  0 parameters
        B  centre moves        m = median(crisis), b = b0      1
        C  spread changes      m = m0, b = mean |r - m0|       1
        D  both change         m = median, b = mean |r - m|    2
      the spread changes if min(BIC C, BIC D) < min(BIC A, BIC B); the fitted
      spread is b_D if BIC D < BIC C, else b_C.
        opens (wider)    -> SHOCK
        same shape       -> LEVEL
        closes (narrower)-> CONSOLIDATION
  (A distribution that opens while its centre falls, at high prices, would
  count as a shock; no crisis window shows this.)

Definition samples: the Fig. 1 crisis core windows and baseline (returns
trimmed to [-30 %, +50 %]); pooled over the primary countries exactly as
Fig. 1, and country by country (baseline: the country's months outside every
crisis window, since the crises are regional).  Check: the same with a
SEASONAL baseline (normal months of the same calendar months only).
Real price level reported: exp(median y) - 1, in percent (same y as Q1).

Phases (long crises only): crises lasting at least a year are cut into
half-year phases and each phase is read with the same tree against the
seasonal baseline, to show whether a crisis changes type within a country.

No MDN output is used: the MDN's forecast signatures (Fig. 3) can be
compared with these types as a test.

Outputs:
  outputs/intermediate/typology_crisis_types.csv     crisis x unit: parameters, BICs, answers, type
  outputs/intermediate/typology_crisis_types.tex     SI table
  outputs/intermediate/typology_phases.csv           long crises: phase x country
  outputs/figures/FigS9_crisis_type_definitions.{pdf,png}
  outputs/figures/FigS10_crisis_types_by_country.{pdf,png}
Run: uv run python scripts/analysis/25_crisis_typology.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/intermediate"
FIG = ROOT / "outputs/figures"
spec = importlib.util.spec_from_file_location("f1", ROOT / "scripts/analysis/09_fig1_threshold_misses.py")
f1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f1)
CRISES = f1.CRISES

TRIM = (-0.30, 0.50)                      # as Fig. 1
COUNTRIES = ["Burkina", "Mali", "Niger"]
COUNTRY_LABEL = {"Burkina": "Burkina Faso", "Mali": "Mali", "Niger": "Niger"}
PHASE, MIN_PHASE, MIN_N = 6, 4, 20
# reference categorical slots in fixed order; grey = no crisis type
NONE = "no crisis type"
COLOR = {"level": "#2a78d6", "shock": "#eb6834", "consolidation": "#1baf7a", NONE: "#d6d5cf"}


# ----------------------------------------------------------------------
# The decision tree
# ----------------------------------------------------------------------
def _ll(x, m, b):
    return -len(x) * np.log(2 * b) - np.abs(x - m).sum() / b


def laplace(x):
    x = np.asarray(x, float); m = float(np.median(x))
    return m, float(np.mean(np.abs(x - m)))


def decide(x, m0, b0, level):
    """Apply the decision tree to crisis returns x against normal Laplace(m0, b0)."""
    x = np.asarray(x, float); n = len(x)
    m1 = float(np.median(x))
    bC = float(np.mean(np.abs(x - m0)))
    bD = float(np.mean(np.abs(x - m1)))
    bic = {"A": -2 * _ll(x, m0, b0), "B": -2 * _ll(x, m1, b0) + np.log(n),
           "C": -2 * _ll(x, m0, bC) + np.log(n), "D": -2 * _ll(x, m1, bD) + 2 * np.log(n)}
    changes = min(bic["C"], bic["D"]) < min(bic["A"], bic["B"])
    b_fit = bD if bic["D"] < bic["C"] else bC
    shape = ("opens" if b_fit > b0 else "closes") if changes else "same"
    q1a = "yes" if level[1] else "no"
    if not level[1]:
        t = NONE
    else:
        t = {"opens": "shock", "same": "level", "closes": "consolidation"}[shape]
    return dict(n=n, m0=m0, b0=b0, m=m1, b=b_fit if changes else b0, shift_pp=100 * (m1 - m0),
                spread_ratio=(b_fit / b0) if changes else 1.0, price_level_pct=level[0], prices_high=level[1],
                **{f"BIC_{k}": v for k, v in bic.items()},
                Q1_prices_above_normal=q1a, Q2_shape=shape, type=t)


# ----------------------------------------------------------------------
def load(cfg):
    p = f1.tag_crisis(f1.load_full_panel(cfg)).dropna(subset=["return_price"])
    parts = [pd.read_parquet(ROOT / f"data/processed/{s}.parquet")
             for s in ("train", "validation", "test", "test_extended")]
    rp = (pd.concat(parts, ignore_index=True)
            .drop_duplicates(["Country", "market", "Date"])[["Country", "market", "Date", "real_price"]])
    rp["Date"] = pd.to_datetime(rp["Date"])
    p = p.merge(rp, on=["Country", "market", "Date"], how="left")
    p["ym"] = p["Date"].dt.to_period("M")
    p["trim"] = (p.return_price >= TRIM[0]) & (p.return_price <= TRIM[1])
    return p


def crisis_months():
    m = set()
    for c in CRISES:
        m |= set(pd.period_range(c["broad_start"], c["broad_end"], freq="M"))
    return m


def price_level(sub, a, b, pre_start):
    """(level %, prices_high).  y = log(real price in a window month / the
    market's mean real price in the 12 months before the crisis window).
    Q1 of the tree: does a Laplace with its centre at the median
    of y fit better (BIC) than a Laplace centred at 0 (prices as before)?"""
    pre = sub[(sub.ym >= pre_start - 12) & (sub.ym < pre_start)].groupby("market").real_price.mean()
    w = sub[(sub.ym >= a) & (sub.ym <= b)][["market", "real_price"]].dropna()
    w = w[w.market.isin(pre.index) & (w.real_price > 0)]
    y = np.log(w.real_price.to_numpy() / pre.loc[w.market].to_numpy())
    y = y[np.isfinite(y)]
    if len(y) < 5:
        return np.nan, False
    m = float(np.median(y)); n = len(y)
    b0 = float(np.mean(np.abs(y))); b1 = float(np.mean(np.abs(y - m)))
    bic0 = -2 * _ll(y, 0.0, b0) + np.log(n)              # centre 0, spread fitted
    bic1 = -2 * _ll(y, m, b1) + 2 * np.log(n)            # centre and spread fitted
    return 100 * (np.exp(m) - 1), bool(bic1 < bic0 and m > 0)


def crisis_types(P):
    cm = crisis_months(); rows = []
    for c in CRISES:
        cs, ce, bs = pd.Period(c["core_start"], "M"), pd.Period(c["core_end"], "M"), pd.Period(c["broad_start"], "M")
        months = set(pd.period_range(cs, ce, freq="M")); cal = {m.month for m in months}
        units = [("Primary countries (Fig. 1)", c["primary"], True)] + \
                [(COUNTRY_LABEL[k], [k], False) for k in COUNTRIES]
        for name, cc, pooled in units:
            sub = P[P.Country.isin(cc)]
            if pooled:   # exactly the Fig. 1 samples
                x = sub[sub.trim & sub[f"{c['id']}_core"]].return_price
                normal = sub[sub.trim & ~sub.in_any_crisis_broad]
            else:
                x = sub[sub.trim & sub.ym.isin(months)].return_price
                normal = sub[sub.trim & ~sub.ym.isin(cm)]
            if len(x) < MIN_N:
                continue
            lvl = price_level(sub, cs, ce, bs)
            d = decide(x, *laplace(normal.return_price), lvl)
            s = decide(x, *laplace(normal[normal.ym.dt.month.isin(cal)].return_price), lvl)
            rows.append(dict(crisis=c["label"], unit=name, primary=pooled or cc[0] in c["primary"],
                             window=f"{cs}..{ce}", **d, type_seasonal_check=s["type"]))
    return pd.DataFrame(rows)


def phases(P):
    cm = crisis_months(); rows = []
    for c in CRISES:
        bs, be = pd.Period(c["broad_start"], "M"), pd.Period(c["broad_end"], "M")
        L = (be - bs).n + 1
        if L < 2 * PHASE:
            continue
        blocks = [(bs + e, min(bs + e + PHASE - 1, be)) for e in range(0, L, PHASE)]
        if (blocks[-1][1] - blocks[-1][0]).n + 1 < MIN_PHASE:
            blocks[-2] = (blocks[-2][0], blocks[-1][1]); blocks = blocks[:-1]
        for k in COUNTRIES:
            sub = P[P.Country == k]; normal = sub[sub.trim & ~sub.ym.isin(cm)]
            for i, (a, b) in enumerate(blocks):
                months = set(pd.period_range(a, b, freq="M")); cal = {m.month for m in months}
                x = sub[sub.trim & sub.ym.isin(months)].return_price
                if len(x) < MIN_N:
                    continue
                d = decide(x, *laplace(normal[normal.ym.dt.month.isin(cal)].return_price),
                           price_level(sub, a, b, bs))
                rows.append(dict(crisis=c["label"], country=COUNTRY_LABEL[k], primary=k in c["primary"],
                                 phase=i + 1, start=str(a), end=str(b), **d))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def tree_figure(path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 6.4)); ax.set_xlim(0, 110); ax.set_ylim(0, 64); ax.axis("off")
    ink, sub = "#1f1f1e", "#5f5e58"

    def box(x, y, w, h, title, body="", fc="white", ec="#9a9890", tc=ink, bold=True):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.1))
        ax.text(x, y + (1.4 if body else 0), title, ha="center", va="center", fontsize=9.6,
                fontweight="bold" if bold else "normal", color=tc)
        if body:
            ax.text(x, y - 2.0, body, ha="center", va="center", fontsize=7.6, color=sub if tc == ink else tc)

    def arrow(x0, y0, x1, y1, label=""):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="#77756d", lw=1.1, shrinkA=0, shrinkB=0))
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, label, fontsize=8, color=sub, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"), zorder=5)

    ax.set_ylim(0, 76); fig.set_size_inches(11, 7.6)
    box(55, 70, 72, 7.5, "A crisis window, compared with normal months",
        "monthly real price changes are Laplace: centre m = median, spread b = mean |change - m|", ec="#77756d")
    box(55, 53, 58, 9, "Q1  Are real prices above normal?",
        "a Laplace of log real prices centred above the pre-crisis year\nfits the window better than one centred on it (BIC)")
    arrow(55, 66.2, 55, 58.0)
    box(11, 34, 16, 8, "no crisis type", fc=COLOR[NONE], ec=COLOR[NONE], bold=False)
    arrow(30, 48.5, 15, 38.5, "no")
    box(55, 32, 58, 9, "Q2  How does the shape of the return distribution change?",
        "a Laplace with its own spread fits the window better\nthan one with the normal spread (BIC): wider or narrower?")
    arrow(55, 48.5, 55, 37.0, "yes")
    arrow(36, 27.5, 22, 17.6, "opens (wider)")
    arrow(55, 27.5, 55, 17.6, "same shape")
    arrow(74, 27.5, 88, 17.6, "closes (narrower)")
    box(22, 13, 22, 9, "SHOCK", "the distribution opens:\nbigger moves, fatter upper tail", fc=COLOR["shock"],
        ec=COLOR["shock"], tc="white")
    box(55, 13, 22, 9, "LEVEL", "the distribution shifts up,\nsame shape", fc=COLOR["level"], ec=COLOR["level"],
        tc="white")
    box(88, 13, 22, 9, "CONSOLIDATION", "the distribution narrows\naround the elevated price",
        fc=COLOR["consolidation"], ec=COLOR["consolidation"], tc="white")
    ax.text(0.5, 3.6, "Q1 is the premise shared by the three crisis types (prices pushed above their normal range); "
            "Q2 tells them apart.\nEach question compares two Laplace descriptions of the same data and keeps the one "
            "that fits better (log-likelihood penalised by BIC): no threshold is chosen.",
            fontsize=7.6, color=sub, va="center")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight"); fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def phase_figure(P, ph, types, path):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    crises = [c for c in CRISES]
    units = ["Burkina Faso", "Mali", "Niger"]; inv = {v: k for k, v in COUNTRY_LABEL.items()}
    fig, axes = plt.subplots(3, len(crises), figsize=(12.5, 6.3), sharey=True,
                             gridspec_kw=dict(hspace=0.8, wspace=0.12, left=0.075, right=0.995, top=0.83, bottom=0.13))
    for j, c in enumerate(crises):
        bs, be = pd.Period(c["broad_start"], "M"), pd.Period(c["broad_end"], "M")
        cs, ce = pd.Period(c["core_start"], "M"), pd.Period(c["core_end"], "M")
        for i, u in enumerate(units):
            ax = axes[i, j]; sub = P[P.Country == inv[u]]
            ax.axvspan(cs.to_timestamp(), (ce + 1).to_timestamp(), color="0.93", lw=0)
            g = ph[(ph.crisis == c["label"]) & (ph.country == u)]
            for _, r in g.iterrows():
                a = pd.Period(r.start, "M").to_timestamp(); b = (pd.Period(r.end, "M") + 1).to_timestamp()
                ax.axvspan(a, b, ymin=0, ymax=0.09, color=COLOR[r.type], lw=0); ax.axvline(a, ymin=0, ymax=0.09, color="white", lw=2)
            pre = sub[(sub.ym >= bs - 12) & (sub.ym < bs)].groupby("market").real_price.mean()
            win = sub[(sub.ym >= bs - 12) & (sub.ym <= be)].set_index("market")
            idx = (win.real_price / pre).groupby(win.ym).mean() * 100
            ax.plot(idx.index.to_timestamp(), idx.values, color="0.15", lw=1.6)
            ax.axhline(100, color="0.6", lw=0.8, ls=":")
            t = types[(types.crisis == c["label"]) & (types.unit == u)]
            prim = inv[u] in c["primary"]
            ax.set_title(f"{u}: {t.iloc[0].type if len(t) else 'n/a'}", fontsize=8.2, loc="left", pad=3,
                         color="0.1" if prim else "0.5")
            ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color("0.6")
            ax.xaxis.set_major_locator(mpl.dates.YearLocator()); ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel("real price\n(pre-crisis = 100)", fontsize=7.5)
        axes[0, j].annotate(c["label"], xy=(0.5, 1.36), xycoords="axes fraction", ha="center", fontsize=9.5,
                            fontweight="bold")
    fig.text(0.075, 0.975, "Crisis types by country, and how long crises evolve", fontsize=11, ha="left", va="top")
    fig.text(0.075, 0.94, "Titles: type of the crisis core window (shaded) from the decision tree; grey title = not a "
             "primary country.  Line: mean real price, pre-crisis year = 100.\nStrip (crises of a year or more): "
             "half-year phases read with the same tree against the same months of normal years.",
             fontsize=7.6, ha="left", va="top", color="0.35")
    keys = ["shock", "level", "consolidation", NONE]
    fig.legend(handles=[Patch(color=COLOR[k], label=k) for k in keys], loc="lower center", ncol=4, frameon=False,
               fontsize=8, bbox_to_anchor=(0.53, 0.0))
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight"); fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_tex(t, path):
    L = [r"\begin{tabular}{@{}llrrrlll@{}}", r"\toprule",
         r"Crisis & Unit & Centre shift (pp) & Spread ratio & Real price (\%) & Q1 prices above normal & Q2 shape & Type \\",
         r"\midrule"]
    for _, x in t.iterrows():
        L.append(rf"{x.crisis} & {x.unit} & {x.shift_pp:+.2f} & {x.spread_ratio:.2f} & {x.price_level_pct:+.1f} & "
                 rf"{x.Q1_prices_above_normal} & {x.Q2_shape} & {x.type} \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    from sahel_signals.config import load_config
    P = load(load_config())
    OUT.mkdir(parents=True, exist_ok=True)
    types = crisis_types(P); types.to_csv(OUT / "typology_crisis_types.csv", index=False)
    (ROOT / "outputs/tables").mkdir(parents=True, exist_ok=True)
    write_tex(types, ROOT / "outputs/tables/TableS35_crisis_types.tex")
    ph = phases(P); ph.to_csv(OUT / "typology_phases.csv", index=False)
    tree_figure(FIG / "FigS9_crisis_type_definitions")
    phase_figure(P, ph, types, FIG / "FigS10_crisis_types_by_country")
    with pd.option_context("display.width", 230, "display.max_columns", 20):
        print(types[["crisis", "unit", "shift_pp", "spread_ratio", "price_level_pct", "Q1_prices_above_normal",
                     "Q2_shape", "type", "type_seasonal_check"]].round(2).to_string(index=False))
        print(ph[["crisis", "country", "phase", "start", "end", "type", "shift_pp", "spread_ratio", "price_level_pct"]]
              .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
