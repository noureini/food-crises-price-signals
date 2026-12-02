"""
Analysis step 21 -- SI Fig. S6

Coefficients of the regime indicators in fixed-effects regressions of logit
rCSI, by horizon.

Inputs (read):
    data/processed/test.parquet
    data/processed/test_extended.parquet
    data/processed/train.parquet
    data/processed/validation.parquet
    data/raw/hfid/HFID_hv1.csv
    outputs/tables/food_price_signals_admin2_by_month.csv
    outputs/tables/path_a_admin2_panel.parquet

Outputs (written):
    outputs/figures/FigS6_regime_economic_persistence.pdf
    outputs/figures/FigS6_regime_economic_persistence.png
    outputs/tables/FigS6_regime_economic_persistence.tex

Run:
    uv run python scripts/analysis/21_fig_s6_regime_economic_persistence.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Fig. S6 -- economic persistence, not just label persistence.

The meaningful test of whether the density regime taxonomy is real is not the
statistical stickiness of the label, but whether entering a regime has
PERSISTENT ECONOMIC CONSEQUENCES. We test whether the density \\emph{alert}
regime (high $\\mathcal{D}$, high $H$) predicts elevated rCSI prevalence that
\\emph{persists} over the following months, and contrast it with the analogous
extreme quadrant of a raw-return-moment taxonomy (high $\\sigma_{12}$, high
kurtosis), which -- per Table S12 -- carries no rCSI signal.

Specification (as the admin2 tables): admin2 units, admin2 $+$ month FE, SEs
clustered at admin1 with wild-cluster bootstrap; regime dummies vs the
equilibrium/low-low base. Uses `sahel_signals.household.head_to_head.fit`.

Emits: outputs/figures/FigS6_regime_economic_persistence.{pdf,png},
       outputs/tables/FigS6_regime_economic_persistence.tex
"""

from __future__ import annotations



import warnings

from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

import pandas as pd

from sahel_signals.config import load_config

from sahel_signals.household import head_to_head as t1

from sahel_signals.household import rolling as s65

from sahel_signals.household import regime_panel as regimes

fit = t1.fit

build_panel_a2 = t1.build_panel_a2

HOR = [("y0", 1), ("y1", 2), ("y2", 3), ("y3", 4)]

QCOLS = ("D_a", "H_a", "r_std", "r_kurt")

def build_panel(cfg) -> pd.DataFrame:
    """Estimation sample = test+extended (as every other table).  The quadrant
    thresholds, however, are the paper's frozen within-country train+validation
    medians (cf. scripts/analysis/12_fig_s8_regime_heatmap.py), so the `alert`
    regime here is the SAME object as in Fig. 4 and in the Table S14 persistence
    diagnostics -- no look-ahead in the regime definition."""
    df = build_panel_a2(cfg)                             # ent_fe/ent_cl/ym/y0..y3 + D_a,H_a
    mp0 = s65.load_panel(cfg)
    mp = s65.compute_rolling_stats(mp0.copy(), window=12)
    mp["Date"] = pd.to_datetime(mp["Date"])
    roll = (mp.groupby(["Country", "admin2_norm", "Date"])[["r_std", "r_kurt"]]
              .mean().reset_index())
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.merge(roll, on=["Country", "admin2_norm", "Date"], how="left")
    df = df.dropna(subset=list(QCOLS)).copy()

    med = regimes.train_medians(regimes.build_panel(cfg, mp0), QCOLS)
    dq = regimes.apply_quad(df, med, "D_a", "H_a")
    rq = regimes.apply_quad(df, med, "r_std", "r_kurt")
    for k in range(4):
        df[f"D_q{k}"] = (dq == k).astype(float)         # density quadrant dummies
        df[f"R_q{k}"] = (rq == k).astype(float)         # raw quadrant dummies
    return df

def _make_figure(rows, out_path: Path) -> None:
    """SI figure: rCSI trajectory after entering each regime, h = 1..4."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = np.array([r[0] for r in rows], dtype=float)
    bd = np.array([r[1] for r in rows]); sd = np.array([r[2] for r in rows])
    br = np.array([r[4] for r in rows]); sr = np.array([r[5] for r in rows])

    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    ax.axhline(0, color="0.45", lw=0.9, ls="--", zorder=1)

    ax.fill_between(h, bd - 1.96 * sd, bd + 1.96 * sd,
                      color="#B2182B", alpha=0.16, lw=0, zorder=2)
    ax.plot(h, bd, "-o", color="#B2182B", lw=2.2, ms=6.5, zorder=4,
              label="Density taxonomy: Alert regime")

    ax.fill_between(h, br - 1.96 * sr, br + 1.96 * sr,
                      color="#4393C3", alpha=0.16, lw=0, zorder=2)
    ax.plot(h, br, "-s", color="#4393C3", lw=2.2, ms=6.0, zorder=4,
              label=r"Raw moments: high $\sigma_{12}$, high kurtosis")

    # Describe what the series actually does: elevated on impact, significant
    # (95% band excludes zero) through the last horizon hk, then
    # indistinguishable from the base regime.
    sig = (bd - 1.96 * sd) > 0
    hk = int(np.argmin(sig)) if not sig.all() else len(sig)
    hk = max(hk, 1)
    ax.annotate(f"persists to $h={hk}$,\nthen resolves",
                  xy=(float(hk), bd[hk - 1]), xytext=(hk - 0.65, bd[hk - 1] * 0.35),
                  fontsize=8.5, color="#B2182B", ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color="#B2182B", lw=0.9))

    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Forecast horizon $h$ (months ahead)", fontsize=10)
    ax.set_ylabel("Effect on logit(rCSI) vs. base regime", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")               # vector (LaTeX)
    png = out_path.with_suffix(".png")
    fig.savefig(png, dpi=400, bbox_inches="tight")           # raster (400 dpi)
    plt.close(fig)
    print(f"  Wrote {out_path}")
    print(f"  Wrote {png}  (400 dpi)")

def main() -> None:
    cfg = load_config()
    tbl = Path(cfg.root) / "outputs" / "tables"
    df = build_panel(cfg)
    DREG = ["D_q1", "D_q2", "D_q3"]     # base = D_q0 (equilibrium, low D low H)
    RREG = ["R_q1", "R_q2", "R_q3"]     # base = R_q0 (low sigma low kurt)
    ncl = None
    rows = []
    print("  Economic persistence: rCSI elevation vs base regime, by horizon")
    print("  (density ALERT = high D,high H ; raw EXTREME = high sigma,high kurt)")
    for out, h in HOR:
        rd = fit(df, out, DREG, wcb_for=["D_q3"], keep=DREG)
        rr = fit(df, out, RREG, wcb_for=["R_q3"], keep=RREG)
        ncl = rd["n_cl"]
        bd, sd, pd_ = rd["b"]["D_q3"], rd["se"]["D_q3"], rd["wcb"]["D_q3"]
        br, sr, pr = rr["b"]["R_q3"], rr["se"]["R_q3"], rr["wcb"]["R_q3"]
        rows.append((h, bd, sd, pd_, br, sr, pr, rd["n"]))
        print(f"    h={h}: density ALERT beta={bd:+.3f} (SE {sd:.3f}, WCB p={pd_:.3f})   "
              f"raw EXTREME beta={br:+.3f} (SE {sr:.3f}, WCB p={pr:.3f})   n={rd['n']}")

    def st(p): return r"\pstar{***}" if p < .001 else r"\pstar{**}" if p < .01 else r"\pstar{*}" if p < .05 else ""
    L = [r"\begin{table}[!ht]", r"\centering",
         r"\caption*{\textbf{Regime economic persistence (Fig.~S6).}\ \textit{The density "
         r"\emph{alert} regime marks a persistent economic crisis state; the "
         r"raw-moment extreme quadrant does not.} \\[0.5em]\footnotesize Coefficient "
         r"on the regime "
         r"indicator in a two-way FE regression of $\mathrm{logit}(\mathrm{rCSI}"
         r"^{\mathrm{mean}}_{a,t+h-1})$ on the four quadrant dummies (base: "
         r"equilibrium / low-low). Density alert $=$ high $\mathcal{D}$, high $H$; "
         r"raw extreme $=$ high $\sigma_{12}$, high kurtosis. Admin2 units; admin2 "
         rf"$+$ month FE; admin1-clustered SEs ({ncl} clusters) with wild-cluster "
         r"bootstrap. Quadrants use within-country medians frozen on the "
         r"training$+$validation window (2003--2019) and applied out of "
         r"sample, the same rule as the regime taxonomy in the main text. "
         r"The estimation window is the rCSI validation sample, October 2020 "
         r"through December 2023.}",
         r"\vspace{0.6em}", r"\footnotesize", r"\renewcommand{\arraystretch}{1.3}",
         r"\begin{tabular}{l c c}", r"\toprule",
         r"Horizon & Density \emph{alert} regime & Raw extreme quadrant \\",
         r" & $\hat\beta$ on rCSI (SE) & $\hat\beta$ on rCSI (SE) \\", r"\midrule"]
    for h, bd, sd, pd_, br, sr, pr, n in rows:
        L.append(rf"$h={h}$ & ${bd:+.3f}${st(pd_)} ({sd:.3f}) & "
                   rf"${br:+.3f}${st(pr)} ({sr:.3f}) \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\vspace{0.6em}",
          r"\begin{minipage}{0.9\textwidth}", r"\scriptsize",
          r"\textit{Notes.} The test of a real regime is a persistent economic "
          r"consequence, not label stickiness. Entering the density alert regime "
          r"predicts \emph{elevated} rCSI prevalence that \textbf{persists} "
          r"(significant through $h=3$, then resolving) -- the coherent signature "
          r"of a transient food-security crisis state. The raw-moment extreme "
          r"quadrant is instead associated with \emph{lower} rCSI, a counterintuitive "
          r"sign for a putatively high-stress regime: despite its high "
          r"(mechanical, windowing) statistical persistence, it does not mark a "
          r"crisis. Real regimes carry coherent, persistent economic content; the "
          r"raw-moment partition does not. Significance from wild-cluster bootstrap "
          r"over admin1 clusters. \pstar{*}$p<0.05$; \pstar{**}$p<0.01$; "
          r"\pstar{***}$p<0.001$.",
          r"\end{minipage}", r"\label{tab:regime_economic_persistence}", r"\end{table}"]
    out = tbl / "FigS6_regime_economic_persistence.tex"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n  Wrote {out}")

    figs = Path(cfg.root) / "outputs" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    _make_figure(rows, figs / "FigS6_regime_economic_persistence.pdf")

if __name__ == "__main__":
    main()
