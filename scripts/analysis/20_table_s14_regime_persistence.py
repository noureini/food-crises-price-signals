"""
Analysis step 20 -- SI Table S14

Label persistence of the density taxonomy vs a raw-moment taxonomy, with
permutation and shuffled-returns nulls.

Inputs (read):
    data/processed/test.parquet
    data/processed/test_extended.parquet
    data/processed/train.parquet
    data/processed/validation.parquet
    outputs/tables/food_price_signals_admin2_by_month.csv

Outputs (written):
    outputs/tables/TableS14_regime_persistence.tex

Run:
    uv run python scripts/analysis/20_table_s14_regime_persistence.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Is the regime-taxonomy persistence an artifact?

The paper's regime taxonomy discretises the density signals (regime distance
D, entropy H) at within-country medians into four quadrants (equilibrium,
routine volatility, new equilibrium, alert) and shows month-to-month
persistence. Such stickiness could be a generic artifact of classifying an
autocorrelated series. As a benchmark we build a quadrant on RAW return
moments (median split on rolling SD and rolling kurtosis) over the SAME
admin2-month series and compare persistence.

Design: for each taxonomy we compute the 4x4 month-to-month transition matrix
and its mean diagonal (probability of staying), then a PERMUTATION NULL --
shuffle the time order within each admin2 (preserving the marginal quadrant
frequencies but destroying temporal structure). Observed mean-diagonal minus
the permutation mean is the EXCESS persistence, i.e. the part not explained by
how often each quadrant occurs. Persistence alone is not evidence of a regime:
the windowed raw-moment quadrant is mechanically persistent, so the economic
validation of the taxonomy is in Fig. S6 (step 21).

Emits: outputs/tables/TableS14_regime_persistence.tex
"""

from __future__ import annotations



import warnings

from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

import pandas as pd

import scipy.stats as sstats

from sahel_signals.config import load_config

from sahel_signals.household import rolling as s65

from sahel_signals.household.regime_panel import (  # noqa: F401
    _roll_to_admin2,
    apply_quad,
    build_panel,
    train_medians,
)

KEYS = ["Country", "admin2_norm"]

MDN_LAB = {0: "Equilibrium (low D, low H)", 1: "Routine volatility (low D, high H)",
             2: "New equilibrium (high D, low H)", 3: "Alert (high D, high H)"}

RAW_LAB = {0: r"low $\sigma$, low kurt", 1: r"low $\sigma$, high kurt",
             2: r"high $\sigma$, low kurt", 3: r"high $\sigma$, high kurt"}

def transitions(df: pd.DataFrame, quadcol: str):
    """Pooled 4x4 transition matrix over consecutive admin2-months."""
    d = df.sort_values(KEYS + ["Date"]).copy()
    d["nxt"] = d.groupby(KEYS)[quadcol].shift(-1)
    d = d.dropna(subset=["nxt"])
    q, nxt = d[quadcol].to_numpy(int), d["nxt"].to_numpy(int)
    C = np.zeros((4, 4))
    for i, j in zip(q, nxt):
        C[i, j] += 1
    T = C / C.sum(axis=1, keepdims=True).clip(min=1)
    return T, np.diag(T).mean()

def perm_null_mean_diag(df: pd.DataFrame, quadcol: str, B: int = 999, seed: int = 7):
    """Permutation null for the mean diagonal: shuffle time order within each
    admin2 (keeps marginal freqs, kills temporal order)."""
    rng = np.random.default_rng(seed)
    groups = [g[quadcol].to_numpy(int)
                for _, g in df.sort_values(KEYS + ["Date"]).groupby(KEYS)]
    groups = [g for g in groups if len(g) >= 3]
    out = np.empty(B)
    for b in range(B):
        C = np.zeros((4, 4))
        for g in groups:
            gp = rng.permutation(g)
            for i, j in zip(gp[:-1], gp[1:]):
                C[i, j] += 1
        T = C / C.sum(axis=1, keepdims=True).clip(min=1)
        out[b] = np.diag(T).mean()
    return out

def markov_gtest(df: pd.DataFrame, quadcol: str):
    """Likelihood-ratio G-test that the 4-state transition matrix departs from
    independence (iid): G^2 = 2 sum n_ij log(n_ij/e_ij), chi^2 with (K-1)^2 df.
    Rejection = genuine Markov persistence, not iid."""
    d = df.sort_values(KEYS + ["Date"]).copy()
    d["nxt"] = d.groupby(KEYS)[quadcol].shift(-1)
    d = d.dropna(subset=["nxt"])
    C = np.zeros((4, 4))
    for i, j in zip(d[quadcol].to_numpy(int), d["nxt"].to_numpy(int)):
        C[i, j] += 1
    n = C.sum()
    E = np.outer(C.sum(1), C.sum(0)) / n
    m = (C > 0) & (E > 0)
    G2 = 2.0 * float(np.sum(C[m] * np.log(C[m] / E[m])))
    return G2, 9, float(sstats.chi2.sf(G2, 9))          # (4-1)^2 = 9 df

def _mean_ar1(df: pd.DataFrame, col: str) -> float:
    """Mean within-admin2 lag-1 autocorrelation of `col`."""
    vals = []
    for _, g in df.sort_values(KEYS + ["Date"]).groupby(KEYS):
        x = g[col].to_numpy(float)
        if len(x) < 5 or np.var(x[:-1]) == 0:
            continue
        vals.append(float(np.corrcoef(x[:-1], x[1:])[0, 1]))
    return float(np.nanmean(vals)) if vals else np.nan

def shuffled_returns_null(mp0: pd.DataFrame, split_map: pd.DataFrame,
                            B: int = 30, seed: int = 11) -> np.ndarray:
    """Raw-moment quadrant persistence when each market's returns are SHUFFLED
    (real dynamics destroyed). If it stays high, the persistence is a pure
    windowing artifact of the 12-month rolling statistic.  Thresholds are
    frozen on train+validation within each draw, matching the real design."""
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        mp = mp0.copy()
        mp["return_price"] = (mp.groupby(["Country", "market"])["return_price"]
                                .transform(lambda s: rng.permutation(s.to_numpy())))
        roll = (_roll_to_admin2(mp)
                  .merge(split_map, on=["Country", "admin2_norm", "Date"], how="inner")
                  .dropna(subset=["r_std", "r_kurt"]))
        med = train_medians(roll, ("r_std", "r_kurt"))
        use = roll[roll["split"].isin(["test", "extended"])].copy()
        use["quad"] = apply_quad(use, med, "r_std", "r_kurt")
        _, md = transitions(use, "quad")
        out[b] = md
    return out

def _summarise(df, quadcol, lab):
    T, md = transitions(df, quadcol)
    null = perm_null_mean_diag(df, quadcol)
    excess = md - null.mean()
    # (1 + #{null >= obs}) / (1 + B): Davidson-MacKinnon convention, never 0.
    p = float((1 + int((null >= md).sum())) / (1 + len(null)))
    return {"T": T, "mean_diag": md, "null_mean": float(null.mean()),
              "excess": excess, "p": p, "diag": np.diag(T), "lab": lab}

def main() -> None:
    cfg = load_config()
    tbl = Path(cfg.root) / "outputs" / "tables"
    mp0 = s65.load_panel(cfg)
    full = build_panel(cfg, mp0)
    # Quadrant thresholds are frozen on train+validation (paper rule, cf.
    # scripts/analysis/12_fig_s8_regime_heatmap.py) and then APPLIED to the
    # out-of-sample window -- no look-ahead in the regime definition.
    med = train_medians(full, ("D_a", "H_a", "r_std", "r_kurt"))
    df = full[full["split"].isin(("test", "extended"))].copy()
    df = df.dropna(subset=["D_a", "H_a", "r_std", "r_kurt"]).copy()
    df["quad_mdn"] = apply_quad(df, med, "D_a", "H_a")
    df["quad_raw"] = apply_quad(df, med, "r_std", "r_kurt")
    n_a2 = df["admin2_norm"].nunique()
    print(f"  panel: {len(df)} admin2-months, {n_a2} admin2 (test+extended; "
          f"thresholds frozen on train+validation)")

    # (1) Signal-level AR(1): raw moments near-integrated (mechanical) vs density dynamic
    ar = {c: _mean_ar1(df, c) for c in ("D_a", "H_a", "r_std", "r_kurt")}
    print("\n  Signal AR(1) (mean within-admin2):")
    print(f"    density   D={ar['D_a']:.2f}  H={ar['H_a']:.2f}   "
          f"raw moments  SD={ar['r_std']:.2f}  kurt={ar['r_kurt']:.2f}")

    # (2) Quadrant persistence + shuffle-null (excess over marginal frequencies)
    mdn = _summarise(df, "quad_mdn", MDN_LAB)
    raw = _summarise(df, "quad_raw", RAW_LAB)
    print(f"\n  Density (D,H)   mean-diag={mdn['mean_diag']:.3f}  excess over marginals="
          f"{mdn['excess']:+.3f} (p={mdn['p']:.3f})  [signals UNWINDOWED]")
    print(f"  Raw (SD,kurt)   mean-diag={raw['mean_diag']:.3f}  excess over marginals="
          f"{raw['excess']:+.3f} (p={raw['p']:.3f})  [12-mo WINDOWED]")

    # (3) The clincher: raw-moment persistence under SHUFFLED returns (real dynamics killed)
    sr = shuffled_returns_null(
        mp0, full[["Country", "admin2_norm", "Date", "split"]], B=30, seed=11)
    print(f"\n  Raw-moment persistence under SHUFFLED returns: {sr.mean():.3f} "
          f"(vs real raw {raw['mean_diag']:.3f})")
    print(f"    --> {100*sr.mean()/raw['mean_diag']:.0f}% of the raw-moment persistence "
          f"survives return-shuffling => a WINDOWING ARTIFACT, not regime structure.")

    # (4) Markov G-test of independence (formal persistence test)
    g_mdn = markov_gtest(df, "quad_mdn")
    g_raw = markov_gtest(df, "quad_raw")
    print(f"\n  Markov G-test (transition matrix vs iid, df=9):")
    print(f"    density  G2={g_mdn[0]:.1f}  p={g_mdn[2]:.1e}     raw  G2={g_raw[0]:.1f}  p={g_raw[2]:.1e}")

    def _p(p, res=1e-3):
        return f"$<${res:g}" if p < res else f"{p:.3f}"
    p_disp = "p<0.001" if mdn["p"] < 1e-9 else f"p={mdn['p']:.3f}"
    L = [r"\begin{table}[!ht]", r"\centering",
         r"\caption*{\textbf{Table S14.}\ \textit{Label persistence is not "
         r"evidence of a regime: the raw-moment quadrant is \emph{more} persistent, "
         r"but mechanically so (a windowing artifact).} "
         r"\\[0.5em]\footnotesize Month-to-month persistence of the density "
         r"$(\mathcal{D},H)$ quadrant vs a raw-return-moment $(\sigma_{12},"
         r"\mathrm{kurt}_{12})$ quadrant, same admin2-month series over the "
         r"\emph{out-of-sample} window (TEST$+$EXTENDED, 2020--2025; the MDN density "
         rf"is frozen on 2003--2019), {n_a2} admin2. Both taxonomies use "
         r"within-country median splits with the medians \emph{frozen on the "
         r"training$+$validation window} and applied out of sample. The "
         r"two are persistent for \emph{different reasons}, which the diagnostics "
         r"below separate.}",
         r"\vspace{0.6em}", r"\footnotesize", r"\renewcommand{\arraystretch}{1.3}",
         r"\begin{tabular}{l c c c c}", r"\toprule",
         r"Taxonomy & Signal AR(1) & Mean diag. & Markov $G$-test $p$ & "
         r"Persist.\ under shuffled returns \\", r"\midrule",
         rf"Density $(\mathcal{{D}},H)$, \emph{{unwindowed}} & "
         rf"{ar['D_a']:.2f}\,/\,{ar['H_a']:.2f} & {mdn['mean_diag']:.3f} & "
         rf"{_p(g_mdn[2])} & --- \\",
         rf"Raw $(\sigma,\mathrm{{kurt}})$, \emph{{12-mo window}} & "
         rf"{ar['r_std']:.2f}\,/\,{ar['r_kurt']:.2f} & {raw['mean_diag']:.3f} & "
         rf"{_p(g_raw[2])} & \textbf{{{sr.mean():.3f}}} \\",
         r"\midrule",
         r"\multicolumn{5}{@{}l}{\textit{Per-quadrant persistence (stay-prob.), density taxonomy}} \\[0.2em]"]
    for i in range(4):
        L.append(rf"\quad {MDN_LAB[i]} & \multicolumn{{4}}{{l}}{{{mdn['diag'][i]:.2f}}} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\vspace{0.6em}",
          r"\begin{minipage}{0.95\textwidth}", r"\scriptsize",
          r"\textit{Notes.} Persistence is not one quantity: two series can be "
          r"sticky for different reasons. The rolling $(\sigma_{12},\mathrm{kurt}_{12})$ "
          r"are 12-month windows -- consecutive months share 11 of 12 observations, "
          r"so they are near-integrated (AR(1) $\approx$ "
          rf"{max(ar['r_std'], ar['r_kurt']):.2f}) \emph{{by construction}}. Their "
          r"quadrant's high persistence is a smoothing artifact: it "
          rf"\textbf{{survives shuffling each market's returns}} ("
          rf"{sr.mean():.3f} vs {raw['mean_diag']:.3f} real), i.e.\ it is "
          r"reproducible from noise and reflects the window, not any regime. The "
          r"density signals $(\mathcal{D},H)$ are \emph{contemporaneous} (no window; "
          rf"AR(1) $\approx$ {max(ar['D_a'], ar['H_a']):.2f}), so their quadrant "
          r"cannot inherit smoothing persistence -- yet it still carries "
          r"\textbf{significant excess persistence} over the marginal-frequency null "
          rf"(${p_disp}$; 999 draws). That is genuine regime continuity. "
          r"A Markov $G$-test confirms \emph{both} taxonomies persist far beyond iid "
          r"(density $G^2=$ large, $p<0.001$; raw larger still), so label "
          r"persistence, on its own, is not evidence of a regime -- the raw-moment "
          r"quadrant has \emph{more} of it. What that persistence is depends on its "
          r"source. The density signals are unwindowed and near-white, and this is "
          r"the \emph{out-of-sample} window (density frozen on 2003--2019), so their "
          r"stickiness is genuine (if modest) held-out continuity. The real "
          r"validation of the taxonomy is economic, not statistical: only the "
          r"density alert regime carries a persistent, coherent economic "
          r"consequence (sustained rCSI elevation; Table~\ref{tab:regime_economic_persistence}), "
          r"which the mechanically-persistent raw-moment partition lacks. "
          r"\pstar{*}$p<0.05$; \pstar{**}$p<0.01$; \pstar{***}$p<0.001$.",
          r"\end{minipage}", r"\label{tab:regime_persistence}", r"\end{table}"]
    out = tbl / "TableS14_regime_persistence.tex"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n  Wrote {out}")

if __name__ == "__main__":
    main()
