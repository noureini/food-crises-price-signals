"""LaTeX tables for the SI from the outputs of scripts 24, 32 and 34.

  Table S15  administrative units: HFID universe and estimation sample
  Table S16  included versus excluded admin2 units (balance)
  Table S23  density scores of the main model, the simpler models and the
             market-connection variants, 2020-2025
  Table S27  agreement of regime classifications with the main model
  Table S28  rolling-origin density evaluation
             (+ intermediate/oos_crisis_signatures.csv: out-of-sample crisis
             signatures of the rolling-origin models, cited with Fig. 3)
  Table S29  spatial holdout: density scores on the held-out markets
  Table S30  spatial holdout by distance to the nearest training market

Reads outputs/intermediate/*.csv and writes outputs/tables/TableS*.tex.
Table S35 (crisis types) is written by script 25.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/intermediate"
TAB = ROOT / "outputs/tables"
TAB.mkdir(parents=True, exist_ok=True)


def stars(p):
    return "" if not np.isfinite(p) else "^{***}" if p < .001 else "^{**}" if p < .01 else "^{*}" if p < .05 else ""


def table_balance(fname):
    b = pd.read_csv(OUT / "coverage_excluded_balance.csv")
    lab = {"rcsi_mean": "Crisis-coping prevalence (rCSI $\\ge$ 19)", "rcsi_sd": "\\quad SD over time",
           "fcs_poor": "Poor/borderline FCS share", "ipc_fews": "FEWS NET IPC phase (mean)",
           "ipc3_share": "Share of months IPC $\\ge 3$", "ipc_ch": "Cadre Harmonis\\'e phase (mean)",
           "share35": "Share of months prevalence $\\ge$ 35\\%", "acled_events_pm": "ACLED events per month",
           "acled_fatalities_pm": "ACLED fatalities per month",
           "log_pop": "Population, 2020 (log)", "access_min_popw": "Travel time to nearest city (min)",
           "cropland_share": "Cropland share of area", "dist_capital_km": "Distance to capital (km)"}
    fmt = {"access_min_popw": "{:.0f}", "dist_capital_km": "{:.0f}", "log_pop": "{:.2f}"}
    district = ["log_pop", "access_min_popw", "cropland_share", "dist_capital_km"]
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"Variable & Included & Excluded & $n$ inc./exc. & Std.\ diff. & MW $p$ \\", r"\midrule"]
    if b.variable.isin(district).any():
        L.append(r"\multicolumn{6}{@{}l}{\textit{Outcomes, food security and conflict, 2020--2023}} \\")
    for _, r in b.iterrows():
        if r.variable == district[0]:
            L.append(r"\multicolumn{6}{@{}l}{\textit{District characteristics}} \\")
        f = fmt.get(r.variable, "{:.3f}")
        ps = "$<0.001$" if r.mw_p < 0.001 else f"{r.mw_p:.3f}"
        L.append(rf"{lab[r.variable]} & {f.format(r.included_mean)} & {f.format(r.excluded_mean)} & "
                 rf"{int(r.n_inc)}/{int(r.n_exc)} & ${r.std_diff:+.2f}$ & {ps} \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / fname).write_text("\n".join(L) + "\n")


def table_geo(fname):
    c = pd.read_csv(OUT / "coverage_crosswalk_counts.csv").set_index("Country")
    names = {"Burkina": ("R\\'egion", "Province"), "Mali": ("R\\'egion / Bamako district", "Cercle"),
             "Niger": ("R\\'egion (incl.\\ Niamey)", "D\\'epartement")}
    L = [r"\begin{tabular}{@{}lllccccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Name of unit} & \multicolumn{2}{c}{Admin1 with rCSI} & "
         r"\multicolumn{2}{c}{Admin2 with rCSI} & Markets \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Country & Admin1 & Admin2 & All & Sample & All & Sample & \\", r"\midrule"]
    lab = {"Burkina": "Burkina Faso", "Mali": "Mali", "Niger": "Niger"}
    for k in ["Burkina", "Mali", "Niger", "Total"]:
        r = c.loc[k]
        n1, n2 = names.get(k, ("", ""))
        L.append(rf"{lab.get(k, 'Total')} & {n1} & {n2} & {r.admin1_with_rcsi} & {r.admin1_in_sample} & "
                 rf"{r.admin2_with_rcsi} & {r.admin2_in_sample} & {r.markets} \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / fname).write_text("\n".join(L) + "\n")


def _main_k():
    """Number of mixture components of the main model."""
    return json.loads((ROOT / "models/mdn_h1/best_hparams.json").read_text())["n_components"]


VLAB = {"paper": f"Main model ($K={_main_k()}$)",
        "K1": "Single-component Laplace network ($K=1$, own search)",
        "arimax_het": "Heteroskedastic ARIMAX (Gaussian)"}
NLAB = {"hav3": "3 nearest by distance",
        "cty3": "3 nearest by distance, within country",
        "tt3": "3 quickest by travel time",
        "ttc3": "3 quickest by travel time, within country",
        "nn1": "Nearest market only",
        "nn0": "No neighbour inputs"}
ALL = {**VLAB, **NLAB}


def _cat(stem):
    fs = [f for f in sorted(OUT.glob(f"{stem}*.csv")) if f.stat().st_size > 5]
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if "variant" in d.columns:   # "models/comparison/K1" -> "K1"
        d["variant"] = d["variant"].astype(str).str.replace(r"^models/comparison/", "", regex=True)
    return d


def _panel(L, title, labs, fn, ncol):
    L.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
    for v, lab in labs.items():
        r = fn(v)
        if r is not None:
            L.append(lab + " & " + r + r" \\")


def table_models():
    sc = _cat("comparison_density_scores")
    if sc is not None:
        x = sc[sc.window.str.startswith("2020-01..2025-06") & sc.variant.isin(ALL)].drop_duplicates("variant", keep="last")

        def f(v):
            r = x[x.variant == v]
            if not len(r):
                return None
            r = r.iloc[0]
            return rf"${r.NLL:.3f}$ & {r.CRPS:.4f} & {r.MCB_panel:.4f} & {r.p_boot:.3f}"
        L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"Model & NLL & CRPS & MCB & PIT $p$ \\", r"\midrule"]
        _panel(L, "A. Main model and simpler models", VLAB, f, 5)
        L.append(r"\midrule")
        _panel(L, "B. Market-connection inputs (own 100-trial search for each)", NLAB, f, 5)
        L += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "TableS23_density_scores_models.tex").write_text("\n".join(L) + "\n")
        # rolling origins
        ro = sc[sc.variant.str.match(r"^o20\d\d")].drop_duplicates(["variant", "window"], keep="last")
        lab = lambda v: "ARIMAX-het" if v.endswith("arimax_het") else "MDN"
        L = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r"Test window & Model & NLL & CRPS & MCB & PIT $p$ \\", r"\midrule"]
        prev = None
        for _, r in ro.sort_values("window").iterrows():
            w = r.window.replace("..", "--")
            L.append(rf"{w if w != prev else ''} & {lab(r.variant)} & ${r.NLL:.3f}$ & {r.CRPS:.4f} & "
                     rf"{r.MCB_panel:.4f} & {r.p_boot:.3f} \\")
            prev = w
        L += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "TableS28_rolling_origins.tex").write_text("\n".join(L) + "\n")
    # out-of-sample crisis signatures of the rolling-origin models (Fig. 3
    # text): z-lift of each signal in a documented crisis that falls inside
    # the origin's three-year test window, against that model's non-crisis months
    oos = _cat("comparison_oos_crisis_signatures")
    if oos is not None and "origin" in oos.columns:
        oos = oos.dropna(subset=["origin"]).astype({"origin": int})
        oos.insert(1, "test_window", oos.origin.map(lambda o: f"{o}-01..{o + 2}-12"))
        oos = oos.sort_values(["origin", "crisis", "signal"]).reset_index(drop=True)
        oos.to_csv(OUT / "oos_crisis_signatures.csv", index=False)
    # spatial holdout: scores on the held-out markets, then by distance from
    # each held-out market to the nearest training or validation market
    spf = OUT / "spatial_holdout_scores.csv"
    if spf.exists():
        s = pd.read_csv(spf)
        L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Model & NLL & CRPS & MCB & PIT $p$ & DM vs.\ MDN ($p$) \\", r"\midrule"]
        mdn = s[s.model == "MDN"].iloc[0]
        for _, r in s.iterrows():
            dmc = "--" if r.model == "MDN" else rf"${mdn[f'DM_vs_{r.model}']:.2f}$ ({mdn[f'DM_p_vs_{r.model}']:.3f})"
            L.append(rf"{r.model} & ${r.NLL:.3f}$ & {r.CRPS:.4f} & {r.MCB_panel:.4f} & {r.PIT_p:.3f} & {dmc} \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "TableS29_spatial_holdout.tex").write_text("\n".join(L) + "\n")
        bd = pd.read_csv(OUT / "spatial_holdout_by_distance.csv")
        order = ["<=50 km", "50-100 km", "100-200 km", ">200 km"]
        lab = {"<=50 km": r"$\leq 50$ km", "50-100 km": "50--100 km", "100-200 km": "100--200 km",
               ">200 km": r"$> 200$ km"}
        L = [r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r" & & & \multicolumn{3}{c}{NLL} & \multicolumn{3}{c}{CRPS} \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
             r"Distance & Markets & $n$ & MDN & homo & het & MDN & homo & het \\", r"\midrule"]
        for b in order:
            g = bd[bd.km_to_training == b].set_index("model")
            if not len(g):
                continue
            L.append(rf"{lab[b]} & {int(g.markets.iloc[0])} & {int(g.n.iloc[0])} & "
                     + " & ".join(rf"${g.loc[m, 'NLL']:.3f}$" for m in ("MDN", "ARIMAX-homo", "ARIMAX-het")) + " & "
                     + " & ".join(f"{g.loc[m, 'CRPS']:.4f}" for m in ("MDN", "ARIMAX-homo", "ARIMAX-het")) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "TableS30_spatial_holdout_distance.tex").write_text("\n".join(L) + "\n")
    ag = _cat("comparison_regime_agreement")
    if ag is not None and len(ag):
        ag = ag.drop_duplicates("variant", keep="last")

        def f(v):
            r = ag[ag.variant == v]
            if not len(r) or v == "paper":
                return None
            r = r.iloc[0]
            return rf"{r.agreement:.2f} & {r.cohen_kappa:.2f} & {r.alert_agreement:.2f}"
        L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Model & Same quadrant & Cohen's $\kappa$ & Same Alert status \\", r"\midrule"]
        _panel(L, "A. Simpler models", VLAB, f, 4)
        L.append(r"\midrule")
        _panel(L, "B. Market-connection inputs", NLAB, f, 4)
        L += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "TableS27_regime_agreement.tex").write_text("\n".join(L) + "\n")


def main():
    table_geo("TableS15_admin_geography.tex")
    table_balance("TableS16_included_vs_excluded.tex")
    table_models()
    print(sorted(p.name for p in TAB.glob("TableS*.tex")))


if __name__ == "__main__":
    main()
