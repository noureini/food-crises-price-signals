"""LaTeX tables for the region-level design: Tables 1, 2 and 3 and SI Tables
S17-S22, S24-S26 and S31-S34.

Reads the CSV outputs of scripts 26 (signals and coping, three aggregation
rules), 27 (exposure heterogeneity), 28 (real-time forecast comparison), 29
(regimes from region-pooled D and H), 30 (signals vs real-time Cadre
Harmonise), 31 (where versus when) and 33 (household associations across
density models) and writes outputs/tables/Table*.tex.  Every
number in the tables is read from those CSVs.

Usage: uv run python scripts/analysis/36_tables_region_design.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/intermediate"
TAB = ROOT / "outputs/tables"
TAB.mkdir(parents=True, exist_ok=True)
SIG = ["H_a", "D_a", "U_a", "kappa_a"]
NAME = {"path_a": r"$\bar p^{\,\mathrm{roll}}$ (Path A)", "U_a": r"$\mathcal{U}$", "H_a": r"$H$",
        "D_a": r"$\mathcal{D}$", "kappa_a": r"$\kappa$", "ch": r"CH share in phases 3--5",
        "H_x_age": r"$H\times$ CH age", "PC1_Uk": r"$\mathrm{PC}_1(\mathcal{U},\kappa)$",
        "kappa_perp": r"$\kappa^{\perp}$"}
RULE = {"pooled": "Pooled density (main)", "wavg_admin2": "Market-weighted admin2 average",
        "agm": "Adjusted group means"}


def stars(p):
    if p is None or not np.isfinite(p):
        return ""
    return "^{***}" if p < .001 else "^{**}" if p < .01 else "^{*}" if p < .05 else ""


def cell(b, p, fmt="+.3f"):
    return f"${b:{fmt}}{stars(p)}$"


def pf(p):
    return "$<$0.001" if p < .001 else f"{p:.3f}"


def pp(p):
    return "$p<0.001$" if p < .001 else f"$p={p:.3f}$"


def write(name, lines):
    (TAB / name).write_text("\n".join(lines) + "\n")
    print("wrote", name)


def family_table(rule, stats, fname, rw="16"):
    d = pd.read_csv(OUT / f"region_table2_{rule}.csv")
    L = [r"\begin{tabular}{@{}ll" + "c" * 4 + "@{}}", r"\toprule",
         r"rCSI & Signal & $h=1$ & $h=2$ & $h=3$ & $h=4$ \\", r"\midrule"]
    for j, st in enumerate(stats):
        for i, v in enumerate(SIG):
            r1 = [st if i == 0 else "", NAME[v]]
            r2 = ["", ""]
            for h in range(1, 5):
                x = d[(d.stat == st) & (d["var"] == v) & (d.h == h)].iloc[0]
                r1.append(cell(x.b, x.p_wcb))
                r2.append(f"[${x.me_wsd_pp:+.2f}$; {x[f'p_rw{rw}']:.3f}; {x[f'q_bh{rw}']:.3f}]")
            L += [" & ".join(r1) + r" \\", " & ".join(r2) + r" \\[0.1em]"]
        if j < len(stats) - 1:
            L.append(r"\midrule")
    n = d[d.stat == stats[0]].groupby("h").n.first()
    ncl = d[d.stat == stats[0]].groupby("h").n_cl.first()
    L += [r"\midrule", r"Region-months & & " + " & ".join(f"{int(n[h]):,}" for h in range(1, 5)) + r" \\",
          r"Regions & & " + " & ".join(str(int(ncl[h])) for h in range(1, 5)) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    write(fname, L)


def joint_table(rule, hs, fname):
    d = pd.read_csv(OUT / f"region_table1_{rule}.csv")
    specs = ["A", "B", "A+B"]
    L = [r"\begin{tabular}{@{}l" + "ccc" * len(hs) + "@{}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$h={h}$}}" for h in hs) + r" \\",
         "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(hs))),
         " & " + " & ".join(specs * len(hs)) + r" \\", r"\midrule"]
    for v in ["path_a"] + SIG:
        r1, r2 = [NAME[v]], [""]
        for h in hs:
            for s in specs:
                x = d[(d.h == h) & (d.spec == s) & (d["var"] == v)]
                if len(x):
                    x = x.iloc[0]
                    r1.append(cell(x.b, x.p_wcb))
                    r2.append(f"[${x.me_wsd_pp:+.2f}$]")
                else:
                    r1.append("")
                    r2.append("")
        L += [" & ".join(r1) + r" \\", " & ".join(r2) + r" \\[0.15em]"]
    L.append(r"\midrule")

    def row(lbl, f):
        out = [lbl]
        for h in hs:
            for s in specs:
                x = d[(d.h == h) & (d.spec == s)].iloc[0]
                out.append(f(x, s))
        return " & ".join(out) + r" \\"

    L.append(row("Region-months", lambda x, s: f"{int(x.n):,}"))
    L.append(row("Regions", lambda x, s: f"{int(x.n_cl)}"))
    L.append(row(r"Within-$R^2$", lambda x, s: f"{x.r2w:.3f}"))
    L.append(row(r"Overall $R^2$", lambda x, s: f"{x.r2o:.3f}"))
    L.append(row(r"Wald signals$\mid$A, $p$",
                 lambda x, s: pf(x.wald_B_p) if s == "A+B" and np.isfinite(x.wald_B_p) else "---"))
    L += [r"\bottomrule", r"\end{tabular}"]
    write(fname, L)


def aggregation_table():
    """H, D, kappa single-signal (mean rCSI) under the three aggregation rules."""
    L = [r"\begin{tabular}{@{}ll" + "c" * 4 + "@{}}", r"\toprule",
         r"Aggregation rule & Signal & $h=1$ & $h=2$ & $h=3$ & $h=4$ \\", r"\midrule"]
    for j, rule in enumerate(RULE):
        d = pd.read_csv(OUT / f"region_table2_{rule}.csv")
        d = d[d.stat == "mean"]
        for i, v in enumerate(SIG):
            r1 = [RULE[rule] if i == 0 else "", NAME[v]]
            r2 = ["", ""]
            for h in range(1, 5):
                x = d[(d["var"] == v) & (d.h == h)].iloc[0]
                r1.append(cell(x.b, x.p_wcb))
                r2.append(f"[{pp(x.p_wcb)}]")
            L += [" & ".join(r1) + r" \\", " & ".join(r2) + r" \\[0.1em]"]
        n = d.groupby("h").n.first()
        ncl = d.groupby("h").n_cl.first()
        L.append(r"\quad Region-months (regions) & & "
                 + " & ".join(f"{int(n[h]):,} ({int(ncl[h])})" for h in range(1, 5)) + r" \\")
        if j < len(RULE) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("TableS18_aggregation_rules.tex", L)


def seasonal_table():
    """Joint model with country- and region-specific seasonal patterns (script
    26, seasonal()): entropy coefficient with wild-bootstrap p, and the joint Wald
    p of the four signals, for every specification."""
    s = pd.read_csv(OUT / "region_seasonal_pooled.csv")
    lab = {"Region + year-month (Table 1, B)": "None (Table 1, B)",
           "+ country x annual cycle (1 harmonic)": r"Country $\times$ annual cycle, 1 harmonic",
           "+ country x annual cycle (2 harmonics)": r"Country $\times$ annual cycle, 2 harmonics",
           "+ country x calendar month": r"Country $\times$ calendar month",
           "+ region x lean season (Jun-Sep)": r"Region $\times$ lean season (June--September)",
           "+ region x annual cycle (1 harmonic)": r"Region $\times$ annual cycle, 1 harmonic",
           "+ region x calendar month": r"Region $\times$ calendar month",
           "Region + country x year-month": r"Country $\times$ year-month (replaces year-month)"}
    specs = list(dict.fromkeys(s.spec))
    L = [r"\begin{tabular}{@{}lc" + "c" * 4 + "@{}}", r"\toprule",
         r"Added seasonal pattern & Extra & $h=1$ & $h=2$ & $h=3$ & $h=4$ \\", r"\midrule",
         r"\multicolumn{6}{@{}l}{\textit{A. Entropy $H$: coefficient [wild-bootstrap $p$]}} \\"]
    for sp in specs:
        d = s[(s.spec == sp) & (s["var"] == "H_a")].set_index("h")
        if sp.startswith("Region + country"):
            L.append(r"\addlinespace")
        L.append(lab[sp] + f" & {int(d.n_extra.iloc[0])} & " + " & ".join(cell(d.b[h], d.p_wcb[h]) for h in range(1, 5)) + r" \\")
        L.append(r" & & " + " & ".join(f"[{pp(d.p_wcb[h])}]" for h in range(1, 5)) + r" \\[0.1em]")
    L += [r"\midrule", r"\multicolumn{6}{@{}l}{\textit{B. Joint Wald test of the four signals, $p$}} \\"]
    for sp in specs:
        d = s[(s.spec == sp) & (s["var"] == "H_a")].set_index("h")
        if sp.startswith("Region + country"):
            L.append(r"\addlinespace")
        L.append(lab[sp] + f" & {int(d.n_extra.iloc[0])} & " + " & ".join(pp(d.wald_B_p[h]) for h in range(1, 5)) + r" \\")
    n = s.groupby("h").n.first()
    L += [r"\midrule", r"Region-months & & " + " & ".join(f"{int(n[h]):,}" for h in range(1, 5)) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    write("TableS21_seasonal_patterns.tex", L)


def reliability_table():
    r = pd.read_csv(OUT / "region_agm_reliability.csv", index_col=0)
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
         r"Signal & $n=1$ market & $n=2$ & $n=4$ \\", r"\midrule"]
    for k, lbl in (("H", NAME["H_a"]), ("D", NAME["D_a"]), ("U", NAME["U_a"]), ("kappa", NAME["kappa_a"])):
        L.append(lbl + " & " + " & ".join(f"{r.loc[k, c]:.2f}" for c in r.columns) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("TableS19_region_reliability.tex", L)


def exposure_table():
    e = pd.read_csv(OUT / "region_exposure.csv")
    c = e[e.spec.str.startswith("common")].set_index("h")
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r" & $h=1$ & $h=2$ & $h=3$ & $h=4$ \\", r"\midrule"]
    L.append(r"$\hat\delta_H$ ($H\times$exposure) & " + " & ".join(
        f"${c.loc[h, 'dH']:+.3f}$" for h in range(1, 5)) + r" \\")
    L.append(r"\quad H1: $\delta_H<0$, one-sided $p$ & " + " & ".join(
        pf(c.loc[h, "p_dH_one"]) for h in range(1, 5)) + r" \\")
    L.append(r"$\hat\delta_{\mathcal{D}}$ ($\mathcal{D}\times$exposure) & " + " & ".join(
        f"${c.loc[h, 'dD']:+.3f}$" for h in range(1, 5)) + r" \\")
    L.append(r"\quad 90\% CI & " + " & ".join(
        f"[${c.loc[h, 'ci90_dD_lo']:+.3f}$, ${c.loc[h, 'ci90_dD_hi']:+.3f}$]" for h in range(1, 5)) + r" \\")
    L.append(r"$\hat\delta_{\mathcal{D}}-\hat\delta_H$ & " + " & ".join(
        f"${c.loc[h, 'diff_dD_minus_dH']:+.3f}$" for h in range(1, 5)) + r" \\")
    L.append(r"\quad H2: $\delta_{\mathcal{D}}-\delta_H>0$, one-sided $p$ & " + " & ".join(
        pf(c.loc[h, "p_diff_one"]) for h in range(1, 5)) + r" \\")
    L += [r"\midrule", r"Region-months & " + " & ".join(f"{int(c.loc[h, 'n']):,}" for h in range(1, 5)) + r" \\",
          r"Regions & " + " & ".join(str(int(c.loc[h, "n_cl"])) for h in range(1, 5)) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    write("Table3_exposure_heterogeneity.tex", L)

    # matched exposures and placebos, h = 1
    m = e[(e.h == 1) & e.spec.str.startswith("matched")].iloc[0]
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"\multicolumn{5}{@{}l}{\textit{A. Matched exposures ($h=1$)}} \\",
         r" & $\hat\delta$ & $p$ & & \\", r"\midrule",
         rf"$H\times$ volatility exposure & ${m.dH:+.3f}$ & {pf(m.p_dH_one)} (one-sided) & & \\",
         rf"$\mathcal{{D}}\times$ novelty exposure & ${m.dD:+.3f}$ & {pf(m.p_dD_two)} & & \\",
         rf"$H\times$ novelty exposure & ${m.offdiag_H_x_nov:+.3f}$ & {pf(m.p_offdiag_H_x_nov)} & & \\",
         rf"$\mathcal{{D}}\times$ volatility exposure & ${m.offdiag_D_x_vol:+.3f}$ & {pf(m.p_offdiag_D_x_vol)} & & \\",
         r"\midrule",
         r"\multicolumn{5}{@{}l}{\textit{B. Placebo traits ($h=1$)}} \\",
         r"Trait & $H\times$trait alone & \multicolumn{2}{c}{Horse race: $H\times$vol.\ / $H\times$trait} & $r$(trait, vol.) \\",
         r"\midrule"]
    lbl = {"dist_to_capital_km": "Distance to capital", "dist_to_border_km": "Distance to border",
           "pop_density_25km": "Population density", "elevation_m": "Elevation"}
    for _, x in e[(e.h == 1) & e.spec.str.startswith("placebo")].iterrows():
        t = x.spec.replace("placebo ", "")
        L.append(rf"{lbl.get(t, t)} & ${x.dH:+.3f}$ ($p={x.p_dH_two:.2f}$) & "
                 rf"${x.horse_dH_vol:+.3f}$ ($p={x.horse_p_vol:.3f}$) & ${x.horse_dH_trait:+.3f}$ ($p={x.horse_p_trait:.2f}$)"
                 rf" & ${x.corr_trait_vol:+.2f}$ \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("TableS22_region_exposure_placebo.tex", L)


def regimes_table():
    g = pd.read_csv(OUT / "region_regime_rcsi.csv")
    per = pd.read_csv(OUT / "region_regime_persistence.csv")
    L = [r"\begin{tabular}{@{}ll" + "c" * 4 + "@{}}", r"\toprule",
         r"Taxonomy & Regime & $h=1$ & $h=2$ & $h=3$ & $h=4$ \\", r"\midrule"]
    for j, (tx, lbl) in enumerate((("density", r"Density $(\mathcal{D}, H)$"), ("raw", r"Raw $(\sigma, \mathrm{kurt})$"))):
        for i, rg in enumerate(["Routine volatility", "New equilibrium", "Alert"]):
            r1 = [lbl if i == 0 else "", rg]
            r2 = ["", ""]
            for h in range(1, 5):
                x = g[(g.taxonomy == tx) & (g.regime == rg) & (g.h == h)].iloc[0]
                r1.append(cell(x.b, x.p_wcb))
                r2.append(f"[${x.me_pp:+.1f}$ pp; {pp(x.p_wcb)}]")
            L += [" & ".join(r1) + r" \\", " & ".join(r2) + r" \\[0.1em]"]
        L.append(r"\midrule")
    n = g[g.taxonomy == "density"].groupby("h").n.first()
    L += [r"Region-months & & " + " & ".join(f"{int(n[h]):,}" for h in range(1, 5)) + r" \\", r"\midrule",
          r"\multicolumn{6}{@{}l}{\textit{Persistence: share of region-months in the same regime the next month (share of region-months in the regime)}} \\",
          r"Taxonomy & & Equilibrium & Routine vol. & New eq. & Alert \\"]
    for tx, lbl in (("density", "Density"), ("raw", "Raw")):
        p = per[per.taxonomy.str.startswith(tx)].set_index("regime")
        L.append(lbl + " & & " + " & ".join(
            f"{p.loc[r, 'persistence']:.2f} ({p.loc[r, 'share']:.2f})"
            for r in ["Equilibrium", "Routine volatility", "New equilibrium", "Alert"]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("TableS34_region_regimes.tex", L)


def ch_forecast_table():
    s = pd.read_csv(OUT / "realtime_forecast_scores.csv")
    dm = pd.read_csv(OUT / "realtime_forecast_dm.csv")
    ev = pd.read_csv(OUT / "realtime_forecast_events.csv")
    lab = {"M0": "M0: region + calendar month", "M1": "M1: M0 + last observed rCSI", "M2": "M2: M1 + real-time CH",
           "M3": "M3: M1 + Path A", "M4": r"M4: M1 + $\mathcal{U}, H, \mathcal{D}, \kappa$",
           "M5": r"M5: M2 + $\mathcal{U}, H, \mathcal{D}, \kappa$"}
    L = [r"\begin{tabular}{@{}l" + "c" * 4 + "@{}}", r"\toprule",
         r" & $h=1$ & $h=2$ & $h=3$ & $h=4$ \\", r"\midrule",
         r"\multicolumn{5}{@{}l}{\textit{A. Mean squared error, logit prevalence (lower is better)}} \\"]
    for m in lab:
        L.append(lab[m] + " & " + " & ".join(
            f"{s[(s.model == m) & (s.h == h)].mse_logit.iloc[0]:.3f}" for h in range(1, 5)) + r" \\")
    L += [r"\midrule", r"\multicolumn{5}{@{}l}{\textit{B. Diebold--Mariano, one-sided $p$ (row model better than comparator)}} \\"]
    for m, v in (("M1", "M0"), ("M2", "M1"), ("M3", "M1"), ("M4", "M1"), ("M5", "M2"), ("M4", "M2")):
        L.append(f"{m} vs {v} & " + " & ".join(
            pf(dm[(dm.model == m) & (dm.vs == v) & (dm.h == h)].p_one_sided.iloc[0]) for h in range(1, 5)) + r" \\")
    e8 = ev[ev["quantile"] == 0.8]
    L += [r"\midrule", r"\multicolumn{5}{@{}l}{\textit{C. Crisis months (top 20\%), matched alert rate: hit rate / AUC}} \\"]
    for m in ["M1", "M2", "M4", "M5"]:
        L.append(m + " & " + " & ".join(
            "{:.2f} / {:.2f}".format(*e8[(e8.model == m) & (e8.h == h)][["hit_rate", "auc"]].iloc[0])
            for h in range(1, 5)) + r" \\")
    t = dm.groupby("h").T.first()
    L += [r"\midrule", r"Forecast months & " + " & ".join(str(int(t[h])) for h in range(1, 5)) + r" \\",
          r"Region-months & " + " & ".join(str(int(s[s.h == h].n.iloc[0])) for h in range(1, 5)) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    write("TableS33_realtime_forecasts.tex", L)


def ch_conditional_table():
    r = pd.read_csv(OUT / "ch_control.csv")
    a = r[r.test.str.startswith("a")]
    b = r[r.test.str.startswith("b")]
    rows = [("H only (same sample)", "H_a", a), ("H + CH", "H_a", a), ("H + CH", "ch", a),
            ("CH only", "ch", a), ("signals + CH", "H_a", a), ("H + CH + H x age", "H_x_age", b)]
    lbl = {("H only (same sample)", "H_a"): r"$H$ alone", ("H + CH", "H_a"): r"$H$, controlling for CH",
           ("H + CH", "ch"): r"CH, controlling for $H$", ("CH only", "ch"): "CH alone",
           ("signals + CH", "H_a"): r"$H$, all four signals + CH",
           ("H + CH + H x age", "H_x_age"): r"$H\times$ months since CH publication"}
    L = [r"\begin{tabular}{@{}l" + "c" * 4 + "@{}}", r"\toprule",
         r" & $h=1$ & $h=2$ & $h=3$ & $h=4$ \\", r"\midrule"]
    for spec, v, d in rows:
        r1, r2 = [lbl[(spec, v)]], [""]
        for h in range(1, 5):
            x = d[(d.spec == spec) & (d["var"] == v) & (d.h == h)].iloc[0]
            r1.append(cell(x.b, x.p_wcb))
            r2.append(f"[{pp(x.p_wcb)}" + (f"; ${x.me_wsd_pp:+.2f}$ pp" if np.isfinite(x.get("me_wsd_pp", np.nan)) else "") + "]")
        L += [" & ".join(r1) + r" \\", " & ".join(r2) + r" \\[0.1em]"]
    n = a[a.spec == "H + CH"].groupby("h").n.first()
    ncl = a[a.spec == "H + CH"].groupby("h").n_cl.first()
    L += [r"\midrule", r"Region-months & " + " & ".join(f"{int(n[h]):,}" for h in range(1, 5)) + r" \\",
          r"Regions & " + " & ".join(str(int(ncl[h])) for h in range(1, 5)) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    write("TableS32_entropy_and_cadre_harmonise.tex", L)


def composite_table():
    c = pd.read_csv(OUT / "region_composite_pooled.csv")
    L = [r"\begin{tabular}{@{}ll" + "c" * 4 + "@{}}", r"\toprule",
         r"Specification & Signal & $h=1$ & $h=2$ & $h=3$ & $h=4$ \\", r"\midrule"]
    specs = [("H+D+PC1(U,kappa)", r"$H$, $\mathcal{D}$, $\mathrm{PC}_1$", ["H_a", "D_a", "PC1_Uk"]),
             ("H+D+U+kappa_perp", r"$H$, $\mathcal{D}$, $\mathcal{U}$, $\kappa^{\perp}$", ["H_a", "D_a", "U_a", "kappa_perp"])]
    for j, (sp, lbl, vs) in enumerate(specs):
        for i, v in enumerate(vs):
            r1 = [lbl if i == 0 else "", NAME[v]]
            r2 = ["", ""]
            for h in range(1, 5):
                x = c[(c.spec == sp) & (c["var"] == v) & (c.h == h)].iloc[0]
                r1.append(cell(x.b, x.p_wcb))
                r2.append(f"[${x.me_wsd_pp:+.2f}$; {pp(x.p_wcb)}]")
            L += [" & ".join(r1) + r" \\", " & ".join(r2) + r" \\[0.1em]"]
        if j == 0:
            L.append(r"\midrule")
    n = c[c.spec == specs[0][0]].groupby("h").n.first()
    L += [r"\midrule", r"Region-months & & " + " & ".join(f"{int(n[h]):,}" for h in range(1, 5)) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    write("Table2B_anticipated_pressure_composite.tex", L)


def where_when_table():
    w = pd.read_csv(OUT / "where_when.csv").set_index("stat")
    v = lambda k: w.loc[k, "value"]
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
         r" & CH share in phases 3--5 & Entropy $H$ & rCSI prevalence \\", r"\midrule",
         r"Share of variance within region & " + " & ".join(f"{100 * v(f'within_share_{k}'):.0f}\\%" for k in ("CH", "H", "rCSI")) + r" \\",
         r"Between-region correlation with rCSI & " + f"${v('between_corr_CH_rCSI'):+.2f}$ & ${v('between_corr_H_rCSI'):+.2f}$ & --- \\\\"]
    for lab, key in (("Without region effects, alone", "only"), ("Without region effects, jointly", "CH + H")):
        cells = []
        for var, nm in (("ch_z", "CH"), ("H_z", "H")):
            k = [i for i in w.index if i.startswith(f"{nm} only" if key == "only" else key) and i.endswith(var)][0]
            cells.append(f"${w.loc[k, 'me_pp_per_sd']:+.1f}$ pp ({pp(w.loc[k, 'p_wcb'])})")
        L.append(lab + " & " + " & ".join(cells) + r" & --- \\")
    L += [r"\midrule", f"Region-months (regions) & \\multicolumn{{3}}{{c}}{{{int(v('n_region_months'))} ({int(v('n_regions'))})}} \\\\",
          r"\bottomrule", r"\end{tabular}"]
    write("TableS31_where_versus_when.tex", L)


def _main_k():
    """Number of mixture components of the shipped model (label from data)."""
    import json
    return json.loads((ROOT / "models/mdn_h1/best_hparams.json").read_text())["n_components"]


VLAB = [("paper", f"Main model ($K={_main_k()}$)"),
        ("K1", "Single-component Laplace network ($K=1$, own search)"),
        ("arimax_het", "Heteroskedastic ARIMAX (Gaussian)")]
NLAB = [("hav3", "3 nearest by distance (paper rule, rebuilt)"), ("cty3", "3 nearest within country"),
        ("tt3", "3 quickest by travel time"), ("ttc3", "3 quickest by travel time, within country"),
        ("nn1", "Nearest market only"), ("nn0", "No neighbour inputs")]


def variant_region_tables():
    f = OUT / "comparison_region_regressions.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    for sig, fname in (("H_a", "TableS24_entropy_across_models.tex"), ("D_a", "TableS25_regime_distance_across_models.tex"),
                       ("U_a", "TableS26_upside_across_models.tex")):
        L = [r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{One signal at a time} & \multicolumn{4}{c}{Four signals jointly} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Model & $h=1$ & 2 & 3 & 4 & $h=1$ & 2 & 3 & 4 \\", r"\midrule"]
        for title, labs in (("A. Main model and simpler models", VLAB), ("B. Market-connection inputs", NLAB)):
            L.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
            for v, lab in labs:
                q = d[(d.variant == v) & (d["var"] == sig)]
                if not len(q):
                    continue
                cells = []
                for sp in ("single", "joint"):
                    for h in range(1, 5):
                        z = q[(q.spec == sp) & (q.h == h)].iloc[0]
                        cells.append(f"${z.me_wsd_pp:+.2f}{stars(z.p_wcb)}$")
                L.append(lab + " & " + " & ".join(cells) + r" \\")
            if title.startswith("A"):
                L.append(r"\midrule")
        L += [r"\bottomrule", r"\end{tabular}"]
        write(fname, L)


def main():
    family_table("pooled", ["mean"], "Table2A_univariate_associations.tex")
    family_table("pooled", ["mean", "max", "min"], "TableS20_family48.tex", rw="48")
    joint_table("pooled", [1, 2], "Table1_path_a_vs_path_b.tex")
    joint_table("pooled", [3, 4], "TableS17_path_a_vs_path_b_h34.tex")
    aggregation_table()
    seasonal_table()
    reliability_table()
    exposure_table()
    regimes_table()
    ch_forecast_table()
    ch_conditional_table()
    composite_table()
    variant_region_tables()
    if (OUT / "where_when.csv").exists():
        where_when_table()


if __name__ == "__main__":
    main()
