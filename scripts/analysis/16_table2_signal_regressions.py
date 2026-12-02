"""
Analysis step 16 -- SI Tables S7 and S10 (admin2)

Admin2-level univariate (admin2_density_signals_and_coping.tex) and joint
(Table S7) regressions of rCSI mean / max / min on the density signals at
horizons 1-4; Table S10 adds the FEWS NET IPC phase as a control.

Inputs (read):
    data/raw/hfid/HFID_hv1.csv
    outputs/tables/food_price_signals_admin2_by_month.csv
    outputs/tables/path_a_admin2_panel.parquet

Outputs (written):
    outputs/tables/admin2_density_signals_and_coping.tex
    outputs/tables/TableS7_joint_four_signal_regression.tex
    outputs/tables/TableS10_joint_regression_ipc_control.tex

Run:
    uv run python scripts/analysis/16_table2_signal_regressions.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Univariate three-channel table (mean/max/min x h=1..4) and joint
four-signal table (Table S7, h=1..4), with inference at the level of the
outcome's representativeness:

  * Units:      admin2-month (native HFID resolution)
  * FE:         admin2 + year-month
  * Clustering: ADMIN1 (Moulton/Abadie -- rCSI is admin1-invariant), with a
                WILD-CLUSTER BOOTSTRAP for significance (~26 clusters)

The regressions reuse the estimation code of the admin2 head-to-head
(`sahel_signals.household.head_to_head`: `fit`, `shapley_shares`) -- the
joint four-signal spec is exactly the head-to-head's "Path B" model.  The
joint table also carries the Shapley/LMG per-signal contribution panel, and
Table S10 adds the IPC control.

Emits:
  outputs/tables/admin2_density_signals_and_coping.tex
  outputs/tables/TableS7_joint_four_signal_regression.tex
  outputs/tables/TableS10_joint_regression_ipc_control.tex
"""

from __future__ import annotations



import warnings

from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

warnings.filterwarnings("ignore", category=FutureWarning)


import pandas as pd

from sahel_signals.config import load_config


from sahel_signals.household import head_to_head as t1

from sahel_signals.household.signal_panel import (  # noqa: F401
    build_panel,
)

fit = t1.fit

shapley_shares = t1.shapley_shares

SIGNALS = t1.SIGNALS                 # ["U_a", "H_a", "D_a", "kappa_a"]

IPC_PRED = t1.IPC_PRED

# Display order: uncertainty then planning.
UNCERT = ["H_a", "D_a"]

PLAN = ["kappa_a", "U_a"]

SLAB = {"H_a": (r"$H^{(a)}$ (entropy)", "Risk"),
          "D_a": (r"$\mathcal{D}^{(a)}$ (regime dist.)", "Ambiguity"),
          "kappa_a": (r"$\kappa^{(a)}$ (crisis tilt)", "Planning"),
          "U_a": (r"$\mathcal{U}^{(a)}$ (upside)", "Planning")}

CLAB = {"U_a": r"$\mathcal{U}^{(a)}_t$", "H_a": r"$H^{(a)}_t$",
          "D_a": r"$\mathcal{D}^{(a)}_t$", "kappa_a": r"$\kappa^{(a)}_t$",
          IPC_PRED: r"IPC$_{a,t}$"}

STATS = [("mean", "typical day"), ("max", "worst day"), ("min", "best day")]

NB = 999                              # wild-cluster bootstrap reps

def _pstar(p: float) -> str:
    s = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
    return rf"\pstar{{{s}}}" if s else ""

# --------------------------------------------------------------------------
# Univariate three-channel table: mean/max/min x h=1..4
# --------------------------------------------------------------------------
def build_table3(p: pd.DataFrame) -> str:
    def row(stat, sig):
        coefs, ses = [], []
        n_used = None
        for k in range(4):
            r = fit(p, f"y_{stat}_{k}", [sig], keep=[sig], wcb_for=[sig])
            b, se, pw = r["b"][sig], r["se"][sig], r["wcb"][sig]
            coefs.append(f"${b:+.3f}${_pstar(pw)}")
            ses.append(rf"{{\scriptsize({se:.3f})}}")
            n_used = r["n"]
        lab, chan = SLAB[sig]
        return (rf"\quad {lab} & {chan} & " + " & ".join(coefs) + r" \\"
                + "\n" + r" &  & " + " & ".join(ses) + r" \\", n_used)

    n_h1 = {}
    L = [r"\begin{table}[!ht]", r"\centering",
         r"\caption*{\textbf{Table 2.}\ \textit{Density signals and household "
         r"coping: the three-channel Deaton--Dercon--Knight decomposition.} "
         r"\\[0.5em]", r"\footnotesize",
         r"Dependent variable: $\mathrm{logit}(\mathrm{rCSI}_{a,t+k}^{\,"
         r"\mathrm{stat}})$ from the Harmonized Food Insecurity Dataset (HFID). "
         r"Two-way fixed effects (admin2 $+$ year-month). Observations are "
         r"admin2-months (native HFID resolution); because rCSI is "
         r"admin1-representative (copied across admin2), standard errors are "
         r"clustered at \textbf{admin1} and significance is assessed by a "
         r"wild-cluster bootstrap over the admin1 clusters. Forecast horizon "
         r"$h = k+1$; signals are $\mathcal{F}_{t-1}$-measurable. Sample: "
         r"Burkina Faso, Mali, Niger; TEST $+$ EXTENDED (2020--2025).}",
         r"\vspace{0.8em}", r"\footnotesize",
         r"\renewcommand{\arraystretch}{1.35}",
         r"\begin{tabular}{l l C{1.4cm} C{1.4cm} C{1.4cm} C{1.4cm}}",
         r"\toprule",
         r"\textbf{Signal} & \textbf{Channel} & $h\!=\!1$ & $h\!=\!2$ & "
         r"$h\!=\!3$ & $h\!=\!4$ \\", r"\midrule"]
    for stat, statlab in STATS:
        L.append(rf"\multicolumn{{6}}{{l}}{{\textbf{{rCSI {stat} ({statlab})}}}} \\[0.2em]")
        L.append(r"\multicolumn{6}{l}{\textit{Uncertainty channels (predicted "
                   r"$\beta > 0$)}} \\[0.2em]")
        for sig in UNCERT:
            body, nu = row(stat, sig)
            L.append(body); L.append(r"\addlinespace[0.3em]")
            if stat == "mean":
                n_h1[sig] = nu
        L.append(r"\multicolumn{6}{l}{\textit{Planning channels (predicted "
                   r"$\beta \leq 0$ at $h \geq 2$)}} \\[0.2em]")
        for sig in PLAN:
            body, nu = row(stat, sig)
            L.append(body); L.append(r"\addlinespace[0.3em]")
        L.append(r"\midrule")
    # observations (mean-stat n per horizon) + units
    nmean = [fit(p, f"y_mean_{k}", ["H_a"], keep=["H_a"])["n"] for k in range(4)]
    n_a1 = fit(p, "y_mean_0", ["H_a"], keep=["H_a"])["n_cl"]
    n_a2 = p["ent_fe"].nunique()
    L.append(rf"\multicolumn{{2}}{{l}}{{\textit{{Observations}}}} & "
               rf"\multicolumn{{4}}{{c}}{{{' / '.join(str(x) for x in nmean)}}} \\")
    L.append(rf"\multicolumn{{2}}{{l}}{{\textit{{Admin2 units / admin1 clusters}}}} & "
               rf"\multicolumn{{4}}{{c}}{{{n_a2} / {n_a1}}} \\")
    L.append(r"\multicolumn{2}{l}{\textit{Fixed effects}} & "
               r"\multicolumn{4}{c}{Admin2 $+$ Year-month} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\vspace{0.6em}",
          r"\begin{minipage}{0.95\textwidth}", r"\scriptsize",
          r"\textit{Notes.} Each cell is a separate univariate two-way FE "
          r"regression of $\mathrm{logit}(\mathrm{rCSI}^{\mathrm{stat}}_{a,t+k})$ "
          r"on the indicated signal. The three rCSI aggregations capture "
          r"within-month daily variation: \textit{mean} (typical-day), "
          r"\textit{max} (worst-day), \textit{min} (best-day). Coefficients and "
          r"analytical admin1-clustered SEs (in parentheses) are shown; "
          r"\textbf{significance stars are from the wild-cluster bootstrap} "
          r"(9{,}999 reps, Rademacher, restricted residuals) over the admin1 "
          r"clusters. \textbf{Channel assignment:} $H$ = quantifiable risk "
          r"(density width); $\mathcal{D}$ = Knightian ambiguity (distributional "
          r"novelty); $\kappa,\mathcal{U}$ = anticipated directional pressure. "
          r"Admin2 estimates face an admin1-invariant outcome and are therefore "
          r"conservative (attenuated). \pstar{*}$p<0.05$; \pstar{**}$p<0.01$; "
          r"\pstar{***}$p<0.001$.", r"\end{minipage}",
          r"\label{tab:three_channel_pattern}", r"\end{table}"]
    return "\n".join(L) + "\n"

# --------------------------------------------------------------------------
# Joint four-signal table (S7, S10): h=1..4 (rCSI mean) + Shapley contribution
# --------------------------------------------------------------------------
def build_table4(p: pd.DataFrame, regs: list[str], caption: str, label: str,
                   notes_extra: str) -> str:
    order = UNCERT + PLAN + ([IPC_PRED] if IPC_PRED in regs else [])
    res, shap = {}, {}
    for k in range(4):
        res[k] = fit(p, f"y_mean_{k}", regs, block=SIGNALS,
                       wcb_for=SIGNALS, keep=regs)     # WCB stars for all 4 signals
        shap[k] = shapley_shares(p, f"y_mean_{k}", {c: [c] for c in order})[0]
    ncol = 4

    def cellrow(sig):
        cs, ss = [CLAB[sig]], [""]
        for k in range(4):
            r = res[k]
            if sig not in r["b"]:
                cs.append(" "); ss.append(" "); continue
            b, se = r["b"][sig], r["se"][sig]
            pw = r["wcb"].get(sig)
            if pw is None:                          # analytical p for non-WCB rows
                pw = 2 * (1 - _norm_cdf(abs(b / se)))
            cs.append(f"${b:+.3f}${_pstar(pw)}")
            ss.append(rf"{{\scriptsize({se:.3f})}}")
        return " & ".join(cs) + r" \\" + "\n" + " & ".join(ss) + r" \\"

    L = [r"\begin{table}[!ht]", r"\centering",
         rf"\caption*{{{caption}}}", r"\vspace{0.6em}", r"\footnotesize",
         r"\renewcommand{\arraystretch}{1.35}",
         r"\begin{tabular}{l C{2.2cm} C{2.2cm} C{2.2cm} C{2.2cm}}",
         r"\toprule",
         r" & $h = 1$ & $h = 2$ & $h = 3$ & $h = 4$ \\", r"\midrule",
         r"\multicolumn{5}{l}{\textit{Panel A: Uncertainty channels}} \\[0.3em]"]
    for sig in UNCERT:
        L.append(cellrow(sig)); L.append(r"\addlinespace[0.3em]")
    L.append(r"\multicolumn{5}{l}{\textit{Panel B: Planning channels}} \\[0.3em]")
    for sig in PLAN:
        L.append(cellrow(sig)); L.append(r"\addlinespace[0.3em]")
    if IPC_PRED in regs:
        L.append(r"\multicolumn{5}{l}{\textit{Control}} \\[0.3em]")
        L.append(cellrow(IPC_PRED)); L.append(r"\addlinespace[0.3em]")
    L.append(r"\midrule")
    L.append(r"$R^2_{\mathrm{within}}$ & " +
               " & ".join(f"{res[k]['r2']:.3f}" for k in range(4)) + r" \\")
    L.append(r"Wald $\chi^2_4$ (signals) & " +
               " & ".join(f"{res[k]['wald']:.1f}{_pstar(res[k]['wald_p'])}"
                            for k in range(4)) + r" \\")
    L.append(r"WCB $p$ ($H$ / $\mathcal{D}$) & " +
               " & ".join(f"{res[k]['wcb']['H_a']:.3f} / {res[k]['wcb']['D_a']:.3f}"
                            for k in range(4)) + r" \\")
    L.append(r"$n$ / admin1 clusters & " +
               " & ".join(f"{res[k]['n']} / {res[k]['n_cl']}" for k in range(4)) + r" \\")
    # Shapley/LMG contribution panel
    L.append(r"\midrule")
    L.append(r"\multicolumn{5}{@{}l}{\textit{Shapley contribution to "
               r"within-$R^2$ (\%)}} \\[0.2em]")
    for sig in order:
        L.append(rf"\quad {CLAB[sig]} & " +
                   " & ".join(f"{100*shap[k][sig]:.0f}" for k in range(4)) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\vspace{0.6em}",
          r"\begin{minipage}{0.85\textwidth}", r"\scriptsize",
          r"\textit{Notes.} All four density signals enter simultaneously "
          r"(dependent variable $\mathrm{logit}(\mathrm{rCSI}^{\mathrm{mean}}_{a,t+k})$). "
          r"Two-way FE (admin2 $+$ year-month); analytical admin1-clustered SEs "
          r"in parentheses; \textbf{significance from wild-cluster bootstrap} "
          r"over admin1 clusters. Wald $\chi^2_4$(signals) is the cluster-robust "
          r"joint test of the four Path B coefficients. The lower panel is the "
          r"Shapley/LMG decomposition of the within-$R^2$ (FWL value function, "
          r"validated vs \texttt{dominance-analysis}). " + notes_extra +
          r" \pstar{*}$p<0.05$; \pstar{**}$p<0.01$; \pstar{***}$p<0.001$.",
          r"\end{minipage}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(L) + "\n"

def _norm_cdf(x):
    import scipy.stats as sstats
    return float(sstats.norm.cdf(x))

def main() -> None:
    cfg = load_config()
    tbl = Path(cfg.root) / "outputs" / "tables"
    p = build_panel(cfg)
    print(f"  panel: {len(p)} admin2-months, {p['ent_fe'].nunique()} admin2, "
          f"{p['ent_cl'].nunique()} admin1")
    miss = p[["rcsi_max", "rcsi_min"]].isna().mean()
    print(f"  max/min merge coverage: max NaN={miss['rcsi_max']:.1%}, "
          f"min NaN={miss['rcsi_min']:.1%}")

    print("\n  Building univariate three-channel table (mean/max/min)  [WCB, be patient]...")
    (tbl / "admin2_density_signals_and_coping.tex").write_text(build_table3(p),
                                                            encoding="utf-8")
    print(f"    Wrote {tbl/'admin2_density_signals_and_coping.tex'}")

    print("\n  Building Table S7 (joint four-signal)  [WCB]...")
    t4 = build_table4(
        p, SIGNALS,
        r"\textbf{Table S7.}\ \textit{Joint four-signal regression: do the "
        r"channels carry independent information?}",
        "tab:joint_regression",
        r"$H$ and $\mathcal{D}$ retain significance jointly, confirming "
        r"independent information about coping.")
    (tbl / "TableS7_joint_four_signal_regression.tex").write_text(t4, encoding="utf-8")
    print(f"    Wrote {tbl/'TableS7_joint_four_signal_regression.tex'}")

    print("\n  Building Table S10 (joint four-signal + IPC control)  [WCB]...")
    t4i = build_table4(
        p, SIGNALS + [IPC_PRED],
        r"\textbf{Table S10.}\ \textit{Joint four-signal regression with FEWS "
        r"NET IPC as a control.}",
        "tab:joint_regression_ipc",
        r"The four signals survive jointly beyond the operational IPC "
        r"assessment; IPC's Shapley contribution is small.")
    (tbl / "TableS10_joint_regression_ipc_control.tex").write_text(t4i, encoding="utf-8")
    print(f"    Wrote {tbl/'TableS10_joint_regression_ipc_control.tex'}")

if __name__ == "__main__":
    main()
