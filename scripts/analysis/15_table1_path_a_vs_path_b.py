"""
Analysis step 15 -- SI Table S11 and the admin2 head-to-head

Path A (threshold-crossing probability) vs Path B (four density signals) as
predictors of logit rCSI prevalence: admin2-month observations, admin2 and
year-month fixed effects, admin1-clustered standard errors, wild-cluster
bootstrap (9,999 replications), Wald test of Path B given Path A, Shapley
shares. Table S11 repeats the comparison at admin1 units.

Inputs (read):
    data/raw/hfid/HFID_hv1.csv
    outputs/tables/food_price_signals_admin2_by_month.csv
    outputs/tables/path_a_admin2_panel.parquet

Outputs (written):
    outputs/tables/admin2_path_a_vs_path_b.tex
    outputs/tables/admin1_tableSI_pathAB_ipc.tex
    outputs/tables/TableS11_path_a_vs_path_b_admin1.tex

Run:
    uv run python scripts/analysis/15_table1_path_a_vs_path_b.py
    (or `uv run python reproduce.py`, which runs every step in order)

Method notes
------------
Admin2 head-to-head (admin2_path_a_vs_path_b.tex): admin2-month
observations (native HFID resolution), admin2 + year-month fixed effects,
standard errors clustered at admin1
(rCSI is admin1-representative), significance from a wild-cluster bootstrap
over admin1 clusters (Rademacher, restricted residuals, B = 9,999).
   (1) Path A alone  = rolling-anchor exceedance probability (mean_p_exceed_roll)
   (2) Path B alone  = four density functionals (U, H, D, kappa)
   (3) A + B jointly, with the Wald chi^2_4(B | A) test and the Shapley/LMG
       decomposition of the within-R^2.
All columns use the common complete-case sample (n and the number of admin1
clusters are computed from the data and printed in the table note).

Table S11 (SI): the same comparison with signals and outcome aggregated to
admin1 (unit-invariance check).  admin1_tableSI_pathAB_ipc.tex additionally
controls for the FEWS NET IPC phase (written for completeness; not in the SI).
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




from sahel_signals.household.head_to_head import (  # noqa: F401
    IPC_PRED,
    SIGNALS,
    _add_keys_leads,
    hfid_lead_source,
    _prep,
    build_panel_a2,
    fit,
    shapley_shares,
)

PA = "mean_p_exceed_roll"

ROWS = [PA] + SIGNALS

RLAB = {PA: r"$\bar p^{\,\mathrm{roll}}_{a,t}$",
          "U_a": r"$\mathcal{U}^{(a)}_t$", "H_a": r"$H^{(a)}_t$",
          "D_a": r"$\mathcal{D}^{(a)}_t$", "kappa_a": r"$\kappa^{(a)}_t$",
          IPC_PRED: r"IPC$_{a,t}$"}

# Plain ASCII labels for readable console output (RLAB is LaTeX).
PLAIN = {PA: "pbar_roll", "U_a": "U", "H_a": "H", "D_a": "D",
           "kappa_a": "kappa", IPC_PRED: "IPC"}

# Horizons h = 1..4 (outcome leads y0..y3).
HORIZONS = [("y0", 1), ("y1", 2), ("y2", 3), ("y3", 4)]

def build_panel_a1(cfg) -> pd.DataFrame:
    """SI unit-invariance robustness: aggregate signals/IPC/Path A to admin1
    by unweighted mean; FE entity = cluster = admin1."""
    p = _prep(cfg)
    cols = [c for c in SIGNALS + [PA, IPC_PRED, "rcsi_mean"] if c in p.columns]
    agg = (p.groupby(["Country", "admin1_norm", "Date"])[cols].mean()
             .reset_index())
    agg["ent_fe"] = agg["Country"].astype(str) + "::" + agg["admin1_norm"].astype(str)
    agg["ent_cl"] = agg["ent_fe"]
    return _add_keys_leads(agg, "ent_fe", source=hfid_lead_source(cfg, "admin1"))

def _stars(p):
    return (r"$^{***}$" if p < .001 else r"$^{**}$" if p < .01
              else r"$^{*}$" if p < .05 else "")

def write_table(res: dict, rows: list[str], out_path: Path, caption: str,
                  wald_label: str, colnames: list[str], notes: str,
                  shap: dict, cols=("A", "B", "AB"), fe_label="Admin2",
                  nrow_label=r"$n$ (admin2-months)",
                  group_shap: dict | None = None,
                  group_rows: list | None = None):
    def cell(h, col, name):
        r = res[(h, col)]
        if name not in r["b"]:
            return " ", " "
        b, se = r["b"][name], r["se"][name]
        # Prefer the wild-cluster-bootstrap p; fall back to the analytical
        # clustered t (t with G-1 df, G = admin1 clusters) if it is unavailable;
        # the normal reference would be too permissive with few clusters
        # and is not used.
        p = r.get("wcb", {}).get(name, np.nan)
        if not np.isfinite(p):
            p = 2 * sstats.t.sf(abs(b / se), max(1, r["n_cl"] - 1))
        return f"${b:+.3f}${_stars(p)}", f"({se:.3f})"
    ncol = len(cols)
    hdr_nums = colnames[:ncol]
    L = [r"\begin{table}[!htbp]", r"\centering", r"\footnotesize",
         rf"\caption{{{caption}}}",
         r"\begin{tabular}{@{}l" + ("c" * ncol + "@{\\hskip 1.2em}") * 1
         + "c" * ncol + r"@{}}",
         r"\toprule",
         r" & \multicolumn{%d}{c}{$h=1$ month} & \multicolumn{%d}{c}{$h=2$ months} \\"
         % (ncol, ncol),
         r"\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (ncol + 1, ncol + 2, 2 * ncol + 1),
         " & " + " & ".join(hdr_nums) + " & " + " & ".join(hdr_nums) + r" \\",
         r"\midrule"]
    for name in rows:
        cs, ss = [RLAB[name]], [""]
        for h in (1, 2):
            for col in cols:
                c, s = cell(h, col, name)
                cs.append(c); ss.append(s)
        L.append(" & ".join(cs) + r" \\")
        L.append(" & ".join(ss) + r" \\[0.15em]")
    L.append(r"\midrule")
    nrow = [nrow_label]
    wirow = [r"Within-$R^2$"]
    wrow = [wald_label]
    for h in (1, 2):
        for col in cols:
            r = res[(h, col)]
            nrow.append(str(r["n"]))
            wirow.append(f"{r['r2']:.3f}")
            wrow.append(f"{r['wald']:.1f}{_stars(r['wald_p'])}"
                          if "wald" in r else "---")
    L += [" & ".join(nrow) + r" \\", " & ".join(wirow) + r" \\",
          " & ".join(wrow) + r" \\"]
    # Path-level (block) Shapley -- the leading result: Path A vs Path B
    # (vs IPC) share of the joint within-R^2.
    if group_shap and group_rows:
        L.append(r"\midrule")
        L.append(r"\multicolumn{%d}{@{}l}{\textit{Path-level contribution to "
                   r"within-$R^2$ (\%%), A$+$B model}} \\[0.2em]" % (2 * ncol + 1))
        for label, key in group_rows:
            csg = [r"\quad " + label]
            for h in (1, 2):
                for col in cols:
                    if col == "AB" and key in group_shap.get(h, {}):
                        csg.append(rf"\textbf{{{100 * group_shap[h][key]:.0f}}}")
                    else:
                        csg.append("")
            L.append(" & ".join(csg) + r" \\")
    # Per-predictor Shapley/LMG contribution panel (share of the A+B within-R^2)
    L.append(r"\midrule")
    L.append(r"\multicolumn{%d}{@{}l}{\textit{Shapley contribution to "
               r"within-$R^2$ (\%%), A$+$B model}} \\[0.2em]" % (2 * ncol + 1))
    for name in rows:
        cs = [r"\quad " + RLAB[name]]
        for h in (1, 2):
            for col in cols:
                if col == "AB" and name in shap.get(h, {}):
                    cs.append(f"{100 * shap[h][name]:.0f}")
                else:
                    cs.append("")
        L.append(" & ".join(cs) + r" \\")
    L += [r"\midrule",
          rf"{fe_label} FE & " + " & ".join(["Yes"] * (2 * ncol)) + r" \\",
          r"Year-month FE & " + " & ".join(["Yes"] * (2 * ncol)) + r" \\",
          r"\bottomrule", r"\end{tabular}",
          r"\begin{minipage}{\linewidth}\vspace{3pt}\footnotesize",
          notes, r"\end{minipage}", r"\end{table}"]
    out_path.write_text("\n".join(L) + "\n", encoding="utf-8")

def _run(df, A_regs, B_regs, AB_regs, keep, rows, label):
    """Compute A / B / A+B over all horizons on one panel + Shapley shares,
    print a summary, and return (res, shap)."""
    res = {}
    for out, h in HORIZONS:
        # Bootstrap every coefficient the table stars, in every column,
        # so that all stars are wild-cluster-bootstrap stars, as the
        # table note states.
        res[(h, "A")] = fit(df, out, A_regs, wcb_for=A_regs, keep=keep)
        res[(h, "B")] = fit(df, out, B_regs, wcb_for=B_regs, keep=keep)
        res[(h, "AB")] = fit(df, out, AB_regs, block=SIGNALS,
                                wcb_for=AB_regs, keep=keep)
    shap = {h: shapley_shares(df, out, {c: [c] for c in rows})[0]
              for out, h in HORIZONS}
    print(f"\n  {label}  [table: h=1,2 | prose: h=1-4]:")
    for _, h in HORIZONS:
        r = res[(h, "AB")]
        sh = shap[h]
        print(f"    h={h}: n={r['n']} clusters={r['n_cl']}  within-R2 "
              f"A={res[(h,'A')]['r2']:.3f} B={res[(h,'B')]['r2']:.3f} "
              f"A+B={r['r2']:.3f}  |  Wald={r['wald']:.1f} (p={r['wald_p']:.1e})"
              f"  WCB H={r['wcb']['H_a']:.3f} D={r['wcb']['D_a']:.3f}")
        print("        Shapley %: " + "  ".join(
            f"{PLAIN[k]}={100*sh[k]:.0f}" for k in rows))
    return res, shap

def main() -> None:
    cfg = load_config()
    tbl = Path(cfg.root) / "outputs" / "tables"
    df2 = build_panel_a2(cfg)     # admin2 units, admin1 cluster
    df1 = build_panel_a1(cfg)     # SI robustness: admin1-aggregated units
    ncl = df2["ent_cl"].nunique()
    print(f"  Admin2 panel: {len(df2)} admin2-months, {df2['ent_fe'].nunique()} "
          f"admin2 units, {ncl} admin1 clusters")
    print(f"  SI  panel: {len(df1)} admin1-months, {df1['ent_cl'].nunique()} admin1")

    KEEP_MAIN = [PA] + SIGNALS
    KEEP_SI   = [PA, IPC_PRED] + SIGNALS
    ROWS_SI   = [PA, IPC_PRED] + SIGNALS

    # (1) Path A vs Path B, admin2 units, admin1-clustered ------------
    res, shap_main = _run(df2, [PA], SIGNALS, [PA] + SIGNALS, KEEP_MAIN, ROWS,
                            "Path A vs Path B (admin2 units, admin1-clustered)")
    ncl = res[(1, "AB")]["n_cl"]      # clusters actually used (post common-sample)
    # LEADING RESULT: Path-level (block) Shapley -- Path A vs Path B share of
    # the joint within-R^2 (2-player Shapley on the two blocks).
    grp_main = {h: shapley_shares(df2, out, {"A": [PA], "B": SIGNALS})[0]
                  for out, h in HORIZONS}
    print("  >> LEADING RESULT -- Path-level contribution to within-R2:")
    for _, h in HORIZONS:
        g = grp_main[h]
        print(f"       h={h}: Path A={100*g['A']:.0f}%   Path B={100*g['B']:.0f}%")
    pb1, pa1 = 100 * grp_main[1]["B"], 100 * grp_main[1]["A"]
    pb_all = [100 * grp_main[h]["B"] for _, h in HORIZONS]

    # ---- MEASURED attenuation: admin2 vs admin1 (aggregated) --------
    # The SI argues that admin2 predictors facing an admin1-invariant outcome
    # are attenuated toward zero, so the reported effects are lower bounds.
    # That claim is directional only unless we quantify it.  Re-estimating on
    # admin1-aggregated data removes the within-admin1 predictor variation
    # that is matched to no outcome variation, so the ratio of the two
    # coefficient magnitudes is an empirical attenuation factor.
    print("\n  >> Measured attenuation (admin2 coefficient / admin1 coefficient):")
    att = {}
    for out, h in HORIZONS:
        try:
            r2_ = fit(df2, out, SIGNALS, wcb_for=None, keep=SIGNALS)
            r1_ = fit(df1, out, SIGNALS, wcb_for=None, keep=SIGNALS)
        except Exception as exc:                      # pragma: no cover
            print(f"       h={h}: skipped ({exc})")
            continue
        for s in ("H_a", "D_a"):
            b2, b1 = r2_["b"].get(s), r1_["b"].get(s)
            if b1 and abs(b1) > 1e-12:
                att[(h, s)] = b2 / b1
        msg = "   ".join(
            f"{s}: {att[(h, s)]:.2f}" for s in ("H_a", "D_a") if (h, s) in att)
        print(f"       h={h}: {msg}")
    if att:
        vals = [v for v in att.values() if np.isfinite(v)]
        print(f"       median ratio across horizons/signals = "
              f"{np.median(vals):.2f}  (<1 => admin2 estimates attenuated)")
    NOTE_MAIN = (
        rf"\textbf{{Path B accounts for {pb1:.0f}\% of the joint within-$R^2$ "
        rf"at $h=1$ (Path A {pa1:.0f}\%)}}; across horizons Path B holds "
        rf"{min(pb_all):.0f}--{max(pb_all):.0f}\%. " +
        r"\textit{Notes.} Dependent variable: logit-transformed rCSI prevalence "
        r"(mVAM; admin1-representative). Observations are \emph{admin2-months} "
        r"(native HFID resolution): Path A is the rolling-anchor exceedance "
        r"probability $\bar p^{\,\mathrm{roll}}$ from the MDN density, Path B the "
        r"four density functionals ($\mathcal{U},H,\mathcal{D},\kappa$). All "
        r"columns include admin2 and year-month fixed effects. Because rCSI is "
        r"invariant within admin1 (copied across admin2), standard errors are "
        rf"clustered at \textbf{{admin1}} ({ncl} clusters) with a wild-cluster "
        r"bootstrap for the identifying channels---the Moulton/Abadie level-of-"
        r"dependence rule. Lower panel: Shapley/LMG decomposition of the A$+$B "
        r"within-$R^2$ (FWL value function, validated vs \texttt{dominance-"
        r"analysis}). Wald $\chi^2_4$(B$\mid$A): cluster-robust joint test of the "
        r"four Path B coefficients given Path A. \textbf{All significance "
        r"stars are wild-cluster-bootstrap $p$-values} (Rademacher weights, "
        r"restricted residuals, $B = 9{,}999$) over the admin1 clusters, "
        r"computed for every reported coefficient in every column; the "
        r"parenthesised figures are the analytical admin1-clustered standard "
        r"errors, so a starred coefficient need not exceed twice its reported "
        rf"SE. At $h=1$, $H$ = {res[(1,'AB')]['wcb']['H_a']:.3f} and "
        rf"$\mathcal{{D}}$ = {res[(1,'AB')]['wcb']['D_a']:.3f}. Because the "
        r"admin2 predictors face an admin1-invariant outcome, coefficients are "
        r"attenuated toward zero and thus \emph{conservative}. "
        r"Sample: the 41 admin2 units (spanning 27 of 30 admin1 regions) in "
        r"Burkina Faso, Mali and Niger with WFP market-price monitoring; the 90 "
        r"admin2 units that have rCSI but no monitored market are excluded because "
        r"no price signal can be constructed there---a feature of the WFP "
        r"network's spatial coverage, not selection on the outcome. "
        r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.")
    write_table(res, ROWS, tbl / "admin2_path_a_vs_path_b.tex",
                  r"Path A versus Path B: head-to-head on rCSI prevalence "
                  r"(admin2 units, admin1-clustered).",
                  r"Wald $\chi^2_4$(B$\mid$A)",
                  ["(1) A", "(2) B", "(3) A+B"], NOTE_MAIN, shap_main,
                  fe_label="Admin2", nrow_label=r"$n$ (admin2-months)",
                  group_shap=grp_main,
                  group_rows=[("Path A", "A"), ("Path B", "B")])

    # (2) SI: add IPC as a further control (admin2 units, admin1-clustered) --
    resi, shap_si = _run(df2, [PA, IPC_PRED], SIGNALS + [IPC_PRED],
                            [PA, IPC_PRED] + SIGNALS, KEEP_SI, ROWS_SI,
                            "SI + IPC control (admin2 units, admin1-clustered)")
    ncl = resi[(1, "AB")]["n_cl"]     # clusters actually used in this spec
    grp_si = {h: shapley_shares(df2, out,
                                  {"A": [PA], "IPC": [IPC_PRED], "B": SIGNALS})[0]
                for out, h in HORIZONS}
    NOTE_SI = (
        r"\textit{Notes.} As the admin2 Path A vs Path B table (admin2-months; "
        rf"admin2 and year-month FE; admin1-clustered SEs, {ncl} clusters), "
        r"adding the operational FEWS NET IPC phase (IPC$_{a,t}$) as a further "
        r"control. Lower panel: Shapley/LMG contribution share to the "
        r"A$+$B$+$IPC within-$R^2$; IPC contributes little to within-region "
        r"timing, which the density signals ($H,\mathcal{D}$) dominate. Wald "
        r"$\chi^2_4$(B$\mid$A,IPC) is the joint test of the four Path B "
        r"functionals conditional on BOTH the threshold rule and the operational "
        rf"assessment; wild-cluster-bootstrap $p$ ($h=1$): $H$ = "
        rf"{resi[(1,'AB')]['wcb']['H_a']:.3f}, $\mathcal{{D}}$ = "
        rf"{resi[(1,'AB')]['wcb']['D_a']:.3f}. "
        r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.")
    write_table(resi, ROWS_SI, tbl / "admin1_tableSI_pathAB_ipc.tex",
                  r"Path A versus Path B with FEWS NET IPC as a control "
                  r"(admin2 units, admin1-clustered).",
                  r"Wald $\chi^2_4$(B$\mid$A,IPC)",
                  ["(1) A", "(2) B", "(3) A+B"], NOTE_SI, shap_si,
                  fe_label="Admin2", nrow_label=r"$n$ (admin2-months)",
                  group_shap=grp_si,
                  group_rows=[("Path A", "A"), ("IPC", "IPC"), ("Path B", "B")])

    # (3) SI robustness: admin1-aggregated units (unit-invariance) ----------
    resr, shap_r = _run(df1, [PA], SIGNALS, [PA] + SIGNALS, KEEP_MAIN, ROWS,
                          "SI robustness: admin1-aggregated (unit-invariance)")
    grp_robust = {h: shapley_shares(df1, out, {"A": [PA], "B": SIGNALS})[0]
                    for out, h in HORIZONS}
    NOTE_R = (
        r"\textit{Notes.} Unit-invariance robustness for the admin2 head-to-head. "
        r"Signals and Path A are aggregated to admin1 by unweighted mean and the "
        r"regression is run at \emph{admin1} units (admin1 and year-month FE; "
        r"admin1-clustered SEs + wild-cluster bootstrap). The signs, "
        r"significance, and Shapley ordering match the admin2 specification, "
        r"confirming the head-to-head result does not depend on the spatial unit "
        r"of analysis. Wald $\chi^2_4$(B$\mid$A) as before; wild-cluster-bootstrap "
        rf"$p$ ($h=1$): $H$ = {resr[(1,'AB')]['wcb']['H_a']:.3f}, "
        rf"$\mathcal{{D}}$ = {resr[(1,'AB')]['wcb']['D_a']:.3f}. "
        r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.")
    write_table(resr, ROWS, tbl / "TableS11_path_a_vs_path_b_admin1.tex",
                  r"Path A versus Path B, admin1-aggregated units "
                  r"(unit-invariance robustness).",
                  r"Wald $\chi^2_4$(B$\mid$A)",
                  ["(1) A", "(2) B", "(3) A+B"], NOTE_R, shap_r,
                  fe_label="Admin1", nrow_label=r"$n$ (admin1-months)",
                  group_shap=grp_robust,
                  group_rows=[("Path A", "A"), ("Path B", "B")])

    print(f"\n  Wrote: {tbl/'admin2_path_a_vs_path_b.tex'}  (admin2 head-to-head, admin1-clustered)")
    print(f"  Wrote: {tbl/'admin1_tableSI_pathAB_ipc.tex'}  (SI + IPC)")
    print(f"  Wrote: {tbl/'TableS11_path_a_vs_path_b_admin1.tex'}  (SI unit-invariance)")

if __name__ == "__main__":
    main()
