"""
22_si_tables.py -- SI Tables S2, S3 and S9.

Renders three small SI tables from artefacts written by earlier steps:

* Table S2 (epoch-wise distribution tests) from
  ``outputs/tables/nonstationarity_diagnostic.csv`` (step 04).
* Table S3 (MDN architecture and training specification) from the shipped
  hyperparameters ``models/mdn_h1/best_hparams.json``.
* Table S9 (Path A intrinsic forecasting skill) from
  ``outputs/tables/path_a_rolling_anchor_calibration.csv`` (step 14).

Outputs (``outputs/tables/``):
    TableS2_epoch_tests.tex, TableS2_epoch_tests.csv
    TableS3_mdn_specification.tex
    TableS9_path_a_intrinsic_skill.tex

Usage
-----
    python scripts/analysis/22_si_tables.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sahel_signals.config import load_config

EPOCHS = ["2003-2010", "2011-2016", "2017-2019", "2020-2022", "2023-2025"]
COUNTRY_LABEL = {"Burkina": "Burkina Faso", "Mali": "Mali", "Niger": "Niger",
                 "Pooled": "Pooled"}


def table_s2_epoch_tests(tables) -> None:
    """Pairwise epoch comparisons (KS / Cramer-von Mises) and moment shifts."""
    d = pd.read_csv(tables / "nonstationarity_diagnostic.csv")
    rows = []
    for country, g in d.groupby("country", sort=False):
        adjacent = g[[EPOCHS.index(b) - EPOCHS.index(a) == 1
                      for a, b in zip(g["epoch_a"], g["epoch_b"])]]
        rows.append({
            "country": COUNTRY_LABEL.get(country, country),
            "n_pairs": len(g),
            "ks_reject": int((g["ks_p"] < 0.05).sum()),
            "cvm_reject": int((g["cvm_p"] < 0.05).sum()),
            "max_abs_dxkurt_any_pair": float(g["d_xkurt"].abs().max()),
            "max_abs_dxkurt_adjacent": float(adjacent["d_xkurt"].abs().max()),
            "adjacent_skew_sign_reversals": int(
                (np.sign(adjacent["skew_a"]) != np.sign(adjacent["skew_b"])).sum()),
            "n_adjacent": len(adjacent),
        })
    out = pd.DataFrame(rows)
    out.to_csv(tables / "TableS2_epoch_tests.csv", index=False)

    lines = [
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r" & Pairs rejecting equality & \multicolumn{2}{c}{Largest $|\Delta$ excess kurtosis$|$}"
        r" & Adjacent skewness \\",
        r"\cmidrule(lr){3-4}",
        r" & ($p<0.05$) & any two epochs & adjacent epochs & sign reversals \\",
        r"\midrule",
    ]
    for r in out.itertuples():
        lines.append(
            f"{r.country} & {r.ks_reject} of {r.n_pairs} & "
            f"{r.max_abs_dxkurt_any_pair:.2f} & {r.max_abs_dxkurt_adjacent:.2f} & "
            f"{r.adjacent_skew_sign_reversals} of {r.n_adjacent} \\\\")
    lines += [
        r"\midrule",
        rf"\multicolumn{{5}}{{@{{}}l}}{{Total: {out.ks_reject.sum()} of {out.n_pairs.sum()} "
        r"pairwise comparisons reject equality (Kolmogorov--Smirnov, $p<0.05$); "
        rf"Cram\'er--von Mises: {out.cvm_reject.sum()} of {out.n_pairs.sum()}.}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (tables / "TableS2_epoch_tests.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_s3_mdn_specification(cfg, tables) -> None:
    """Architecture and training specification of the shipped MDN."""
    with open(cfg.paths.models / "mdn_h1" / "best_hparams.json", encoding="utf-8") as f:
        hp = json.load(f)
    n_hidden, neurons = int(hp["n_hidden"]), int(hp["neurons"])
    dropout, K = float(hp["dropout"]), int(hp["n_components"])
    l2_v1, l2_v2 = float(hp["l2_reg_v1"]), float(hp["l2_reg_v2"])
    lr, kde_b, batch = float(hp["learning_rate"]), float(hp["kde_b"]), int(hp["batch_size"])

    lines = [
        r"\begin{tabular}{@{}p{0.32\linewidth} p{0.20\linewidth} p{0.42\linewidth}@{}}",
        r"\toprule",
        r"\textbf{Component} & \textbf{Value} & \textbf{Notes} \\",
        r"\midrule",
        r"\multicolumn{3}{@{}l}{\textit{Architecture}} \\",
        r"Input dimension & 33 & Feature vector $\mathbf{x}_{m,t-1}$ "
        r"(Table~\ref{tab:descstats33}) \\",
        rf"Hidden layers & {n_hidden} & Fully connected, identical width \\",
        rf"Neurons per layer & {neurons} & \\",
        r"Hidden activation & ReLU & \\",
        rf"Dropout rate & {dropout:.3f} & Between each hidden layer \\",
        r"Mixture kernel & Laplace & Selected on mean-excess diagnostic \\",
        rf"Components ($K$) & {K} & \\",
        rf"Output dimension & $3K = {3 * K}$ & $(\alpha_k, \mu_k, b_k)_{{k=1}}^{{K}}$ \\",
        r"$\alpha$-head activation & Softmax & Weights sum to one \\",
        r"$\mu$-head activation & Identity & Component locations \\",
        r"$b$-head activation & $1+\mathrm{ELU}(\cdot)$ & Strictly positive scales \\",
        rf"$L_2$ penalty, trunk & ${l2_v1:.2e}$ &  Hidden Dense kernels \\",
        rf"$L_2$ penalty, $\mu/b$ heads & ${l2_v2:.2e}$ & $\alpha$-head unregularised \\",
        r"\midrule",
        r"\multicolumn{3}{@{}l}{\textit{Training objective}} \\",
        r"Loss & QRT-recalibrated NLL & NLL $+$ logistic-KDE PIT penalty \\",
        rf"KDE bandwidth $b_{{\mathrm{{kde}}}}$ & {kde_b:.3f} & "
        r"Smoothed empirical CDF on batch PITs \\",
        r"PIT reflection & Yes & At $u=0$ and $u=1$ \\",
        r"\midrule",
        r"\multicolumn{3}{@{}l}{\textit{Optimisation}} \\",
        r"Optimiser & Adam & \\",
        rf"Learning rate & ${lr:.2e}$ & \\",
        rf"Batch size & {batch} & Shuffle off (panel-aware) \\",
        r"HPO epochs (max) & 150 & EarlyStopping patience 15 \\",
        r"Final retrain & up to 600 epochs & Halt at HPO winner's train NLL \\",
        r"\midrule",
        r"\multicolumn{3}{@{}l}{\textit{Hyperparameter optimisation}} \\",
        r"Algorithm & TPE (Optuna) & Bayesian \\",
        r"Trials & 100 & Winner: Trial 94 \\",
        r"Selection rule & NLL--MMD frontier & MMD on validation PITs as auxiliary \\",
        r"Training split & 2003-04--2017-01 & \\",
        r"Validation split & 2017-02--2019-12 & \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (tables / "TableS3_mdn_specification.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_s9_path_a_skill(tables) -> None:
    """Brier / BSS / AUC / Cox slope of the 12-month rolling-anchor exceedance."""
    df = pd.read_csv(tables / "path_a_rolling_anchor_calibration.csv")
    sub = (df[(df["W_months"] == 12) & df["q"].isin([0.90, 0.95, 0.99])]
           .sort_values("q").reset_index(drop=True))
    if len(sub) != 3:
        raise RuntimeError(f"expected 3 quantile rows for W=12, got {len(sub)}")
    lines = [
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Cutoff $\tau$ & $n$ & Base rate & Brier & BSS & AUC-ROC & Cox slope \\",
        r"\midrule",
    ]
    for _, r in sub.iterrows():
        lines.append(
            f"$q_{{{r['q']:.2f}}}$ & {int(r['n'])} & {r['base_rate']:.3f} & "
            f"{r['Brier']:.3f} & {r['Brier_skill_score']:.3f} & {r['AUC']:.3f} & "
            f"{r['cox_slope']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tables / "TableS9_path_a_intrinsic_skill.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = load_config()
    tables = cfg.paths.outputs.tables
    tables.mkdir(parents=True, exist_ok=True)
    table_s2_epoch_tests(tables)
    table_s3_mdn_specification(cfg, tables)
    table_s9_path_a_skill(tables)
    print("Wrote TableS2_epoch_tests.tex, TableS3_mdn_specification.tex, TableS9_path_a_intrinsic_skill.tex")


if __name__ == "__main__":
    main()
