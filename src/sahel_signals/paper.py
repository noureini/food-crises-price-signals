"""Map between the paper's exhibits, the scripts that make them, and their files.

This module is the single source of truth used by ``reproduce.py`` to run the
pipeline in order and to verify the exhibits against ``reference/``.  Every
exhibit file is named after its number in the paper (``Fig1_*``, ``TableS7_*``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Pipeline steps, in execution order.  Paths are relative to the repo root.
# ---------------------------------------------------------------------------
DATA_STEPS = [
    "scripts/data/01_build_panel.py",
    "scripts/data/02_engineer_features.py",
    "scripts/data/03_split_data.py",
    "scripts/data/04_build_extended_test.py",
]

# Optional: retrain the main MDN from the shipped hyperparameters.  The trained
# model used in the paper ships in models/mdn_h1/.
MODEL_STEPS = [
    "scripts/model/train_mdn.py --horizon 1 --skip-hpo --out-dir models_retrained",
]

ANALYSIS_STEPS = [
    # Market level: data, density forecasts and signals (Figs. 1-4, SI S1-S17)
    "scripts/analysis/01_fig_s1_market_network.py",
    "scripts/analysis/02_fig_s2_price_memory.py",
    "scripts/analysis/03_fig_s3_target_distribution.py",
    "scripts/analysis/04_fig_s4_nonstationarity.py",
    "scripts/analysis/05_table_s4_feature_descriptives.py",
    "scripts/analysis/06_fig2_density_benchmark.py",
    "scripts/analysis/07_density_signals.py",
    "scripts/analysis/08_crisis_heterogeneity.py",
    "scripts/analysis/09_fig1_threshold_misses.py",
    "scripts/analysis/10_fig3_crisis_signatures.py",
    "scripts/analysis/11_fig4_market_regimes.py",
    "scripts/analysis/12_fig_s8_regime_heatmap.py",
    "scripts/analysis/13_fig_s7_feature_signal_regressions.py",
    "scripts/analysis/14_path_a_exceedance.py",
    "scripts/analysis/15_table1_path_a_vs_path_b.py",
    "scripts/analysis/16_table2_signal_regressions.py",
    "scripts/analysis/17_table3_knightian.py",
    "scripts/analysis/18_table_s8_path_a_null.py",
    "scripts/analysis/19_table_s12_rolling_vs_density.py",
    "scripts/analysis/20_table_s14_regime_persistence.py",
    "scripts/analysis/21_fig_s6_regime_economic_persistence.py",
    "scripts/analysis/22_si_tables.py",
    # Administrative geography, coverage and crisis typology (Box 1, SI S18, S27)
    "scripts/analysis/24_coverage_and_balance.py",
    "scripts/analysis/25_crisis_typology.py",
    # Region-level household design (Tables 1-3, SI S19-S21, S25-S26)
    "scripts/analysis/26_region_household_regressions.py",
    "scripts/analysis/27_region_exposure_heterogeneity.py",
    "scripts/analysis/28_realtime_forecast_comparison.py",
    "scripts/analysis/29_region_regimes.py",
    "scripts/analysis/30_cadre_harmonise_control.py",
    "scripts/analysis/31_where_versus_when.py",
]

# Comparison density models (SI S22-S24).  They need the trained comparison
# networks in models/comparison/ (shipped; to retrain them on CPU:
# scripts/model/train_comparison_models.sh).
COMPARISON_ENV = {"COMPARISON_MODELS_ROOT": "models/comparison"}
COMPARISON_MODEL_DIR = "models/comparison"
# One step per model; the steps are independent, so `reproduce.py --jobs N`
# runs N of them at once (longest first).
COMPARISON_STEPS = [
    *(f"scripts/analysis/32_comparison_model_scores.py {m}"
      for m in ("paper", "K1", "nn0", "nn1", "hav3", "cty3", "tt3", "ttc3",
                "o2011", "o2014", "o2017", "arimax_het")),
    "scripts/analysis/33_comparison_model_regressions.py",
    "scripts/analysis/34_spatial_holdout.py",
]

# LaTeX tables written from the outputs above (run last).
TABLE_STEPS = [
    "scripts/analysis/35_tables_coverage_typology_models.py",
    "scripts/analysis/36_tables_region_design.py",
]


@dataclass(frozen=True)
class Exhibit:
    """One figure or table of the paper / SI."""

    label: str          # e.g. "Fig. 1", "Table S7"
    title: str
    script: str         # producing script (under scripts/analysis/)
    source: str         # file written by the script (under outputs/)
    data: tuple[str, ...] = field(default_factory=tuple)  # CSVs behind a figure
    needs_comparison_models: bool = False


FIGURES = [
    # -- main text ---------------------------------------------------------
    Exhibit("Fig. 1", "Return distributions during crisis core windows versus non-crisis baseline",
            "09_fig1_threshold_misses.py", "figures/Fig1_crisis_return_distributions",
            ("tables/threshold_miss_detection.csv", "tables/crisis_distributional_signatures.csv")),
    Exhibit("Fig. 2", "Density forecast quality: MDN versus simpler benchmarks",
            "06_fig2_density_benchmark.py", "figures/Fig2_density_benchmark",
            ("tables/density_benchmark_table2.csv", "tables/density_benchmark_table2a.csv")),
    Exhibit("Fig. 3", "Crisis signatures across the five documented Sahel crises",
            "10_fig3_crisis_signatures.py", "figures/Fig3_crisis_signatures",
            ("tables/crisis_signatures.csv",)),
    Exhibit("Fig. 4", "Four-quadrant regime taxonomy",
            "11_fig4_market_regimes.py", "figures/Fig4_regime_taxonomy",
            ("tables/market_regime_summary.csv", "tables/market_regime_transitions.csv",
             "tables/market_regime_mean_reversion.csv", "tables/market_regime_shock_response.csv")),
    # -- SI ----------------------------------------------------------------
    Exhibit("Fig. S1", "Spatial network of the 57 millet markets",
            "01_fig_s1_market_network.py", "figures/FigS1_market_network",
            ("tables/market_nearest_neighbors.csv",)),
    Exhibit("Fig. S2", "Memory structure of millet log-returns",
            "02_fig_s2_price_memory.py", "figures/FigS2_price_memory",
            ("tables/price_memory_acf_pacf.csv",)),
    Exhibit("Fig. S3", "Target distribution diagnostics",
            "03_fig_s3_target_distribution.py", "figures/FigS3_target_distribution",
            ("tables/target_distribution_stats.csv",)),
    Exhibit("Fig. S4", "Variance breaks and distributional shifts",
            "04_fig_s4_nonstationarity.py", "figures/FigS4_nonstationarity",
            ("tables/nonstationarity_diagnostic.csv", "tables/crisis_break_alignment.csv")),
    Exhibit("Fig. S6", "Economic persistence of the regimes",
            "21_fig_s6_regime_economic_persistence.py", "figures/FigS6_regime_economic_persistence",
            ("tables/FigS6_regime_economic_persistence.tex",)),
    Exhibit("Fig. S7", "Which MDN inputs drive which density signal?",
            "13_fig_s7_feature_signal_regressions.py", "figures/FigS7_feature_signal_regressions",
            ("tables/feature_signal_regressions.csv",)),
    Exhibit("Fig. S8", "Market-level regime classification by country, 2020-2025",
            "12_fig_s8_regime_heatmap.py", "figures/FigS8_regime_heatmap",
            ("tables/regime_taxonomy_market_panel.csv",)),
    Exhibit("Fig. S9", "Applying the crisis-type definitions",
            "25_crisis_typology.py", "figures/FigS9_crisis_type_definitions"),
    Exhibit("Fig. S10", "Crisis types by country and how long crises evolve",
            "25_crisis_typology.py", "figures/FigS10_crisis_types_by_country",
            ("intermediate/typology_phases.csv",)),
]

TABLES = [
    # -- main text ---------------------------------------------------------
    Exhibit("Box 1", "Three types of food-price crisis (episodes column)",
            "25_crisis_typology.py", "intermediate/typology_crisis_types.csv"),
    Exhibit("Table 1", "Path A versus Path B at the region-month level",
            "36_tables_region_design.py", "tables/Table1_path_a_vs_path_b.tex"),
    Exhibit("Table 2A", "Univariate associations with multiple-testing adjustment",
            "36_tables_region_design.py", "tables/Table2A_univariate_associations.tex"),
    Exhibit("Table 2B", "Combined anticipated-pressure composite",
            "36_tables_region_design.py", "tables/Table2B_anticipated_pressure_composite.tex"),
    Exhibit("Table 3", "Exposure heterogeneity: entropy and regime distance",
            "36_tables_region_design.py", "tables/Table3_exposure_heterogeneity.tex"),
    # -- SI ----------------------------------------------------------------
    Exhibit("Table S1", "Variance breaks do not track the documented crisis chronology",
            "04_fig_s4_nonstationarity.py", "tables/TableS1_crisis_break_alignment.tex"),
    Exhibit("Table S2", "The return distribution differs across epochs",
            "22_si_tables.py", "tables/TableS2_epoch_tests.tex"),
    Exhibit("Table S3", "MDN architecture and training specification",
            "22_si_tables.py", "tables/TableS3_mdn_specification.tex"),
    Exhibit("Table S4", "Descriptive statistics for the 33 MDN input features",
            "05_table_s4_feature_descriptives.py", "tables/TableS4_feature_descriptives.tex"),
    Exhibit("Table S5", "Density forecast quality by country and model",
            "06_fig2_density_benchmark.py", "tables/TableS5_density_forecast_quality.tex"),
    Exhibit("Table S6", "PIT uniformity tests by country and model",
            "06_fig2_density_benchmark.py", "tables/TableS6_pit_uniformity_tests.tex"),
    Exhibit("Table S7", "Joint four-signal regression",
            "16_table2_signal_regressions.py", "tables/TableS7_joint_four_signal_regression.tex"),
    Exhibit("Table S8", "Path A null: robustness to threshold definition",
            "18_table_s8_path_a_null.py", "tables/TableS8_path_a_null_robustness.tex"),
    Exhibit("Table S9", "Path A intrinsic forecasting skill",
            "22_si_tables.py", "tables/TableS9_path_a_intrinsic_skill.tex"),
    Exhibit("Table S10", "Joint four-signal regression with FEWS NET IPC as a control",
            "16_table2_signal_regressions.py", "tables/TableS10_joint_regression_ipc_control.tex"),
    Exhibit("Table S11", "Path A versus Path B at admin1 units",
            "15_table1_path_a_vs_path_b.py", "tables/TableS11_path_a_vs_path_b_admin1.tex"),
    Exhibit("Table S12", "Density signals vs. rolling statistics",
            "19_table_s12_rolling_vs_density.py", "tables/TableS12_rolling_vs_density.tex"),
    Exhibit("Table S13", "Exposure heterogeneity: matched-exposure 2x2 with placebos",
            "17_table3_knightian.py", "tables/TableS13_matched_exposure.tex"),
    Exhibit("Table S14", "Regime persistence diagnostics",
            "20_table_s14_regime_persistence.py", "tables/TableS14_regime_persistence.tex"),
    Exhibit("Table S15", "Administrative units: HFID universe and estimation sample",
            "35_tables_coverage_typology_models.py", "tables/TableS15_admin_geography.tex"),
    Exhibit("Table S16", "Included versus excluded admin2 units",
            "35_tables_coverage_typology_models.py", "tables/TableS16_included_vs_excluded.tex"),
    Exhibit("Table S17", "Path A versus Path B at h = 3, 4, region level",
            "36_tables_region_design.py", "tables/TableS17_path_a_vs_path_b_h34.tex"),
    Exhibit("Table S18", "One signal at a time under three aggregation rules",
            "36_tables_region_design.py", "tables/TableS18_aggregation_rules.tex"),
    Exhibit("Table S19", "Reliability of a region-month mean of n market signals",
            "36_tables_region_design.py", "tables/TableS19_region_reliability.tex"),
    Exhibit("Table S20", "One signal at a time, mean, maximum and minimum rCSI (48 tests)",
            "36_tables_region_design.py", "tables/TableS20_family48.tex"),
    Exhibit("Table S21", "Joint model with country- and region-specific seasonal patterns",
            "36_tables_region_design.py", "tables/TableS21_seasonal_patterns.tex"),
    Exhibit("Table S22", "Exposure heterogeneity at region level: matched exposures and placebos",
            "36_tables_region_design.py", "tables/TableS22_region_exposure_placebo.tex"),
    Exhibit("Table S23", "Density scores of the main, simpler and market-connection models",
            "35_tables_coverage_typology_models.py", "tables/TableS23_density_scores_models.tex",
            needs_comparison_models=True),
    Exhibit("Table S24", "Entropy H and household coping across density models",
            "36_tables_region_design.py", "tables/TableS24_entropy_across_models.tex",
            needs_comparison_models=True),
    Exhibit("Table S25", "Regime distance D and household coping across density models",
            "36_tables_region_design.py", "tables/TableS25_regime_distance_across_models.tex",
            needs_comparison_models=True),
    Exhibit("Table S26", "Uncertainty U and household coping across density models",
            "36_tables_region_design.py", "tables/TableS26_upside_across_models.tex",
            needs_comparison_models=True),
    Exhibit("Table S27", "Agreement of regime classifications with the main model",
            "35_tables_coverage_typology_models.py", "tables/TableS27_regime_agreement.tex",
            needs_comparison_models=True),
    Exhibit("Table S28", "Rolling-origin density evaluation",
            "35_tables_coverage_typology_models.py", "tables/TableS28_rolling_origins.tex",
            needs_comparison_models=True),
    Exhibit("Fig. 3 (out-of-sample)", "Crisis signatures from the rolling-origin models (2010-12, 2017-18)",
            "35_tables_coverage_typology_models.py", "intermediate/oos_crisis_signatures.csv",
            needs_comparison_models=True),
    Exhibit("Table S29", "Spatial holdout: density scores on held-out markets",
            "35_tables_coverage_typology_models.py", "tables/TableS29_spatial_holdout.tex",
            needs_comparison_models=True),
    Exhibit("Table S30", "Spatial holdout by distance to the nearest training market",
            "35_tables_coverage_typology_models.py", "tables/TableS30_spatial_holdout_distance.tex",
            needs_comparison_models=True),
    Exhibit("Table S31", "Where versus when: the real-time CH and entropy",
            "36_tables_region_design.py", "tables/TableS31_where_versus_when.tex"),
    Exhibit("Table S32", "Entropy and the real-time CH",
            "36_tables_region_design.py", "tables/TableS32_entropy_and_cadre_harmonise.tex"),
    Exhibit("Table S33", "Real-time forecasts of regional coping, December 2021-December 2023",
            "36_tables_region_design.py", "tables/TableS33_realtime_forecasts.tex"),
    Exhibit("Table S34", "Regimes of the region-pooled forecast and household coping",
            "36_tables_region_design.py", "tables/TableS34_region_regimes.tex"),
    Exhibit("Table S35", "Crisis types, pooled and by country",
            "25_crisis_typology.py", "tables/TableS35_crisis_types.tex"),
]

# Fig. S5 is a conceptual TikZ diagram (no data); its LaTeX source ships in
# docs/FigS5_density_signals_schematic.tex.
