# Predicting Food Crises Using Price Signals — replication package

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24748525.svg)](https://doi.org/10.5281/zenodo.24748525)

Code, data and trained models for

> Sayouti, N. S., Kakpo, A. T., Mensah, E., and Dey Amin, M. (2026).
> Predicting Food Crises Using Price Signals: A Machine Learning Application in the
> Sahel Region of West Africa. *Proceedings of the National Academy of Sciences*.

One command rebuilds the data, runs every analysis and compares each regenerated
figure and table with the version in the paper:

```bash
uv sync --frozen
uv run python reproduce.py --jobs 8    # --jobs N: N comparison models at once (1 core, ~1 GB each)
```

Archived on Zenodo: [doi:10.5281/zenodo.24748525](https://doi.org/10.5281/zenodo.24748525) (resolves to the latest version; each version also has its own DOI).
Licence: code MIT; author-built data
CC BY 4.0; third-party data under their providers' licences (see
[`data/README.md`](data/README.md)).

## Overview

The package builds a monthly panel of retail millet prices for 57 markets in
Burkina Faso, Mali and Niger (April 2003 – June 2025). A Laplace mixture density
network (MDN) forecasts the full distribution of next month's price change. Four
signals are computed from each forecast distribution: expected upside U,
predictive entropy H, regime distance D and crisis tilt κ. The package then

1. evaluates the density forecasts against ARIMAX benchmarks (Fig. 2, SI S7);
2. characterises the five documented Sahel crises from the observed price
   distributions (Fig. 1, Box 1, SI S27) and from the forecast signals (Fig. 3);
3. relates the signals and the threshold-crossing probability (Path A) to
   crisis-level household coping (rCSI, HFID) at the region-month level
   (Tables 1–3, SI S19–S21, S25–S26), with admin2-level checks (SI S8–S13);
4. classifies markets into four regimes (Fig. 4, SI S14–S17, S26);
5. compares the main model with simpler density models, alternative
   market-connection inputs, rolling forecast origins and a spatial holdout
   (SI S22–S24).

## Data availability and provenance

All data are public. Every file the analysis reads ships in `data/` (about 150 MB),
**except the raw ACLED conflict files**: ACLED's terms of use restrict their
redistribution, so the package ships only the aggregates the analysis uses, plus the
command that downloads the raw files and rebuilds the aggregates. Sources, retrieval
dates, licences and citations are listed in [`data/README.md`](data/README.md);
every column is described in [`data/CODEBOOK.md`](data/CODEBOOK.md) and, in
machine-readable form, in [`data/datapackage.json`](data/datapackage.json).

| Data | Provider | Licence | In package |
|---|---|---|---|
| Retail millet and other cereal prices | WFP, via HDX | CC BY-IGO | yes |
| Household coping (rCSI), FCS, IPC phase | HFID (Machefer et al. 2025), via HDX | CC BY 4.0 | yes |
| Cadre Harmonisé classifications | CILSS / RPCA, via HDX | as published on HDX | yes |
| Conflict events and fatalities | ACLED, via HDX HAPI | ACLED Terms of Use | aggregates only |
| CHIRPS, MODIS NDVI, FLDAS, NASADEM, travel time | via Google Earth Engine | provider terms | derived features |
| NASA POWER climate | NASA | public | yes |
| CPI, cereal price index, Brent | FAO, World Bank | CC BY 4.0 | yes |
| Population, cropland, boundaries | WorldPop, ESA WorldCover, OCHA COD-AB, FAO GAUL, Natural Earth | CC BY 4.0 / public domain | derived tables |

The market-level inputs built from Google Earth Engine and other APIs
(`data/interim/`) ship ready to use; the code that rebuilds them is in
`src/sahel_signals/data/` and `scripts/acquire/` (requires accounts and network
access; see [`scripts/acquire/README.md`](scripts/acquire/README.md)).

## Computational requirements

* **Software.** Python 3.10 and [uv](https://docs.astral.sh/uv/) 0.9 or later.
  `uv.lock` pins every package (TensorFlow 2.15.1, NumPy 1.26.4, pandas 2.2.3,
  statsmodels 0.14.6, linearmodels 7.0, …). A `Dockerfile` gives the same
  environment on any platform.
* **Hardware.** CPU only; the paper's results are CPU results. 16 GB of RAM is
  sufficient (each comparison-model step uses about 1 GB). About 3 GB of disk:
  2.3 GB for the Python environment, the rest for the package and outputs.
* **Operating systems.** Linux (x86_64). The full reproduction was run on
  (i) a laptop: AMD Ryzen 5 6600H (6 cores, 12 threads), 15 GB RAM available to Linux,
  Ubuntu 26.04 under WSL2 on Windows 11; and (ii) a clean GitHub Actions runner:
  Ubuntu 24.04, 4 cores, 16 GB RAM. Every table is identical across the two
  machines (`reference/` was produced on the first, the verification run on the
  second). Unit tests also pass on Windows.
* **Runtime.** See the table below; most of the time goes to the Monte Carlo
  evaluation of entropy and regime distance (200,000 draws per forecast).
* **Randomness.** All seeds are fixed (model seed 42; Monte Carlo streams seeded by
  a fixed seed and each row's identity; bootstrap seeds per table).
  `reproduce.py` runs every step in a fresh process with deterministic TensorFlow and
  single-threaded BLAS, so results are identical across runs on the same platform and
  agree to the last printed digit across platforms.

| Stage | Runtime (measured) |
|---|---|
| data | under 1 minute |
| analysis (steps 01–31) | 1 h 42 min (laptop); 1 h 24 min (GitHub runner) |
| comparison (steps 32–34), one step at a time | about 5 h (sum of the 14 steps on the laptop; the longest step takes about 40 min) |
| comparison, each step on its own GitHub runner (`.github/workflows/ci.yml`) | 1 h 01 min for the slowest runner, including steps 07 and 14 |
| tables and verification | under 1 minute |

The analysis steps run one after another (later steps read earlier outputs); the 14
comparison steps are independent of each other; they read the outputs of analysis
steps 07 and 14.

## Instructions

```bash
# 1. Install the pinned environment
uv sync --frozen

# 2. Reproduce everything (data -> analysis -> comparison models -> tables -> verification)
uv run python reproduce.py

# Same, with up to 8 of the 14 independent comparison-model steps (32-34) at once;
# each step uses one CPU core and about 1 GB of RAM. Results do not depend on --jobs.
uv run python reproduce.py --jobs 8

# Single stages
uv run python reproduce.py --stage data
uv run python reproduce.py --stage analysis --from 26     # resume at step 26
uv run python reproduce.py --stage verify                 # compare outputs/ with reference/

# Unit tests
uv sync --frozen --extra dev && uv run pytest
```

With Docker:

```bash
docker build -t food-crises-price-signals .
docker run --rm -v "$PWD/outputs:/app/outputs" food-crises-price-signals
```

Outputs are written to `outputs/figures/` and `outputs/tables/`, named after their
number in the paper (`Fig1_*`, `TableS21_*`, …). Intermediate files are in
`outputs/intermediate/`, step logs in `outputs/logs/`. The verification report
`outputs/verification_report.md` lists every exhibit with its status:
`identical`, `within rounding` (every number within one unit of its last printed
digit) or `within tolerance` (figure data within 1e-4 of the column scale; float32
network inference differs in the last bits across CPUs).

### Trained models

* `models/mdn_h1/` — the main MDN (Laplace mixture, K = 4) used for every result.
  It was selected by a 100-trial Optuna search (TPE, seed 42) on the validation
  period, the knee of the NLL–calibration Pareto front, and refit on training plus
  validation data (SI S4). To retrain it from the shipped hyperparameters:
  `uv run python reproduce.py --retrain`.
* `models/comparison/` — the comparison networks of SI S22–S24, each trained with
  the same protocol: single-component Laplace network, market-connection variants,
  rolling origins and spatial holdout. To retrain them on CPU:
  `bash scripts/model/train_comparison_models.sh <variant>` and
  `bash scripts/model/train_spatial_holdout.sh`.

## Exhibits

Every exhibit, the script that makes it and the file it writes; the same map drives
`reproduce.py` and the verification (`src/sahel_signals/paper.py`).

| Exhibit | Script (`scripts/analysis/`) | Output (`outputs/`) |
|---|---|---|
| Fig. 1 | `09_fig1_threshold_misses.py` | `figures/Fig1_crisis_return_distributions.pdf` |
| Fig. 2 | `06_fig2_density_benchmark.py` | `figures/Fig2_density_benchmark.pdf` |
| Fig. 3 | `10_fig3_crisis_signatures.py` | `figures/Fig3_crisis_signatures.pdf` |
| Fig. 3 text: out-of-sample signatures (2010–12, 2017–18) | `32_comparison_model_scores.py`, `35_…` | `intermediate/oos_crisis_signatures.csv` |
| Fig. 4 | `11_fig4_market_regimes.py` | `figures/Fig4_regime_taxonomy.pdf` |
| Box 1 (episodes) | `25_crisis_typology.py` | `intermediate/typology_crisis_types.csv` |
| Table 1 | `26_…`, `36_tables_region_design.py` | `tables/Table1_path_a_vs_path_b.tex` |
| Table 2 (A, B) | `26_…`, `36_tables_region_design.py` | `tables/Table2A_univariate_associations.tex`, `tables/Table2B_anticipated_pressure_composite.tex` |
| Table 3 | `27_…`, `36_tables_region_design.py` | `tables/Table3_exposure_heterogeneity.tex` |
| Fig. S1 | `01_fig_s1_market_network.py` | `figures/FigS1_market_network.pdf` |
| Fig. S2 | `02_fig_s2_price_memory.py` | `figures/FigS2_price_memory.pdf` |
| Fig. S3 | `03_fig_s3_target_distribution.py` | `figures/FigS3_target_distribution.pdf` |
| Fig. S4, Table S1 | `04_fig_s4_nonstationarity.py` | `figures/FigS4_nonstationarity.pdf`, `tables/TableS1_crisis_break_alignment.tex` |
| Fig. S5 | (schematic) | `docs/FigS5_density_signals_schematic.tex` |
| Fig. S6 | `21_fig_s6_regime_economic_persistence.py` | `figures/FigS6_regime_economic_persistence.pdf` |
| Fig. S7 | `13_fig_s7_feature_signal_regressions.py` | `figures/FigS7_feature_signal_regressions.pdf` |
| Fig. S8 | `12_fig_s8_regime_heatmap.py` | `figures/FigS8_regime_heatmap.pdf` |
| Fig. S9, S10, Table S35 | `25_crisis_typology.py` | `figures/FigS9_crisis_type_definitions.pdf`, `figures/FigS10_crisis_types_by_country.pdf`, `tables/TableS35_crisis_types.tex` |
| Tables S2, S3, S9 | `22_si_tables.py` | `tables/TableS2_*.tex`, `TableS3_*.tex`, `TableS9_*.tex` |
| Table S4 | `05_table_s4_feature_descriptives.py` | `tables/TableS4_feature_descriptives.tex` |
| Tables S5, S6 | `06_fig2_density_benchmark.py` | `tables/TableS5_*.tex`, `TableS6_*.tex` |
| Tables S7, S10 | `16_table2_signal_regressions.py` | `tables/TableS7_*.tex`, `TableS10_*.tex` |
| Table S8 | `18_table_s8_path_a_null.py` | `tables/TableS8_path_a_null_robustness.tex` |
| Table S11 | `15_table1_path_a_vs_path_b.py` | `tables/TableS11_path_a_vs_path_b_admin1.tex` |
| Table S12 | `19_table_s12_rolling_vs_density.py` | `tables/TableS12_rolling_vs_density.tex` |
| Table S13 | `17_table3_knightian.py` | `tables/TableS13_matched_exposure.tex` |
| Table S14 | `20_table_s14_regime_persistence.py` | `tables/TableS14_regime_persistence.tex` |
| Tables S15, S16 | `24_coverage_and_balance.py`, `35_…` | `tables/TableS15_admin_geography.tex`, `TableS16_included_vs_excluded.tex` |
| Tables S17–S22 | `26_…`, `27_…`, `36_tables_region_design.py` | `tables/TableS17_*.tex` … `TableS22_*.tex` |
| Tables S23, S27, S28 | `32_comparison_model_scores.py`, `35_…` | `tables/TableS23_*.tex`, `TableS27_*.tex`, `TableS28_*.tex` |
| Tables S24–S26 | `33_comparison_model_regressions.py`, `36_…` | `tables/TableS24_*.tex` … `TableS26_*.tex` |
| Tables S29, S30 | `34_spatial_holdout.py`, `35_…` | `tables/TableS29_*.tex`, `TableS30_*.tex` |
| Table S31 | `31_where_versus_when.py`, `36_…` | `tables/TableS31_where_versus_when.tex` |
| Table S32 | `30_cadre_harmonise_control.py`, `36_…` | `tables/TableS32_entropy_and_cadre_harmonise.tex` |
| Table S33 | `28_realtime_forecast_comparison.py`, `36_…` | `tables/TableS33_realtime_forecasts.tex` |
| Table S34 | `29_region_regimes.py`, `36_…` | `tables/TableS34_region_regimes.tex` |

`reference/` holds the version of every table and of the data behind every figure
as printed in the paper; `reproduce.py --stage verify` compares the regenerated
files with it.

## Repository structure

```
reproduce.py          single entry point (stages: data, analysis, comparison, tables, verify)
config/               feature list, paths, MDN hyperparameters
src/sahel_signals/    the Python package
  data/                 panel construction, feature engineering, external sources
  models/               MDN (TensorFlow) and ARIMAX benchmarks
  evaluation/           calibration (PIT) tests, density scores, threshold exceedance
  household/            admin2 household panel, regressions and inference
  regional/             region-level design: pooled signals, fixed effects, wild-cluster bootstrap
  mc_signals.py         Monte Carlo entropy and regime distance
  paper.py              exhibit map;  verify.py: comparison with reference/
scripts/
  data/                 01-04: panel, features, splits
  model/                training of the main and comparison networks
  analysis/             01-36: one script per analysis, in run order
  acquire/              optional: rebuild data/interim and data/derived from the sources
data/                 inputs (see data/README.md)
models/               trained networks
reference/            exhibits as printed in the paper
docs/                 Fig. S5 source, crisis chronology
tests/                unit tests
```

## Citation

Please cite the article and this package (see [`CITATION.cff`](CITATION.cff)).

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). Data compiled or derived by the authors and
the trained models: CC BY 4.0 (see [`LICENSE-DATA.md`](LICENSE-DATA.md)). Third-party
data: as listed in [`data/README.md`](data/README.md).
