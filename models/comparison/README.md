# Comparison networks (SI Appendix, Sections S22–S24)

Each folder holds one network trained with the same protocol as the main model
(`models/mdn_h1/`): a 100-trial Optuna search on its own data (TPE sampler, seed 42),
the knee of the validation NLL–PIT-MMD Pareto front, then a refit on training plus
validation data (`scripts/model/train_comparison_model.py`). Layout as
`models/mdn_h1/`: `model.keras` (weights), `scaler.pkl`, `features.json`,
`selected_hparams.json`, `training_info.json`, and the search record
`hpo.log` / `hpo_trials.csv`.

| Folder | Model in the SI |
|---|---|
| `K1` | Single-component Laplace network (K = 1, own search) |
| `hav3` | 3 nearest markets by distance (paper rule, rebuilt) |
| `cty3` | 3 nearest markets within the country |
| `tt3` | 3 quickest markets by travel time |
| `ttc3` | 3 quickest markets by travel time, within the country |
| `nn1` | Nearest market only |
| `nn0` | No neighbour inputs |
| `o2011`, `o2014`, `o2017` | Rolling forecast origins (Table S28) |
| `spatial` | Spatial holdout: 11 markets never used in training or validation (Tables S29–S30) |

They are evaluated by `scripts/analysis/32_comparison_model_scores.py`,
`33_comparison_model_regressions.py` and `34_spatial_holdout.py` (run by
`python reproduce.py`, stage `comparison`). To retrain one:
`bash scripts/model/train_comparison_models.sh <folder>` (about a day on CPU).
