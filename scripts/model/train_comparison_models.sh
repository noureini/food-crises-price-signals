#!/usr/bin/env bash
# Full paper-protocol retraining of one variant: search -> knee winner -> refit.
# Usage: bash scripts/model/train_comparison_models.sh VARIANT [N_TRIALS]
set -euo pipefail
v=$1; n=${2:-100}; d=models/comparison/$v/mdn_h1
uv run python scripts/model/train_comparison_model.py "$v" --stage hpo --n-trials "$n"
uv run python scripts/model/select_hpo_winner.py --log "$d/hpo.log" --write-hparams --hparams-path "$d/selected_hparams.json"
uv run python scripts/model/train_comparison_model.py "$v" --stage refit
