#!/usr/bin/env bash
# Spatial + temporal holdout (SI Tables S29, S30): the Fig. 2 density
# evaluation repeated on a split that also holds out markets, to assess how
# well each method forecasts next month's price-return distribution in
# markets it has never seen.
#
# Split (src/sahel_signals/regional/spatial.py): training markets Apr 2003 -
# Jan 2017, other (validation) markets Feb 2017 - Dec 2019, other (test)
# markets Jan 2020 - Jun 2025; markets grouped by whole admin2 unit.
# 1. The MDN is retrained with the paper's full protocol on this split
#    (scripts/model/train_comparison_models.sh spatial): 100-trial search, knee of the
#    NLL-MMD Pareto front, refit on training + validation.
# 2. scripts/analysis/34_spatial_holdout.py refits the two ARIMAX benchmarks of
#    Fig. 2 on training + validation and scores all three methods on the test markets.
#
# Run on Linux from the repository root; the split is defined by admin2 using
# the market -> admin2 map in data/reference/market_admin.csv.
#   bash scripts/model/train_spatial_holdout.sh
# One search takes several hours on a laptop CPU.  The model goes to
# models/comparison/spatial/ (gitignored); results to
# outputs/intermediate/spatial_holdout_*.csv.
set -euo pipefail
if [ -f "models/comparison/spatial/mdn_h1/model.keras" ]; then
  echo "== spatial: already trained, skipping"
else
  echo "== spatial: search, selection, refit ($(date '+%F %T'))"
  bash scripts/model/train_comparison_models.sh spatial 100
fi
echo "== spatial holdout evaluation ($(date '+%F %T'))"
SPATIAL_MODELS_ROOT=models/comparison uv run python scripts/analysis/34_spatial_holdout.py
