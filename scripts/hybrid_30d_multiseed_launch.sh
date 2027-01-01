#!/bin/bash
# Submit 5-seed 30-day runs on the hybrid cluster: two-term methods + NLL-only baseline.
# Usage: bash scripts/hybrid_30d_multiseed_launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MAX_CONCURRENT="${MAX_CONCURRENT:-8}"

MAIN_CONFIG="${MAIN_CONFIG:-configs/future_forcing_30d_multiseed.yaml}"
NLL_CONFIG="${NLL_CONFIG:-configs/future_forcing_30d_nll_only_multiseed.yaml}"
MAIN_ROOT=$(scripts/grace_resolve_root.sh "$MAIN_CONFIG") || exit 1
NLL_ROOT=$(scripts/grace_resolve_root.sh "$NLL_CONFIG") || exit 1

MAIN_EXPORT="ALL,CONFIG=${MAIN_CONFIG},RESULTS_ROOT=${MAIN_ROOT}"
NLL_EXPORT="ALL,CONFIG=${NLL_CONFIG},RESULTS_ROOT=${NLL_ROOT}"

MAIN=$(sbatch --parsable --export="$MAIN_EXPORT" \
    --array=0-39%${MAX_CONCURRENT} scripts/hybrid_30d_multiseed_array.sh)
NLL=$(sbatch --parsable --export="$NLL_EXPORT" \
    --array=0-9%${MAX_CONCURRENT} scripts/hybrid_30d_nll_only_array.sh)
MAIN_AGG=$(sbatch --parsable --export="$MAIN_EXPORT" \
    --dependency="afterok:${MAIN}" scripts/hybrid_30d_aggregate.sh)
NLL_AGG=$(sbatch --parsable --export="$NLL_EXPORT" \
    --dependency="afterok:${NLL}" scripts/hybrid_30d_aggregate.sh)

cat <<INFO
Submitted 5-seed 30-day runs on hybrid:
  two-term array : ${MAIN}   (40 jobs)
  nll-only array : ${NLL}    (10 jobs)
  two-term agg   : ${MAIN_AGG}
  nll-only agg   : ${NLL_AGG}
  two-term root  : ${MAIN_ROOT}
  nll-only root  : ${NLL_ROOT}
INFO
