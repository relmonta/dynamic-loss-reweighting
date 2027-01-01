#!/bin/bash
# Submit the 30-day future-forcing NLL-only fixed baseline and aggregation.
# Usage: bash scripts/grace_30d_nll_only_launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MAX_CONCURRENT="${MAX_CONCURRENT:-4}"
CONFIG="${CONFIG:-configs/future_forcing_30d_nll_only.yaml}"
RESULTS_ROOT=$(scripts/grace_resolve_root.sh "$CONFIG" "${RESULTS_ROOT:-}") || exit 1
EXPORT="ALL,CONFIG=${CONFIG},RESULTS_ROOT=${RESULTS_ROOT}"

NLL=$(sbatch --parsable --export="$EXPORT" --array=0-1%${MAX_CONCURRENT} scripts/grace_30d_nll_only_array.sh)
AGG=$(sbatch --parsable --export="$EXPORT" --dependency="afterok:${NLL}" scripts/grace_aggregate.sh)

cat <<INFO
Submitted 30-day NLL-only baseline:
  nll array : ${NLL}
  aggregate : ${AGG}
  config    : ${CONFIG}
  results   : ${RESULTS_ROOT}
INFO
