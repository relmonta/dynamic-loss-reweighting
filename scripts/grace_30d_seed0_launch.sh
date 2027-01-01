#!/bin/bash
# Submit the 30-day future-forcing single-seed pilot and its aggregation job.
# Usage: bash scripts/grace_30d_seed0_launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MAX_CONCURRENT="${MAX_CONCURRENT:-4}"
CONFIG="${CONFIG:-configs/future_forcing_30d.yaml}"
RESULTS_ROOT=$(scripts/grace_resolve_root.sh "$CONFIG" "${RESULTS_ROOT:-}") || exit 1
EXPORT="ALL,CONFIG=${CONFIG},RESULTS_ROOT=${RESULTS_ROOT}"

PILOT=$(sbatch --parsable --export="$EXPORT" --array=0-1%${MAX_CONCURRENT} scripts/grace_30d_seed0_array.sh)
AGG=$(sbatch --parsable --export="$EXPORT" --dependency="afterok:${PILOT}" scripts/grace_aggregate.sh)

cat <<INFO
Submitted 30-day future-forcing pilot:
  pilot array : ${PILOT}
  aggregate   : ${AGG}
  config      : ${CONFIG}
  results     : ${RESULTS_ROOT}
INFO
