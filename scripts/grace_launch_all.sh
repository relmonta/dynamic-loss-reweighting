#!/bin/bash
# Submit the full GRACE pipeline with SLURM dependencies.
# Usage: bash scripts/grace_launch_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MAX_CONCURRENT="${MAX_CONCURRENT:-4}"
CONFIG="${CONFIG:-configs/default.yaml}"
RESULTS_ROOT=$(scripts/grace_resolve_root.sh "$CONFIG" "${RESULTS_ROOT:-}") || exit 1
EXPORT="ALL,CONFIG=${CONFIG},RESULTS_ROOT=${RESULTS_ROOT}"

SENS=$(sbatch --parsable --export="$EXPORT" --array=0-1%${MAX_CONCURRENT} scripts/grace_sensitivity_array.sh)
MAIN=$(sbatch --parsable --export="$EXPORT" --array=0-1%${MAX_CONCURRENT} --dependency="afterok:${SENS}" scripts/grace_main_array.sh)
STRESS=$(sbatch --parsable --export="$EXPORT" --array=0-1%${MAX_CONCURRENT} --dependency="afterok:${SENS}" scripts/grace_stress_array.sh)
CLIM=$(sbatch --parsable --export="$EXPORT" --array=0-1%${MAX_CONCURRENT} scripts/grace_climatology_array.sh)
AGG=$(sbatch --parsable --export="$EXPORT" --dependency="afterok:${MAIN}:${STRESS}:${CLIM}" scripts/grace_aggregate.sh)

cat <<INFO
Submitted:
  sensitivity : ${SENS}
  main        : ${MAIN}
  stress      : ${STRESS}
  climatology : ${CLIM}
  aggregate   : ${AGG}
INFO
