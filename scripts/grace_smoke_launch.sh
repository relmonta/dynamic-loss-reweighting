#!/bin/bash
# Submit the parallel smoke array and its dependent aggregation job.
# Usage: bash scripts/grace_smoke_launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MAX_CONCURRENT="${MAX_CONCURRENT:-4}"

SMOKE=$(sbatch --parsable --array="0-1%${MAX_CONCURRENT}" scripts/grace_smoke_array.sh)
AGG=$(sbatch --parsable --dependency="afterok:${SMOKE}" scripts/grace_smoke_aggregate.sh)
cat <<INFO
Submitted smoke:
  smoke array : ${SMOKE}
  aggregate   : ${AGG}
INFO
