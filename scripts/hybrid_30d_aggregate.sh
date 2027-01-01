#!/bin/bash
# Aggregate 30-day results on the hybrid cluster (CPU work; uses ROCm Python env).
# Usage: sbatch --export=ALL,CONFIG=configs/future_forcing_30d_multiseed.yaml \
#   --dependency=afterok:<array_jobid> scripts/hybrid_30d_aggregate.sh
# Remove --gres if CPU-only jobs are allowed on the hybrid partition.
#SBATCH --partition=hybrid
#SBATCH --nodes=1
#SBATCH --job-name dbdr_agg_ms30d
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=slurm_outputs/hybrid/agg_ms30d-%j.out
#SBATCH --error=slurm_outputs/hybrid/agg_ms30d-%j.err
#SBATCH --comment="#pytorch"
#SBATCH --mail-user=elmontassir@cerfacs.fr
#SBATCH --mail-type=FAIL

set -e
module load amd/rocm/6.4.3
PY="${PY:-python}"
cd "$(dirname "$0")/.."
mkdir -p slurm_outputs/hybrid
CONFIG="${CONFIG:-configs/future_forcing_30d_multiseed.yaml}"
RESULTS_ROOT=$(scripts/grace_resolve_root.sh "$CONFIG" "${RESULTS_ROOT:-}") || exit 1

LOG="slurm_outputs/hybrid/agg_ms30d-${SLURM_JOB_ID}.log"
echo ">> aggregating results: $RESULTS_ROOT"
"$PY" -u -m dbdr.aggregate --results-dir "$RESULTS_ROOT" \
    --out-dir "$RESULTS_ROOT/aggregate" --catchments A3301010 A6731220 > "$LOG" 2>&1
"$PY" -u scripts/gradient_conflict.py --results-dir "$RESULTS_ROOT" \
    --out "$RESULTS_ROOT/aggregate/gradient_conflict.csv" >> "$LOG" 2>&1
"$PY" -u scripts/analyze_results.py --config "$CONFIG" --results-dir "$RESULTS_ROOT" \
    --out-dir "$RESULTS_ROOT/aggregate" >> "$LOG" 2>&1
echo ">> done (log: $LOG)"
