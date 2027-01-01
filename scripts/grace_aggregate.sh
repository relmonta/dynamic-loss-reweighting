#!/bin/bash
# Aggregate all run folders into summary/paired/median/per-lead CSVs (CPU only) on GRACE.
# Usage: sbatch --dependency=afterok:<main_jobid>:<stress_jobid>:<clim_jobid> scripts/grace_aggregate.sh
#SBATCH --partition grace
#SBATCH --nodes=1
#SBATCH --job-name dbdr_agg
#SBATCH --gres=gpu:0
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=slurm_outputs/grace/agg-%j.out
#SBATCH --error=slurm_outputs/grace/agg-%j.err
#SBATCH --comment="#pytorch"
#SBATCH --mail-user=elmontassir@cerfacs.fr
#SBATCH --mail-type=FAIL

set -e
cd "$(dirname "$0")/.."
mkdir -p slurm_outputs/grace
CONFIG="${CONFIG:-configs/default.yaml}"
RESULTS_ROOT=$(scripts/grace_resolve_root.sh "$CONFIG" "${RESULTS_ROOT:-}") || exit 1

LOG="slurm_outputs/grace/agg-${SLURM_JOB_ID}.log"
echo ">> aggregating results"
"${PY:-python}" -u -m dbdr.aggregate --results-dir "$RESULTS_ROOT" --out-dir "$RESULTS_ROOT/aggregate" \
    --catchments A3301010 A6731220 > "$LOG" 2>&1
python -u scripts/gradient_conflict.py --results-dir "$RESULTS_ROOT" \
    --out "$RESULTS_ROOT/aggregate/gradient_conflict.csv" >> "$LOG" 2>&1
python -u scripts/analyze_results.py --config "$CONFIG" --results-dir "$RESULTS_ROOT" \
    --out-dir "$RESULTS_ROOT/aggregate" >> "$LOG" 2>&1
echo ">> done (log: $LOG)"
