#!/bin/bash
# Aggregate the parallel smoke array outputs (CPU only) on GRACE.
# Usage: sbatch --dependency=afterok:<smoke_array_jobid> scripts/grace_smoke_aggregate.sh
#SBATCH --partition grace
#SBATCH --array=0
#SBATCH --nodes=1
#SBATCH --job-name dbdr_smoke_agg
#SBATCH --gres=gpu:0
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=slurm_outputs/grace/smoke_agg-%j.out
#SBATCH --error=slurm_outputs/grace/smoke_agg-%j.err
#SBATCH --comment="#pytorch"
#SBATCH --mail-user=elmontassir@cerfacs.fr
#SBATCH --mail-type=FAIL

set -e
cd "$(dirname "$0")/.."
mkdir -p slurm_outputs/grace

LOG="slurm_outputs/grace/smoke_agg-${SLURM_JOB_ID}.log"
echo ">> aggregating smoke results"
"${PY:-python}" -u -m dbdr.aggregate --results-dir results/grace_smoke_2loss \
    --out-dir results/grace_smoke_2loss/aggregate > "$LOG" 2>&1
echo ">> done (log: $LOG)"
