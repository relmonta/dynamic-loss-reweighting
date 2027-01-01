#!/bin/bash
# Sign-stress test (positive / crossing zero / negative NLL) on GRACE.
# Requires sensitivity selected.json for adaptive T/window selection.
# 2 array tasks = 2 catchments x 1 input mode (past_runoff, 1-day horizon); each task pilots fixed then runs 60 stress runs.
# Usage: sbatch --array=0-1%4 --dependency=afterok:<sens_jobid> scripts/grace_stress_array.sh
#SBATCH --partition grace
#SBATCH --array=0-1%4
#SBATCH --nodes=1
#SBATCH --job-name dbdr_stress
#SBATCH --gres=gpu:1
#SBATCH --mem=150G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=slurm_outputs/grace/stress-%j-%a.out
#SBATCH --error=slurm_outputs/grace/stress-%j-%a.err
#SBATCH --comment="#pytorch"
#SBATCH --mail-user=elmontassir@cerfacs.fr
#SBATCH --mail-type=FAIL

set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")/.."
mkdir -p slurm_outputs/grace
CONFIG="${CONFIG:-configs/default.yaml}"

CATCHMENTS=(A3301010 A6731220)
MODES=(past_runoff)
i=${SLURM_ARRAY_TASK_ID:-0}
NMODES=${#MODES[@]}
C=${CATCHMENTS[$((i / NMODES))]}
M=${MODES[$((i % NMODES))]}
LOG="slurm_outputs/grace/stress_${C}_${M}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}.log"

echo ">> [$i] stress catchment=$C mode=$M"
"${PY:-python}" -u -m dbdr.experiments --config "$CONFIG" --stage stress \
    --catchments "$C" --modes "$M" --n_seeds 5 > "$LOG" 2>&1
echo ">> [$i] done (log: $LOG)"
