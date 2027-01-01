#!/bin/bash
# 30-day future-forcing NLL-only fixed baseline (no spread penalty).
# 2 array tasks = 2 catchments x 1 input mode (past_runoff, seed 0).
# Usage: sbatch --export=ALL,CONFIG=configs/future_forcing_30d_nll_only.yaml scripts/grace_30d_nll_only_array.sh
#SBATCH --partition grace
#SBATCH --array=0-1%4
#SBATCH --nodes=1
#SBATCH --job-name dbdr_nll30d
#SBATCH --gres=gpu:1
#SBATCH --mem=150G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=slurm_outputs/grace/nll30d-%j-%a.out
#SBATCH --error=slurm_outputs/grace/nll30d-%j-%a.err
#SBATCH --comment="#pytorch"
#SBATCH --mail-user=elmontassir@cerfacs.fr
#SBATCH --mail-type=FAIL

set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")/.."
mkdir -p slurm_outputs/grace
CONFIG="${CONFIG:-configs/future_forcing_30d_nll_only.yaml}"

CATCHMENTS=(A3301010 A6731220)
i=${SLURM_ARRAY_TASK_ID:-0}
C=${CATCHMENTS[$i]}
LOG="slurm_outputs/grace/nll30d_${C}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}.log"

echo ">> [$i] nll30d catchment=$C"
"${PY:-python}" -u -m dbdr.train --config "$CONFIG" \
    --catchment "$C" --input_mode past_runoff --method fixed --seed 0 \
    --run_id "main_${C}_past_runoff_fixed_seed0" > "$LOG" 2>&1
echo ">> [$i] done (log: $LOG)"
