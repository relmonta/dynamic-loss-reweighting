#!/bin/bash
# 30-day future-forcing single-seed pilot: proposed_beta0 and proposed_beta05 (NLL + spread loss).
# 2 array tasks = 2 catchments x 1 input mode (past_runoff, seed 0).
# Usage: sbatch --export=ALL,CONFIG=configs/future_forcing_30d.yaml scripts/grace_30d_seed0_array.sh
#SBATCH --partition grace
#SBATCH --array=0-1%4
#SBATCH --nodes=1
#SBATCH --job-name dbdr_pilot30d
#SBATCH --gres=gpu:1
#SBATCH --mem=150G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=slurm_outputs/grace/pilot30d-%j-%a.out
#SBATCH --error=slurm_outputs/grace/pilot30d-%j-%a.err
#SBATCH --comment="#pytorch"
#SBATCH --mail-user=elmontassir@cerfacs.fr
#SBATCH --mail-type=FAIL

set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")/.."
mkdir -p slurm_outputs/grace
CONFIG="${CONFIG:-configs/future_forcing_30d.yaml}"

CATCHMENTS=(A3301010 A6731220)
MODES=(past_runoff)
i=${SLURM_ARRAY_TASK_ID:-0}
NMODES=${#MODES[@]}
C=${CATCHMENTS[$((i / NMODES))]}
M=${MODES[$((i % NMODES))]}
LOG="slurm_outputs/grace/pilot30d_${C}_${M}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}.log"

echo ">> [$i] pilot30d catchment=$C mode=$M"
"${PY:-python}" -u -m dbdr.experiments --config "$CONFIG" --stage pilot \
    --catchments "$C" --modes "$M" --n_seeds 1 > "$LOG" 2>&1
echo ">> [$i] done (log: $LOG)"
