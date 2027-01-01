#!/bin/bash
# Climatology baseline per catchment x input mode (CPU only) on GRACE.
# 2 array tasks = 2 catchments x 1 input mode (past_runoff, 1-day horizon).
# Usage: sbatch --array=0-1%4 scripts/grace_climatology_array.sh
#SBATCH --partition grace
#SBATCH --array=0-1%4
#SBATCH --nodes=1
#SBATCH --job-name dbdr_clim
#SBATCH --gres=gpu:0
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=slurm_outputs/grace/clim-%j-%a.out
#SBATCH --error=slurm_outputs/grace/clim-%j-%a.err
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
LOG="slurm_outputs/grace/clim_${C}_${M}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}.log"

echo ">> [$i] climatology catchment=$C mode=$M"
"${PY:-python}" -u -m dbdr.experiments --config "$CONFIG" --stage climatology \
    --catchments "$C" --modes "$M" > "$LOG" 2>&1
echo ">> [$i] done (log: $LOG)"
