#!/bin/bash
# Parallel end-to-end smoke on GRACE: 2 array tasks = 2 catchments x 1 input mode (past_runoff, 1-day horizon).
# Each task exercises single-run training, sensitivity, main (1 seed),
# sign stress (1 seed) and climatology with a tiny budget (1 epoch).
# All tasks share results/grace_smoke_2loss/ (parallel-safe writes), then run
# grace_smoke_aggregate.sh once after the array finishes.
# Usage: sbatch scripts/grace_smoke_array.sh
#SBATCH --partition grace
#SBATCH --array=0-1%4
#SBATCH --nodes=1
#SBATCH --job-name dbdr_smoke
#SBATCH --gres=gpu:1
#SBATCH --mem=150G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=slurm_outputs/grace/smoke-%j-%a.out
#SBATCH --error=slurm_outputs/grace/smoke-%j-%a.err
#SBATCH --comment="#pytorch"
#SBATCH --mail-user=elmontassir@cerfacs.fr
#SBATCH --mail-type=FAIL

set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")/.."
mkdir -p slurm_outputs/grace

CATCHMENTS=(A3301010 A6731220)
MODES=(past_runoff)
i=${SLURM_ARRAY_TASK_ID:-0}
NMODES=${#MODES[@]}
C=${CATCHMENTS[$((i / NMODES))]}
M=${MODES[$((i % NMODES))]}
CFG=configs/grace_smoke.yaml
LOG="slurm_outputs/grace/smoke_${C}_${M}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}.log"

echo "### [$i] smoke catchment=$C mode=$M"
echo "### [1/5] single training run"
"${PY:-python}" -u -m dbdr.train --config "$CFG" --catchment "$C" --input_mode "$M" \
    --method proposed_beta05 --seed 0 \
    --run_id "grace_smoke_${C}_${M}_proposed" \
    --out_dir "results/grace_smoke_2loss/grace_smoke_${C}_${M}_proposed" \
    >> "$LOG" 2>&1
echo "### [2/5] sensitivity"
"${PY:-python}" -u -m dbdr.experiments --config "$CFG" --stage sensitivity \
    --catchments "$C" --modes "$M" >> "$LOG" 2>&1
echo "### [3/5] main (1 seed)"
"${PY:-python}" -u -m dbdr.experiments --config "$CFG" --stage main \
    --catchments "$C" --modes "$M" --n_seeds 1 >> "$LOG" 2>&1
echo "### [4/5] sign stress (1 seed)"
"${PY:-python}" -u -m dbdr.experiments --config "$CFG" --stage stress \
    --catchments "$C" --modes "$M" --n_seeds 1 >> "$LOG" 2>&1
echo "### [5/5] climatology"
"${PY:-python}" -u -m dbdr.experiments --config "$CFG" --stage climatology \
    --catchments "$C" --modes "$M" >> "$LOG" 2>&1
echo "### [$i] SMOKE TASK OK (log: $LOG)"
