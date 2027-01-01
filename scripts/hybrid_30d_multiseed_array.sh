#!/bin/bash
# 30-day future-forcing multiseed comparison: fixed, DWA, proposed_beta0, proposed_beta05
# 40 array tasks = 4 methods x 2 catchments x 5 seeds (NLL + spread).
# Submit from login: sbatch --export=ALL,CONFIG=configs/future_forcing_30d_multiseed.yaml \
#   --array=0-39%8 scripts/hybrid_30d_multiseed_array.sh
#SBATCH --partition=hybrid
#SBATCH --array=0-39%8
#SBATCH --nodes=1
#SBATCH --job-name dbdr_ms30d
#SBATCH --gres=gpu:mi210:1
#SBATCH --time=12:00:00
#SBATCH --output=slurm_outputs/hybrid/ms30d-%A_%a.out
#SBATCH --error=slurm_outputs/hybrid/ms30d-%A_%a.err
#SBATCH --comment="#pytorch"
#SBATCH --mail-user=elmontassir@cerfacs.fr
#SBATCH --mail-type=FAIL

set -e
module load amd/rocm/6.4.3
PY="${PY:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")/.."
mkdir -p slurm_outputs/hybrid
CONFIG="${CONFIG:-configs/future_forcing_30d_multiseed.yaml}"

METHODS=(fixed dwa proposed_beta0 proposed_beta05)
CATCHMENTS=(A3301010 A6731220)
SEEDS=(0 1 2 3 4)

i=${SLURM_ARRAY_TASK_ID:-0}
M_IDX=$((i / 10))
REM=$((i % 10))
C_IDX=$((REM / 5))
S_IDX=$((REM % 5))
METHOD=${METHODS[$M_IDX]}
C=${CATCHMENTS[$C_IDX]}
SEED=${SEEDS[$S_IDX]}

RUN_ID="main_${C}_past_runoff_${METHOD}_seed${SEED}"
LOG="slurm_outputs/hybrid/ms30d_${RUN_ID}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}.log"

echo ">> [$i] multiseed catchment=$C method=$METHOD seed=$SEED"
"$PY" -u -m dbdr.train --config "$CONFIG" \
    --catchment "$C" --input_mode past_runoff --method "$METHOD" \
    --seed "$SEED" --T 2.0 --window_length 100 \
    --run_id "$RUN_ID" --device cuda > "$LOG" 2>&1
echo ">> [$i] done (log: $LOG)"
