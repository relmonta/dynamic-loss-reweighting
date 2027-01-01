#!/bin/bash
# 30-day future-forcing multiseed NLL-only fixed baseline (no spread penalty).
# 10 array tasks = 2 catchments x 5 seeds.
# Submit from login: sbatch --export=ALL,CONFIG=configs/future_forcing_30d_nll_only_multiseed.yaml \
#   --array=0-9%8 scripts/hybrid_30d_nll_only_array.sh
#SBATCH --partition=hybrid
#SBATCH --array=0-9%8
#SBATCH --nodes=1
#SBATCH --job-name dbdr_nll30d_ms
#SBATCH --gres=gpu:mi210:1
#SBATCH --time=12:00:00
#SBATCH --output=slurm_outputs/hybrid/nll30d_ms-%A_%a.out
#SBATCH --error=slurm_outputs/hybrid/nll30d_ms-%A_%a.err
#SBATCH --comment="#pytorch"
#SBATCH --mail-user=elmontassir@cerfacs.fr
#SBATCH --mail-type=FAIL

set -e
module load amd/rocm/6.4.3
PY="${PY:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")/.."
mkdir -p slurm_outputs/hybrid
CONFIG="${CONFIG:-configs/future_forcing_30d_nll_only_multiseed.yaml}"

CATCHMENTS=(A3301010 A6731220)
SEEDS=(0 1 2 3 4)

i=${SLURM_ARRAY_TASK_ID:-0}
C_IDX=$((i / 5))
S_IDX=$((i % 5))
C=${CATCHMENTS[$C_IDX]}
SEED=${SEEDS[$S_IDX]}

RUN_ID="main_${C}_past_runoff_fixed_seed${SEED}"
LOG="slurm_outputs/hybrid/nll30d_ms_${RUN_ID}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}.log"

echo ">> [$i] nll-only multiseed catchment=$C seed=$SEED"
"$PY" -u -m dbdr.train --config "$CONFIG" \
    --catchment "$C" --input_mode past_runoff --method fixed \
    --seed "$SEED" --run_id "$RUN_ID" --device cuda > "$LOG" 2>&1
echo ">> [$i] done (log: $LOG)"
