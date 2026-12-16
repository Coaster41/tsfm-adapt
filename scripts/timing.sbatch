#!/bin/bash
# Pool of single-GPU timing workers sharing one lock-file work queue.
#   sbatch --array=0-3 scripts/timing.sbatch micro configs/timing_micro.yaml results/timing/raw/phaseA
#   sbatch --array=0-3 scripts/timing.sbatch ft    configs/timing_ft.yaml    results/timing/raw/phaseB
# Keep the array width <= free GPUs: datalab.p preempts (requeues) low.p jobs.
#SBATCH --job-name=tsfm-timing
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
PHASE=$1; CONFIG=$2; OUT=$3; shift 3
REPO=${TSFM_REPO:-$SLURM_SUBMIT_DIR}
set -a; . "$REPO/configs/cluster/${TSFM_CLUSTER:-markov2}.env"; set +a  # paths: docs/CONTRACTS.md §1
export HF_HOME HF_HUB_OFFLINE OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
# System python3.12 ships no headers; Triton/inductor need Python.h to build launchers.
PYINC=$TSFM_PYINC
export C_INCLUDE_PATH=$PYINC CPLUS_INCLUDE_PATH=$PYINC
cd "$REPO"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
exec "$TSFM_PYTHON" -m tsfm_adapt.timing.cli "$PHASE" "$CONFIG" --out "$OUT" "$@"
