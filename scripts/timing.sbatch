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
REPO=/srv/disk00/ctadler/tsfm-adapt
export HF_HOME=/scratch/ctadler/.cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
# System python3.12 ships no headers; Triton/inductor need Python.h to build launchers.
PYINC=/scratch/ctadler/.cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/include/python3.12
export C_INCLUDE_PATH=$PYINC CPLUS_INCLUDE_PATH=$PYINC
cd "$REPO"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
exec /scratch/ctadler/venvs/tsfm-adapt/bin/python -m tsfm_adapt.timing.cli "$PHASE" "$CONFIG" --out "$OUT" "$@"
