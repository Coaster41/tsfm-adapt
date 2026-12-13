#!/bin/bash
# A4: k = 1..4 concurrent FT runs on ONE GPU (plain multi-process + user-level MPS if it starts).
#SBATCH --job-name=tsfm-packing
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export HF_HOME=/scratch/ctadler/.cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PYINC=/scratch/ctadler/.cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/include/python3.12
export C_INCLUDE_PATH=$PYINC CPLUS_INCLUDE_PATH=$PYINC
cd /srv/disk00/ctadler/tsfm-adapt
nvidia-smi
exec /scratch/ctadler/venvs/tsfm-adapt/bin/python scripts/packing_bench.py "$@"
