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
REPO=${TSFM_REPO:-$SLURM_SUBMIT_DIR}
set -a; . "$REPO/configs/cluster/${TSFM_CLUSTER:-markov2}.env"; set +a  # paths: docs/CONTRACTS.md §1
export HF_HOME HF_HUB_OFFLINE PYTHONUNBUFFERED=1
PYINC=$TSFM_PYINC
export C_INCLUDE_PATH=$PYINC CPLUS_INCLUDE_PATH=$PYINC
cd "$REPO"
nvidia-smi
exec "$TSFM_PYTHON" scripts/packing_bench.py "$@"
