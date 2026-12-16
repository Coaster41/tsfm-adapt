#!/bin/bash
# AutoARIMA reference timing on CPU (no GPU).
#   sbatch scripts/arima.sbatch configs/timing_ft.yaml results/timing/raw/arima
#SBATCH --job-name=tsfm-arima
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
CONFIG=$1; OUT=$2; shift 2
REPO=${TSFM_REPO:-$SLURM_SUBMIT_DIR}
set -a; . "$REPO/configs/cluster/${TSFM_CLUSTER:-markov2}.env"; set +a  # paths: docs/CONTRACTS.md §1
cd "$REPO"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "$TSFM_PYTHON" -m tsfm_adapt.timing.cli arima "$CONFIG" --out "$OUT" "$@"
