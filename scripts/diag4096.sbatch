#!/bin/bash
# diag4096 workers (same lock-file queue as timing.sbatch). Safe on the preemptible low.p partition:
# a requeued array element keeps its SLURM_JOB_ID, so on start it drops the claims it wrote earlier
# that have no result row (the task it was running when preempted) and they are picked up again.
#   sbatch --array=0-2 scripts/diag4096.sbatch configs/diag4096_armA.yaml results/diag4096/armA            # datalab.p
#   sbatch -p low.p --array=0-4 scripts/diag4096.sbatch configs/diag4096_armA.yaml results/diag4096/armA  # preemptible
#SBATCH --job-name=diag4096
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
CONFIG=$1; OUT=$2; shift 2
REPO=/srv/disk00/ctadler/tsfm-adapt
export HF_HOME=/scratch/ctadler/.cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
PYINC=/scratch/ctadler/.cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/include/python3.12
export C_INCLUDE_PATH=$PYINC CPLUS_INCLUDE_PATH=$PYINC
cd "$REPO"
if [ -d "$OUT/claims" ]; then
  for c in "$OUT"/claims/*; do
    [ -e "$c" ] || continue
    if [ "$(cat "$c")" = "$SLURM_JOB_ID" ] && [ ! -e "$OUT/rows/$(basename "$c").parquet" ]; then
      echo "requeue: releasing stale claim $(basename "$c")"; rm -f "$c"
    fi
  done
fi
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
exec /scratch/ctadler/venvs/tsfm-adapt/bin/python -m tsfm_adapt.timing.cli diag4096 "$CONFIG" --out "$OUT" "$@"
