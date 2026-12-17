#!/bin/bash
# markov-2 grid array task. datalab.p (at most 4 GPUs across all sessions: throttle with --array=...%N)
# or low.p (preemptible, requeued). Submit with the line printed by `python -m tsfm_adapt.runner.submit`.
#SBATCH --job-name=tsfm-grid
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
export TSFM_CACHE_MAX_GB=${TSFM_CACHE_MAX_GB:-60}  # /scratch budget on markov-2
exec bash "${TSFM_RELEASE_DIR:?submit with the generated line}/scripts/slurm/grid_job.sh"
