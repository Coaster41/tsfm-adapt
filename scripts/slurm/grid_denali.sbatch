#!/bin/bash
# Denali grid array task (M7). Submit only with the line printed by `python -m tsfm_adapt.runner.submit`
# (it passes every flag explicitly and the TSFM_* exports); the defaults below are the M7 set.
#SBATCH --job-name=tsfm-grid
#SBATCH --partition=spot.p
#SBATCH --qos=normal
#SBATCH --account=denali_datalab.a
#SBATCH --exclude=denali-[11-16]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH --mail-type=FAIL
exec bash "${TSFM_RELEASE_DIR:?submit with the generated line}/scripts/slurm/grid_job.sh"
