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
# Start marker for the monitor (status/sbatch/, not status/jobs/: proves bash ran on this node with the NAS
# writable, before staging; the Grafana check attributes "failed before the runner started" with it).
K=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}; R=${SLURM_RESTART_COUNT:-0}; D=${NAS_ROOT:-${TSFM_RELEASE_DIR%/releases/*}}/status/sbatch/${TSFM_CLUSTER:-denali}/$K
mkdir -p "$D" 2>/dev/null && printf '{"event":"sbatch_start","utc":"%s","host":"%s","job_key":"%s","restart_count":%s,"submission":"%s"}\n' "$(date -u +%FT%TZ)" "$(hostname -s)" "$K" "$R" "${TSFM_SUBMISSION:-}" > "$D/sbatch-start-r$R.json" || true
exec bash "${TSFM_RELEASE_DIR:?submit with the generated line}/scripts/slurm/grid_job.sh"
