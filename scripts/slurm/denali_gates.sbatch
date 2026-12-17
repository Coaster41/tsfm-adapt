#!/bin/bash
# Denali STEP 1 gates array (docs/DENALI_COMMANDS.md). Submit only with the line in
# $NAS_ROOT/jobs/<name>/submit.txt (python -m tsfm_adapt.runner.denali_gates plan <name> --release <sha>).
# One task per row of jobs/<name>/gates.tsv; result: $NAS_ROOT/status/denali_gates/<array_job>_<task>.json.
#SBATCH --job-name=tsfm-gates
#SBATCH --partition=spot.p
#SBATCH --qos=normal
#SBATCH --account=denali_datalab.a
#SBATCH --exclude=denali-[11-16]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH --mail-type=FAIL
# Start marker for the monitor (status/sbatch/, not status/jobs/: proves bash ran on this node with the NAS
# writable, before staging; the Grafana check attributes "failed before the runner started" with it).
K=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}; R=${SLURM_RESTART_COUNT:-0}; D=${NAS_ROOT:-${TSFM_RELEASE_DIR%/releases/*}}/status/sbatch/${TSFM_CLUSTER:-denali}/$K
mkdir -p "$D" 2>/dev/null && printf '{"event":"sbatch_start","utc":"%s","host":"%s","job_key":"%s","restart_count":%s,"submission":"%s"}\n' "$(date -u +%FT%TZ)" "$(hostname -s)" "$K" "$R" "${TSFM_SUBMISSION:-}" > "$D/sbatch-start-r$R.json" || true
exec bash "${TSFM_RELEASE_DIR:?submit with the generated line}/scripts/slurm/denali_gates.sh"
