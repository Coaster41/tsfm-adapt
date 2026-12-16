#!/bin/bash
# C2: first Denali job once credits land (~10 min, 1 GPU). Submit the line in
# $NAS_ROOT/jobs/checkenv/submit.txt (python -m tsfm_adapt.runner.submit checkenv prints it). Output:
#   $NAS_ROOT/status/checkenv/<jobid>.out (log) and <jobid>.json (summary; checked by the infra session).
# Checks: node, nvidia-smi + driver, per-user node-local dirs, node-cache staging of the image (timed),
# apptainer --nv, torch/CUDA/sm_120, a GPU matmul (fp32/bf16 vs CPU), one ZS forward per model vs the
# A5000 reference, NAS write/read speed from the node.
#SBATCH --job-name=tsfm-checkenv
#SBATCH --partition=spot.p
#SBATCH --qos=normal
#SBATCH --account=denali_datalab.a
#SBATCH --exclude=denali-[11-16]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=00:30:00
set -uo pipefail
: "${TSFM_RELEASE_DIR:?submit with the generated line}" "${TSFM_IMAGE:?}" "${TSFM_IMAGE_SHA256:?}"
. "$TSFM_RELEASE_DIR/scripts/slurm/lib.sh"
TSFM_CLUSTER=denali tsfm_env "$TSFM_RELEASE_DIR"
OUT=$NAS_ROOT/status/checkenv; mkdir -p "$OUT"
J=${SLURM_JOB_ID:-local}
echo "== $(date -u +%FT%TZ) $(hostname) job $J"
echo "== nvidia-smi"; nvidia-smi; nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
echo "== OS"; uname -a; cat /etc/os-release | head -2; nproc; free -g | head -2
echo "== node-local disk"; df -h /srv/disk00 2>&1; mkdir -p "$CACHE_ROOT/locks" "$LOCAL_SCRATCH" && echo "created $CACHE_ROOT and $LOCAL_SCRATCH"
echo "== tools"; apptainer --version; flock --version | head -1; command -v python3 || echo "no host python3 (fine)"
echo "== stage image into the node cache"
T=$(date +%s)
SIF=$(bash "$TSFM_RELEASE_DIR/scripts/slurm/nodecache.sh" file env "$TSFM_IMAGE_SHA256" "$NAS_ROOT/envs/$TSFM_IMAGE" "$TSFM_IMAGE_SHA256") || { echo "STAGING FAILED"; exit 1; }
echo "staged $SIF in $(( $(date +%s) - T )) s"
echo "== NAS speed from this node (1 GiB)"
dd if=/dev/zero of="$OUT/.dd-$J" bs=16M count=64 oflag=direct 2>&1 | tail -1
dd if="$OUT/.dd-$J" of=/dev/null bs=16M iflag=direct 2>&1 | tail -1
rm -f "$OUT/.dd-$J"
echo "== image: torch, GPU matmul, ZS forwards"
apptainer exec --nv --cleanenv -B "$NAS_ROOT" -B "$CACHE_ROOT" \
  --env "NAS_ROOT=$NAS_ROOT,HF_HOME=$NAS_ROOT/hf_cache,HF_HUB_CACHE=$NAS_ROOT/hf_cache,HF_HUB_OFFLINE=1,TSFM_CLUSTER=denali,PYTHONPATH=$TSFM_RELEASE_DIR/src,TSFM_REPO=$TSFM_RELEASE_DIR" \
  "$SIF" python "$TSFM_RELEASE_DIR/scripts/slurm/check_env.py" "$OUT/$J.json"
RC=$?
echo "== done rc=$RC $(date -u +%FT%TZ)"
exit $RC
