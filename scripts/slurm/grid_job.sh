#!/bin/bash
# Body of every grid array task, host side (exec'd by grid_denali.sbatch / grid_markov2.sbatch).
# Needs only bash, coreutils, flock and apptainer on the node. Exported by the submit line:
#   TSFM_CLUSTER TSFM_SUBMISSION TSFM_RELEASE TSFM_RELEASE_DIR TSFM_IMAGE TSFM_IMAGE_SHA256
# 1. stage image + code release into the per-node cache (nodecache.sh) and hold shared locks on them;
# 2. run the array runner inside the image (python -m tsfm_adapt.runner.array), forwarding SIGTERM/USR1;
# 3. if the runner died without an end event (segfault, cgroup OOM kill), write one from the shell.
set -uo pipefail
: "${TSFM_RELEASE_DIR:?}" "${TSFM_SUBMISSION:?}" "${TSFM_RELEASE:?}" "${TSFM_IMAGE:?}" "${TSFM_IMAGE_SHA256:?}"
. "$TSFM_RELEASE_DIR/scripts/slurm/lib.sh"
tsfm_env "$TSFM_RELEASE_DIR"
export TSFM_T0=$(date +%s) TSFM_N_GPUS=${SLURM_GPUS_ON_NODE:-1}
TSFM_TIME_LIMIT_S=$(tsfm_time_limit_s); export TSFM_TIME_LIMIT_S
TSFM_GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null | head -1); export TSFM_GPU_NAME
echo "[grid_job] $(date -u +%FT%TZ) host=$(hostname -s) job=$(tsfm_job_key) restart=${SLURM_RESTART_COUNT:-0} gpu='$TSFM_GPU_NAME' limit=${TSFM_TIME_LIMIT_S}s"

CHILD=""
on_term() {
  echo "[grid_job] signal received at $(( $(date +%s) - TSFM_T0 )) s"
  if [[ -n $CHILD ]]; then kill -TERM "$CHILD" 2>/dev/null; wait "$CHILD"
  else tsfm_event sigterm; tsfm_event end sigterm; fi
  exit 143
}
trap on_term TERM INT USR1
fail() { tsfm_event start; tsfm_event end error "\"error\":$(tsfm_json_str "$1")"; echo "[grid_job] $1" >&2; exit 1; }

mkdir -p "$CACHE_ROOT/locks" "$LOCAL_SCRATCH" || fail "cannot create $CACHE_ROOT / $LOCAL_SCRATCH"
NC=$TSFM_RELEASE_DIR/scripts/slurm/nodecache.sh
SIF=$(bash "$NC" file env "$TSFM_IMAGE_SHA256" "$NAS_ROOT/envs/$TSFM_IMAGE" "$TSFM_IMAGE_SHA256") || fail "image staging failed"
cache_hold env "$TSFM_IMAGE_SHA256"
CODE=$(bash "$NC" dir code "$TSFM_RELEASE" "$TSFM_RELEASE_DIR") || fail "code staging failed"
cache_hold code "$TSFM_RELEASE"
COMPILE=$(bash "$NC" mkdir compile "${TSFM_IMAGE_SHA256:0:16}-$(printf '%s' "$TSFM_GPU_NAME" | tr -c 'A-Za-z0-9' _)")

# Clean environment inside the image: only these variables pass (host HF_HUB_CACHE, venv paths etc. must not).
ENVF=$LOCAL_SCRATCH/jobs/$(tsfm_job_key)/apptainer.env
envline() { local v=$2; v=${v//\\/\\\\}; v=${v//\"/\\\"}; v=${v//\$/\\\$}; v=${v//\`/\\\`}; printf '%s="%s"\n' "$1" "$v"; }
mkdir -p "$(dirname "$ENVF")"
{
  env | grep -E '^(SLURM_[A-Z_]+|CUDA_VISIBLE_DEVICES|TSFM_(CLUSTER|SUBMISSION|RELEASE|RELEASE_DIR|IMAGE|IMAGE_SHA256|T0|N_GPUS|TIME_LIMIT_S|GPU_NAME|EXECUTOR_MODULE|CACHE_MAX_GB|SMOKE_[A-Z]+))=' |
    while IFS='=' read -r k v; do envline "$k" "$v"; done
  while (( $# )); do envline "$1" "$2"; shift 2; done < /dev/null
} > /dev/null
{
  env | grep -E '^(SLURM_[A-Z_]+|CUDA_VISIBLE_DEVICES|TSFM_(CLUSTER|SUBMISSION|RELEASE|RELEASE_DIR|IMAGE|IMAGE_SHA256|T0|N_GPUS|TIME_LIMIT_S|GPU_NAME|EXECUTOR_MODULE|CACHE_MAX_GB|SMOKE_[A-Z]+))=' |
    while IFS='=' read -r k v; do envline "$k" "$v"; done
  set -- NAS_ROOT "$NAS_ROOT" CACHE_ROOT "$CACHE_ROOT" LOCAL_SCRATCH "$LOCAL_SCRATCH" \
    PYTHONPATH "$CODE/src" TSFM_REPO "$CODE" TSFM_CODE_HASH "$TSFM_RELEASE" HF_HUB_OFFLINE 1 \
    TRITON_CACHE_DIR "$COMPILE/triton" TORCHINDUCTOR_CACHE_DIR "$COMPILE/inductor" \
    OMP_NUM_THREADS "${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED 1
  while (( $# )); do envline "$1" "$2"; shift 2; done
} > "$ENVF"

apptainer exec --nv --cleanenv --env-file "$ENVF" -B "$NAS_ROOT" -B "$CACHE_ROOT" -B "$LOCAL_SCRATCH" \
  "$SIF" python -m tsfm_adapt.runner.array --submission "$TSFM_SUBMISSION" &
CHILD=$!
wait "$CHILD"; RC=$?
CHILD=""
if [[ $RC -ne 0 ]]; then
  tsfm_event start; tsfm_event end error "\"error\":\"runner exit code $RC\""  # no-ops if the runner wrote them
fi
echo "[grid_job] $(date -u +%FT%TZ) exit $RC after $(( $(date +%s) - TSFM_T0 )) s"
exit "$RC"
