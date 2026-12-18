#!/bin/bash
# Body of every grid array task, host side (exec'd by grid_denali.sbatch / grid_markov2.sbatch).
# Needs only bash, coreutils, flock and apptainer on the node. Exported by the submit line:
#   TSFM_CLUSTER TSFM_SUBMISSION TSFM_RELEASE TSFM_RELEASE_DIR TSFM_IMAGE TSFM_IMAGE_SHA256
# 1. stage image + code release into the per-node cache (nodecache.sh) and hold shared locks on them;
# 2. run the array runner inside the image (python -m tsfm_adapt.runner.array), forwarding SIGTERM/USR1;
# 3. if the runner died without an end event (segfault, cgroup OOM kill), write one from the shell.
# GPU packing (TSFM_PACK=k > 1, markov-2): k runner processes share the GPU; slot s runs task element*k+s
# (slots past the last task exit at once). Signals go to every slot.
set -uo pipefail
: "${TSFM_RELEASE_DIR:?}" "${TSFM_SUBMISSION:?}" "${TSFM_RELEASE:?}" "${TSFM_IMAGE:?}" "${TSFM_IMAGE_SHA256:?}"
. "$TSFM_RELEASE_DIR/scripts/slurm/lib.sh"
tsfm_env "$TSFM_RELEASE_DIR"
export TSFM_T0=$(date +%s) TSFM_N_GPUS=${SLURM_GPUS_ON_NODE:-1}
TSFM_TIME_LIMIT_S=$(tsfm_time_limit_s); export TSFM_TIME_LIMIT_S
TSFM_GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null | head -1); export TSFM_GPU_NAME
echo "[grid_job] $(date -u +%FT%TZ) host=$(hostname -s) job=$(tsfm_job_key) restart=${SLURM_RESTART_COUNT:-0} gpu='$TSFM_GPU_NAME' limit=${TSFM_TIME_LIMIT_S}s"

PACK=${TSFM_PACK:-1}; export TSFM_PACK=$PACK
N_TASKS=$(grep -o '"n_tasks": *[0-9]*' "$NAS_ROOT/jobs/$TSFM_SUBMISSION/submission.json" | grep -o '[0-9]*$')
SLOTS=()
for (( s = 0; s < PACK; s++ )); do
  # n_tasks unknown: start every slot (the runner exits at once for a task past the end)
  (( ${SLURM_ARRAY_TASK_ID:-0} * PACK + s < ${N_TASKS:-1000000} )) && SLOTS+=("$s")
done
CHILDREN=()
on_term() {
  echo "[grid_job] signal received at $(( $(date +%s) - TSFM_T0 )) s"
  if (( ${#CHILDREN[@]} )); then kill -TERM "${CHILDREN[@]}" 2>/dev/null; wait "${CHILDREN[@]}"
  else for s in "${SLOTS[@]}"; do tsfm_event sigterm "" "" "$s"; tsfm_event end sigterm "" "$s"; done; fi
  exit 143
}
trap on_term TERM INT USR1
fail() {
  for s in "${SLOTS[@]}"; do tsfm_event start "" "" "$s"; tsfm_event end error "\"error\":$(tsfm_json_str "$1")" "$s"; done
  echo "[grid_job] $1" >&2; exit 1
}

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
# The cuBLAS workspace and the host-memory settings (numpy huge-page advice off, glibc heap reuse) pass only on
# Denali (denali.env, docs/DENALI_GPU_NOTES.md); elsewhere run.py's ':4096:8' and the defaults apply, whatever the
# submitting shell had set.
[[ ${TSFM_CLUSTER:-} == denali ]] || unset CUBLAS_WORKSPACE_CONFIG NUMPY_MADVISE_HUGEPAGE MALLOC_MMAP_THRESHOLD_ MALLOC_TRIM_THRESHOLD_
{
  env | grep -E '^(SLURM_[A-Z_]+|CUDA_VISIBLE_DEVICES|CUBLAS_WORKSPACE_CONFIG|NUMPY_MADVISE_HUGEPAGE|MALLOC_(MMAP|TRIM)_THRESHOLD_|TSFM_(CLUSTER|SUBMISSION|RELEASE|RELEASE_DIR|IMAGE|IMAGE_SHA256|T0|N_GPUS|TIME_LIMIT_S|GPU_NAME|EXECUTOR_MODULE|CACHE_MAX_GB|PACK|SMOKE_[A-Z]+))=' |
    while IFS='=' read -r k v; do envline "$k" "$v"; done
  set -- NAS_ROOT "$NAS_ROOT" CACHE_ROOT "$CACHE_ROOT" LOCAL_SCRATCH "$LOCAL_SCRATCH" \
    PYTHONPATH "$CODE/src" TSFM_REPO "$CODE" TSFM_CODE_HASH "$TSFM_RELEASE" HF_HUB_OFFLINE 1 \
    TRITON_CACHE_DIR "$COMPILE/triton" TORCHINDUCTOR_CACHE_DIR "$COMPILE/inductor" \
    OMP_NUM_THREADS "$(( ${SLURM_CPUS_PER_TASK:-8} / PACK > 0 ? ${SLURM_CPUS_PER_TASK:-8} / PACK : 1 ))" PYTHONUNBUFFERED 1
  while (( $# )); do envline "$1" "$2"; shift 2; done
} > "$ENVF"

declare -A SLOT_OF
for s in "${SLOTS[@]}"; do
  apptainer exec --nv --cleanenv --env-file "$ENVF" -B "$NAS_ROOT" -B "$CACHE_ROOT" -B "$LOCAL_SCRATCH" \
    "$SIF" python -m tsfm_adapt.runner.array --submission "$TSFM_SUBMISSION" \
    --task $(( ${SLURM_ARRAY_TASK_ID:-0} * PACK + s )) --slot "$s" &
  CHILDREN+=($!); SLOT_OF[$!]=$s
done
RC=0
for pid in "${CHILDREN[@]}"; do
  wait "$pid"; rc=$?
  if [[ $rc -ne 0 ]]; then
    RC=$rc; s=${SLOT_OF[$pid]}
    tsfm_event start "" "" "$s"; tsfm_event end error "\"error\":\"runner exit code $rc\"" "$s"  # no-ops if the runner wrote them
  fi
done
CHILDREN=()
echo "[grid_job] $(date -u +%FT%TZ) exit $RC after $(( $(date +%s) - TSFM_T0 )) s"
exit "$RC"
