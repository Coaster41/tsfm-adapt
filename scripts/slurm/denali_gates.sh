#!/bin/bash
# Body of a Denali STEP 1 gates task (exec'd by denali_gates.sbatch). Host side: bash, coreutils, flock,
# apptainer (+ scontrol for the preemption test). Exported by the submit line:
#   TSFM_CLUSTER TSFM_SUBMISSION TSFM_RELEASE TSFM_RELEASE_DIR TSFM_IMAGE TSFM_IMAGE_SHA256 TSFM_PACK
# Row SLURM_ARRAY_TASK_ID of $NAS_ROOT/jobs/$TSFM_SUBMISSION/gates.tsv says what to run:
#   env | model <m> | data <k> | preempt      (python -m tsfm_adapt.runner.denali_gates, inside the image)
# Runner parts go through the real grid_job.sh -> runner.array -> train's executor with the smoke schedule
# (tsfm_adapt.runner.train_smoke_executor; outputs under $NAS_ROOT/denali/gates/<submission>/, never results/).
# Every task ends with $NAS_ROOT/status/denali_gates/<array_job>_<task name>.json and exits 1 unless it passed.
# Test mode (markov-2 CPU, no Slurm, no apptainer): TSFM_GATES_LOCAL=1 (+ TSFM_GATES_ALLOW_CPU=1).
set -uo pipefail
: "${TSFM_RELEASE_DIR:?}" "${TSFM_SUBMISSION:?}" "${TSFM_RELEASE:?}" "${TSFM_IMAGE:?}" "${TSFM_IMAGE_SHA256:?}"
. "$TSFM_RELEASE_DIR/scripts/slurm/lib.sh"
tsfm_env "$TSFM_RELEASE_DIR"
export TSFM_T0=$(date +%s) TSFM_N_GPUS=${SLURM_GPUS_ON_NODE:-1} TSFM_PACK=1
TSFM_TIME_LIMIT_S=$(tsfm_time_limit_s); export TSFM_TIME_LIMIT_S
TSFM_GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null | head -1); export TSFM_GPU_NAME
LOCAL=${TSFM_GATES_LOCAL:-0}
IDX=${SLURM_ARRAY_TASK_ID:?array task id}
KEY=$(tsfm_job_key); export TSFM_JOB_KEY=$KEY
RESTART=${SLURM_RESTART_COUNT:-0}
JOBS=$NAS_ROOT/jobs/$TSFM_SUBMISSION
ROW=$(awk -F'\t' -v i="$IDX" '$1 == i' "$JOBS/gates.tsv")
IFS=$'\t' read -r _ KIND ARG NAME <<<"$ROW"
[[ $ARG == - ]] && ARG=
OUTD=$NAS_ROOT/status/denali_gates; mkdir -p "$OUTD"
RES=$OUTD/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${NAME:-t$IDX}.json
GROOT=$NAS_ROOT/denali/gates/$TSFM_SUBMISSION
WORK=$LOCAL_SCRATCH/gates/$KEY/r$RESTART
mkdir -p "$WORK" "$GROOT" "$CACHE_ROOT/locks" 2>/dev/null
ERRS=()
PARTS=()
echo "[gates] $(date -u +%FT%TZ) host=$(hostname -s) key=$KEY restart=$RESTART task=$IDX kind=$KIND arg=$ARG gpu='$TSFM_GPU_NAME' limit=${TSFM_TIME_LIMIT_S}s"

shell_json() {  # last resort when the image cannot run: a result file without Python
  local msg; msg=$(printf '%s; ' "${ERRS[@]}")
  printf '{"schema":"denali_gates/1","task":%s,"name":"%s","kind":"%s","arg":"%s","host":"%s","slurm_job_id":"%s","restart_count":%s,"utc":"%s","pass":false,"shell_errors":%s,"parts":{}}\n' \
    "$IDX" "$NAME" "$KIND" "$ARG" "$(hostname -s)" "${SLURM_JOB_ID:-}" "$RESTART" "$(date -u +%FT%TZ)" "$(tsfm_json_str "$msg")" > "$RES.tmp" && mv "$RES.tmp" "$RES"
  echo "[gates] FAIL (shell): $msg -> $RES" >&2
}
[[ -n $KIND ]] || { ERRS+=("task $IDX not in $JOBS/gates.tsv"); shell_json; exit 1; }

CHILD=
on_term() {
  echo "[gates] signal at $(( $(date +%s) - TSFM_T0 )) s (restart $RESTART)"
  [[ -n $CHILD ]] && { kill -TERM "$CHILD" 2>/dev/null; wait "$CHILD"; }
  exit 143
}
trap on_term TERM INT USR1

# ---- image + code (node cache), clean env for apptainer
if [[ $LOCAL == 1 ]]; then
  CODE=$TSFM_RELEASE_DIR
  py() { env PYTHONPATH="$CODE/src" TSFM_REPO="$CODE" TSFM_CODE_HASH="$TSFM_RELEASE" "${TSFM_PYTHON:-python}" "$@"; }
else
  NC=$TSFM_RELEASE_DIR/scripts/slurm/nodecache.sh
  T=$(date +%s)
  SIF=$(bash "$NC" file env "$TSFM_IMAGE_SHA256" "$NAS_ROOT/envs/$TSFM_IMAGE" "$TSFM_IMAGE_SHA256") || { ERRS+=("image staging failed"); shell_json; exit 1; }
  echo "[gates] image staged in $(( $(date +%s) - T )) s: $SIF"
  cache_hold env "$TSFM_IMAGE_SHA256"
  CODE=$(bash "$NC" dir code "$TSFM_RELEASE" "$TSFM_RELEASE_DIR") || { ERRS+=("code staging failed"); shell_json; exit 1; }
  cache_hold code "$TSFM_RELEASE"
  ENVF=$WORK/apptainer.env
  envline() { local v=$2; v=${v//\\/\\\\}; v=${v//\"/\\\"}; v=${v//\$/\\\$}; v=${v//\`/\\\`}; printf '%s="%s"\n' "$1" "$v"; }
  {
    env | grep -E '^(SLURM_[A-Z_]+|CUDA_VISIBLE_DEVICES|CUDA_LAUNCH_BLOCKING|CUBLAS_WORKSPACE_CONFIG|NUMPY_MADVISE_HUGEPAGE|MALLOC_(MMAP|TRIM)_THRESHOLD_|PYTORCH_NO_CUDA_MEMORY_CACHING|TORCH_SHOW_CPP_STACKTRACES|TSFM_GATES_[A-Z0-9_]+|TSFM_(CLUSTER|SUBMISSION|RELEASE|RELEASE_DIR|IMAGE|IMAGE_SHA256|T0|N_GPUS|TIME_LIMIT_S|GPU_NAME|JOB_KEY|IMAGE_SHA256_STAGED))=' |
      while IFS='=' read -r k v; do envline "$k" "$v"; done
    set -- NAS_ROOT "$NAS_ROOT" CACHE_ROOT "$CACHE_ROOT" LOCAL_SCRATCH "$LOCAL_SCRATCH" HF_HOME "$NAS_ROOT/hf_cache" \
      HF_HUB_CACHE "$NAS_ROOT/hf_cache" HF_HUB_OFFLINE 1 PYTHONPATH "$CODE/src" TSFM_REPO "$CODE" \
      TSFM_CODE_HASH "$TSFM_RELEASE" OMP_NUM_THREADS "${SLURM_CPUS_PER_TASK:-16}" PYTHONUNBUFFERED 1
    while (( $# )); do envline "$1" "$2"; shift 2; done
  } > "$ENVF"
  py() { apptainer exec --nv --cleanenv --env-file "$ENVF" -B "$NAS_ROOT" -B "$CACHE_ROOT" -B "$LOCAL_SCRATCH" "$SIF" python "$@"; }
fi
gates() { py -m tsfm_adapt.runner.denali_gates "$@"; }

# Runner part: the real grid body (staging, runner.array, executor, events, heartbeat), smoke schedule.
runner() {  # smoke_root steps
  export TSFM_EXECUTOR_MODULE=tsfm_adapt.runner.train_smoke_executor TSFM_SMOKE_ROOT=$1 TSFM_SMOKE_STEPS=$2
  if [[ $LOCAL == 1 ]]; then  # a simple command, so $! is the runner itself (signals reach it)
    env PYTHONPATH="$CODE/src" TSFM_REPO="$CODE" TSFM_CODE_HASH="$TSFM_RELEASE" "${TSFM_PYTHON:-python}" \
      -m tsfm_adapt.runner.array --submission "$TSFM_SUBMISSION" --task "$IDX" --no-stage &
  else
    bash "$TSFM_RELEASE_DIR/scripts/slurm/grid_job.sh" &
  fi
  CHILD=$!; wait "$CHILD"; local rc=$?; CHILD=
  return $rc
}

part() { [[ -s $2 ]] && PARTS+=(--part "$1=$2") || ERRS+=("$1: no result file ($3)"); }

case $KIND in
  env)
    nvidia-smi || ERRS+=("nvidia-smi failed")
    Q=$(nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader 2>&1 | head -1)
    echo "[gates] nvidia-smi: $Q"
    if [[ $LOCAL != 1 ]]; then
      S=$(sha256sum "$SIF" | cut -c1-64); export TSFM_IMAGE_SHA256_STAGED=$S
      echo "TSFM_IMAGE_SHA256_STAGED=\"$S\"" >> "$ENVF"
      [[ $S == "$TSFM_IMAGE_SHA256" ]] || ERRS+=("staged image sha256 $S != $TSFM_IMAGE_SHA256")
    fi
    printf '{"pass":%s,"nvidia_smi":%s}\n' "$([[ $Q == *Blackwell* || $Q == *6000* ]] && echo true || echo false)" "$(tsfm_json_str "$Q")" > "$WORK/nvsmi.json"
    part nvsmi "$WORK/nvsmi.json" "nvidia-smi"
    py "$CODE/scripts/slurm/check_env.py" "$WORK/env.json"; rc=$?
    part env "$WORK/env.json" "check_env rc=$rc"
    ;;
  model)
    gates model --model "$ARG" --out "$WORK/model.json" --work "$WORK" ${TSFM_GATES_ALLOW_CPU:+--allow-cpu} ${TSFM_GATES_PARTS:+--parts $TSFM_GATES_PARTS} ${TSFM_GATES_DET_STEPS:+--det-steps $TSFM_GATES_DET_STEPS}; rc=$?
    part gates "$WORK/model.json" "gates rc=$rc"
    runner "$GROOT/smoke/$NAME" "${TSFM_GATES_SMOKE_STEPS:-50}" || ERRS+=("runner exit $?")
    gates verify --submission "$TSFM_SUBMISSION" --task "$IDX" --smoke-root "$GROOT/smoke/$NAME" --out "$WORK/verify.json"; rc=$?
    part mini_cell "$WORK/verify.json" "verify rc=$rc"
    ;;
  data)
    runner "$GROOT/smoke/$NAME" "${TSFM_GATES_SMOKE_STEPS:-50}" || ERRS+=("runner exit $?")
    gates verify --submission "$TSFM_SUBMISSION" --task "$IDX" --smoke-root "$GROOT/smoke/$NAME" --out "$WORK/verify.json"; rc=$?
    part data_smoke "$WORK/verify.json" "verify rc=$rc"
    ;;
  preempt)
    # Phase 1 (no marker for this job key): run the cell, kill it mid-cell once the first training run has
    # published (scontrol requeue of this array task; if refused, SIGTERM + in-allocation restart).
    # Phase 2: finish it (runner skips DONE runs, restarts the interrupted one from step 0), run the
    # uninterrupted reference in its own root, compare all outputs bit for bit.
    STEPS=${TSFM_GATES_PREEMPT_STEPS:-600}
    PRE=$GROOT/preempt/$KEY; B=$PRE/interrupted; A=$PRE/reference; MODE=$PRE/requeue_mode
    mkdir -p "$PRE"
    if [[ ! -e $PRE/killed ]]; then
      runner_bg() { export TSFM_EXECUTOR_MODULE=tsfm_adapt.runner.train_smoke_executor TSFM_SMOKE_ROOT=$B TSFM_SMOKE_STEPS=$STEPS
        if [[ $LOCAL == 1 ]]; then env PYTHONPATH="$CODE/src" TSFM_REPO="$CODE" TSFM_CODE_HASH="$TSFM_RELEASE" \
          "${TSFM_PYTHON:-python}" -m tsfm_adapt.runner.array --submission "$TSFM_SUBMISSION" --task "$IDX" --no-stage &
        else bash "$TSFM_RELEASE_DIR/scripts/slurm/grid_job.sh" & fi; CHILD=$!; }
      runner_bg
      until compgen -G "$B/results/runs/*/*/*__s0__*/DONE.json" > /dev/null; do
        sleep 5; kill -0 "$CHILD" 2>/dev/null || break
      done
      sleep "${TSFM_GATES_KILL_DELAY:-20}"
      if kill -0 "$CHILD" 2>/dev/null; then
        date -u +%FT%TZ > "$PRE/killed"
        if [[ $LOCAL != 1 ]] && scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; then
          echo slurm_requeue > "$MODE"
          echo "[gates] requeue requested; waiting for Slurm's SIGTERM"
          wait "$CHILD"; sleep 900; ERRS+=("requeue requested but the job was not stopped within 15 min")
        else
          echo simulated_restart > "$MODE"
          echo "[gates] scontrol requeue unavailable/refused: SIGTERM + in-allocation restart (restart count +1)"
          kill -TERM "$CHILD"; wait "$CHILD"; CHILD=
          export SLURM_RESTART_COUNT=$(( RESTART + 1 ))
          [[ $LOCAL != 1 ]] && sed -i "s/^SLURM_RESTART_COUNT=.*/SLURM_RESTART_COUNT=\"$SLURM_RESTART_COUNT\"/" "$ENVF"
        fi
      else
        wait "$CHILD"; CHILD=
        ERRS+=("cell finished before the kill point: raise TSFM_GATES_PREEMPT_STEPS")
      fi
    fi
    if (( ${#ERRS[@]} == 0 )); then
      runner "$B" "$STEPS" || ERRS+=("runner (after restart) exit $?")
      gates preempt-ref --submission "$TSFM_SUBMISSION" --task "$IDX" --smoke-root "$A" --local-root "$WORK/reflocal" --steps "$STEPS" || ERRS+=("reference run exit $?")
      gates preempt-compare --ref "$A" --interrupted "$B" --mode-file "$MODE" --out "$WORK/preempt.json"; rc=$?
      part preempt "$WORK/preempt.json" "compare rc=$rc"
      gates verify --submission "$TSFM_SUBMISSION" --task "$IDX" --smoke-root "$B" --out "$WORK/verify.json"; rc=$?
      part preempt_outputs "$WORK/verify.json" "verify rc=$rc"
    fi
    ;;
  *) ERRS+=("unknown kind $KIND") ;;
esac

SE=()
for e in "${ERRS[@]}"; do SE+=(--shell-error "$e"); done
gates finalize --task "$IDX" --name "$NAME" --kind "$KIND" --arg "$ARG" "${PARTS[@]}" "${SE[@]}" --out "$RES"; RC=$?
[[ -s $RES ]] || { ERRS+=("finalize failed rc=$RC"); shell_json; RC=1; }
echo "[gates] $(date -u +%FT%TZ) $NAME exit $RC after $(( $(date +%s) - TSFM_T0 )) s"
exit "$RC"
