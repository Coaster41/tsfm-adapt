#!/bin/bash
# Shared helpers for the sbatch templates (sourced). Host side only: bash + coreutils + flock + apptainer.
# Contract for status files: docs/CONTRACTS.md §5 (src/tsfm_adapt/contracts/status.py).

tsfm_env() {  # REPO_DIR -> exports the cluster's settings
  local repo=$1
  set -a; . "$repo/configs/cluster/${TSFM_CLUSTER:-$(tsfm_detect_cluster)}.env"; set +a
}

tsfm_detect_cluster() {
  case $(hostname -s) in markov*) echo markov2 ;; denali*) echo denali ;; *) echo "${TSFM_CLUSTER:?set TSFM_CLUSTER}" ;; esac
}

tsfm_job_key() {
  if [[ -n ${SLURM_ARRAY_JOB_ID:-} ]]; then echo "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"; else echo "${SLURM_JOB_ID:-local-$$}"; fi
}

tsfm_json_str() { local s=${1//\\/\\\\}; s=${s//\"/\\\"}; printf '"%s"' "$s"; }

# Write a job event without Python (used before the image is up, and by the SIGTERM fallback).
# O_EXCL via noclobber: an event file is never rewritten (CONTRACTS §5). Extra JSON may be passed as $3.
# Packed slots (TSFM_PACK > 1): pass the slot as $4; key <array>_<element>.p<slot>, bundle = element*pack+slot.
tsfm_event() {  # event exit_reason [extra-json-fields] [slot]
  local ev=$1 reason=${2:-} extra=${3:-} slot=${4:-0} pack=${TSFM_PACK:-1}
  local key; key=$(tsfm_job_key)
  local bundle=${SLURM_ARRAY_TASK_ID:-}
  if (( pack > 1 )); then key+=".p$slot"; bundle=$(( ${SLURM_ARRAY_TASK_ID:-0} * pack + slot )); fi
  local r=${SLURM_RESTART_COUNT:-0}
  local d="$NAS_ROOT/status/jobs/$TSFM_CLUSTER/$key"
  mkdir -p "$d"
  local body
  body=$(printf '{"schema_version":1,"event":"%s","utc":"%s","cluster":"%s","host":"%s","job_key":"%s","slurm_job_id":"%s","array_job_id":"%s","array_task_id":"%s","restart_count":%s,"submission":"%s","bundle":"%s","gpu_name":"%s","n_gpus":%s,"time_limit_s":%s,"source":"shell"' \
    "$ev" "$(date -u +%FT%T+00:00)" "$TSFM_CLUSTER" "$(hostname -s)" "$key" "${SLURM_JOB_ID:-}" "${SLURM_ARRAY_JOB_ID:-}" \
    "${SLURM_ARRAY_TASK_ID:-}" "$r" "${TSFM_SUBMISSION:-}" "$bundle" "${TSFM_GPU_NAME:-}" \
    "${TSFM_N_GPUS:-1}" "${TSFM_TIME_LIMIT_S:-0}")
  if [[ $ev == end ]]; then
    local el=$(( $(date +%s) - ${TSFM_T0:-$(date +%s)} ))
    body+=$(printf ',"exit_reason":"%s","elapsed_s":%s,"gpu_seconds":%s,"runs":{}' "$reason" "$el" "$(( el * ${TSFM_N_GPUS:-1} / pack ))")
  fi
  body+=$(printf ',"pack":%s,"pack_slot":%s' "$pack" "$slot")
  [[ -n $extra ]] && body+=",$extra"
  body+="}"
  ( set -o noclobber; printf '%s\n' "$body" > "$d/$ev-r$r.json" ) 2>/dev/null || return 0
}

# Hold a shared lock on a node-cache entry for the rest of the job (protects it from eviction/gc).
cache_hold() {  # kind key
  local fd
  exec {fd}>"$CACHE_ROOT/locks/$1@$2.lock"
  flock -s "$fd"
}

# Slurm time limit of this job in seconds (squeue is on compute nodes; fall back to TSFM_TIME_LIMIT_S).
tsfm_time_limit_s() {
  local tl; tl=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null | head -1)
  [[ -z $tl || $tl == UNLIMITED || $tl == INVALID ]] && { echo "${TSFM_TIME_LIMIT_S:-0}"; return; }
  local d=0 h=0 m=0 s=0
  [[ $tl == *-* ]] && { d=${tl%%-*}; tl=${tl#*-}; }
  IFS=: read -r a b c <<<"$tl"
  if [[ -n $c ]]; then h=$a; m=$b; s=$c; elif [[ -n $b ]]; then m=$a; s=$b; else m=$a; fi
  echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s ))
}
