#!/bin/bash
# Per-node content-addressed cache (A6 / brief "Execution"). Bash + coreutils + flock only, so it runs
# on the host before the image is available. Root: $CACHE_ROOT (Denali: node-local /srv/disk00/$USER/tsfm-cache).
#
#   nodecache.sh file <kind> <key> <src_file> [sha256]   stage one file      -> prints the local path
#   nodecache.sh dir  <kind> <key> <src_dir>             stage a directory   -> prints the local path
#   nodecache.sh mkdir <kind> <key>                      job-written dir (compile caches) -> path
#   nodecache.sh check <kind> <key>                      0 if READY and the quick check passes
#   nodecache.sh gc [keep_per_kind]                      drop old entries (not in use) beyond the newest N
#
# In use = a shared flock on $CACHE_ROOT/locks/<kind>@<key>.lock, held by the job for its lifetime
# (scripts/slurm/lib.sh: cache_hold). Eviction and gc only take entries whose lock they get exclusively.
#
# Layout: $CACHE_ROOT/<kind>/<key>/{data | <tree>}  + .../MANIFEST (size sha256 path; L target path) + READY
# - key is a content hash (sif sha256, HF revision, frozen-manifest sha, git sha, env sha) chosen by the caller.
# - fill under flock on a local lock file; copy into a temp dir, hash the source stream while copying
#   (tee) and the local copy afterwards, compare (and compare to the given sha256 / SHA256SUMS if any),
#   write MANIFEST, rename into place, write READY last.
# - purge-safe: READY is never trusted alone. Each use re-checks every MANIFEST entry exists with its size
#   (one stat per file); a mismatch refills. Every file is touched on use (30-day-idle purge on Denali).
# - bounded: before a fill, evict least-recently-used READY entries (lock free, not the one being filled)
#   until free space >= need + reserve and total <= TSFM_CACHE_MAX_GB (or _BYTES).
set -euo pipefail
: "${CACHE_ROOT:?CACHE_ROOT not set (source configs/cluster/<cluster>.env)}"
LOCK_WAIT=${TSFM_CACHE_LOCK_WAIT:-3600}
MAX_BYTES=${TSFM_CACHE_MAX_BYTES:-$(( ${TSFM_CACHE_MAX_GB:-2000} * 1024**3 ))}
RESERVE_BYTES=${TSFM_CACHE_RESERVE_BYTES:-$(( ${TSFM_CACHE_RESERVE_GB:-50} * 1024**3 ))}
log() { echo "[nodecache $(date -u +%T)] $*" >&2; }
die() { log "ERROR: $*"; exit 1; }
# Any other failure under set -e is logged too (214725_2 died silently; functions/subshells inherit via -E).
set -E
trap 'rc=$?; log "ERROR: exit $rc at line $LINENO: $BASH_COMMAND"' ERR

entry() { echo "$CACHE_ROOT/$1/$2"; }
lockf() { mkdir -p "$CACHE_ROOT/locks"; echo "$CACHE_ROOT/locks/$1@$2.lock"; }
valid_tok() { [[ $1 =~ ^[A-Za-z0-9._-]+$ ]] || die "bad token '$1'"; }

quick_check() {  # entry dir -> 0 if READY + every manifest entry present with its size
  local d=$1 size sha path tgt
  [[ -f $d/READY && -f $d/MANIFEST ]] || return 1
  while read -r size sha path; do
    if [[ $size == L ]]; then
      tgt=$sha; [[ -L $d/$path && $(readlink "$d/$path") == "$tgt" ]] || return 1
    else
      [[ -f $d/$path && $(stat -c %s "$d/$path") == "$size" ]] || return 1
    fi
  done < "$d/MANIFEST"
}

touch_all() {  # refresh mtimes so idle purges and our LRU see the entry as used
  local d=$1
  find "$d" -xdev \( -type f -o -type d \) -exec touch -c -m {} + 2>/dev/null || true
}

copy_verify() {  # src dst -> prints sha256; fails on mismatch
  local src=$1 dst=$2 a b
  a=$(tee "$dst" < "$src" | sha256sum | cut -c1-64)
  b=$(sha256sum "$dst" | cut -c1-64)
  [[ $a == "$b" ]] || die "copy mismatch $src"
  echo "$a"
}

ensure_space() {  # need_bytes current_entry
  local need=$1 keep=$2 avail used cand
  while :; do
    avail=$(df -B1 --output=avail "$CACHE_ROOT" | tail -1)
    # A concurrent fill on the node renames/removes its .tmp dir while du walks the cache: du still prints the total
    # but exits 1, which under pipefail + set -e killed this script silently (214725_2, denali-1, 12-18).
    used=$(du -sb --exclude=locks "$CACHE_ROOT" 2>/dev/null | cut -f1) || true
    used=${used:-0}
    if (( avail >= need + RESERVE_BYTES )) && (( used + need <= MAX_BYTES )); then return 0; fi
    cand=""
    while read -r _ r; do
      local e; e=$(dirname "$r")
      [[ $e == "$keep" ]] && continue
      local k; k=$(basename "$(dirname "$e")")@$(basename "$e")
      exec {fd}>"$CACHE_ROOT/locks/$k.lock"
      if flock -n "$fd"; then cand=$e; log "evict $e"; rm -rf "$e"; flock -u "$fd"; exec {fd}>&-; break; fi
      exec {fd}>&-
    done < <(find "$CACHE_ROOT" -mindepth 3 -maxdepth 3 -name READY -printf '%T@ %p\n' 2>/dev/null | sort -n)
    [[ -n $cand ]] || die "no space: need $need bytes, avail $avail, nothing evictable"
  done
}

fill() {  # mode kind key src [sha]
  local mode=$1 kind=$2 key=$3 src=$4 want=${5:-}
  valid_tok "$kind"; valid_tok "$key"
  local d; d=$(entry "$kind" "$key")
  local lf; lf=$(lockf "$kind" "$key")
  exec {LFD}>"$lf"
  # fast path under a shared lock (jobs using the entry hold it shared too, so readers never block)
  flock -s -w "$LOCK_WAIT" "$LFD" || die "lock timeout $lf"
  if ! quick_check "$d"; then
    flock -u "$LFD"; flock -x -w "$LOCK_WAIT" "$LFD" || die "lock timeout (exclusive) $lf"
  fi
  if quick_check "$d"; then
    touch_all "$d"
  else
    [[ -e $src ]] || die "source missing: $src"
    local need; need=$(du -sbL "$src" | cut -f1)
    ensure_space "$need" "$d"
    rm -rf "$d"
    local tmp="$CACHE_ROOT/$kind/.tmp-$key-$$"
    rm -rf "$tmp"; mkdir -p "$tmp"
    local t0=$SECONDS
    if [[ $mode == file ]]; then
      local h; h=$(copy_verify "$src" "$tmp/data")
      [[ -z $want || $h == "$want" ]] || die "sha256 $h != expected $want for $src"
      printf '%s %s %s\n' "$(stat -c %s "$tmp/data")" "$h" data > "$tmp/MANIFEST"
    else
      mkdir -p "$tmp/tree"
      : > "$tmp/MANIFEST"
      (cd "$src" && find . -mindepth 1 \( -type d -printf 'd %P\n' \) -o \( -type l -printf 'l %P\n' \) -o \( -type f -printf 'f %P\n' \)) |
      sort -k2 | while read -r t rel; do
        case $t in
          d) mkdir -p "$tmp/tree/$rel" ;;
          l) mkdir -p "$(dirname "$tmp/tree/$rel")"; ln -s "$(readlink "$src/$rel")" "$tmp/tree/$rel"
             printf 'L %s %s\n' "$(readlink "$src/$rel")" "tree/$rel" >> "$tmp/MANIFEST" ;;
          f) mkdir -p "$(dirname "$tmp/tree/$rel")"
             h=$(copy_verify "$src/$rel" "$tmp/tree/$rel")
             printf '%s %s %s\n' "$(stat -c %s "$tmp/tree/$rel")" "$h" "tree/$rel" >> "$tmp/MANIFEST" ;;
        esac
      done
      if [[ -f $src/SHA256SUMS ]]; then  # optional publisher checksums: every listed file must match
        (cd "$tmp/tree" && sha256sum --quiet -c SHA256SUMS) || die "SHA256SUMS mismatch for $src"
      fi
    fi
    mv "$tmp" "$d"
    printf '{"key":"%s","kind":"%s","src":"%s","bytes":%s,"filled_utc":"%s","host":"%s","seconds":%s}\n' \
      "$key" "$kind" "$src" "$need" "$(date -u +%FT%TZ)" "$(hostname -s)" "$((SECONDS - t0))" > "$d/READY.tmp"
    mv "$d/READY.tmp" "$d/READY"
    log "filled $kind/$key ($need bytes, $((SECONDS - t0)) s)"
  fi
  flock -u "$LFD"; exec {LFD}>&-
  if [[ $mode == file ]]; then echo "$d/data"; else echo "$d/tree"; fi
}

case ${1:-} in
  file)  shift; fill file "$@" ;;
  dir)   shift; fill dir "$@" ;;
  mkdir) valid_tok "$2"; valid_tok "$3"; d=$(entry "$2" "$3"); mkdir -p "$d/tree"; touch "$d"; echo "$d/tree" ;;
  check) quick_check "$(entry "$2" "$3")" ;;
  gc)
    keep=${2:-3}
    for kd in "$CACHE_ROOT"/*/; do
      [[ $(basename "$kd") == locks ]] && continue
      find "$kd" -mindepth 2 -maxdepth 2 -name READY -printf '%T@ %h\n' | sort -rn | tail -n +$((keep + 1)) |
      while read -r _ e; do
        k=$(basename "$(dirname "$e")")@$(basename "$e")
        exec {fd}>"$CACHE_ROOT/locks/$k.lock"
        if flock -n "$fd"; then log "gc $e"; rm -rf "$e"; fi
        exec {fd}>&-
      done
      find "$kd" -mindepth 1 -maxdepth 1 -name '.tmp-*' -mmin +1440 -exec rm -rf {} + 2>/dev/null || true
    done ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
