#!/bin/bash
# Build the main-grid Apptainer image (C1/C3) on markov-2 and, with --publish, put it on the NAS.
#
#   container/build.sh            # build into $BUILD_DIR/tsfm.sif
#   container/build.sh --publish  # ... then copy to $NAS_ROOT/envs/tsfm-<sha12>.sif (+ .json) and set envs/CURRENT
#   container/build.sh --publish-only   # publish the last build (after testing it) without rebuilding
#   TSFM_LOCK=requirements.denali.lock BUILD_DIR=... container/build.sh --publish-side
#                                 # a cluster-specific image: published to envs/ but envs/CURRENT untouched
#                                 # (gates/submissions select it with --image); see container/denali_lock.py
#
# Inputs (all pinned): container/requirements.lock (hash-checked `uv pip freeze` of the validated venv),
# ubuntu:24.04 by digest, uv-managed CPython $PYVER, and `git archive` of uni2ts / Kairos / granite-tsfm
# at the commits below (the working trees' uncommitted files are never copied).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
set -a; . "$REPO/configs/cluster/${TSFM_CLUSTER:-markov2}.env"; set +a

PYVER=${PYVER:-3.12.13}
UNI2TS_REPO=${UNI2TS_REPO:-$(dirname "$UNI2TS_SRC")}; UNI2TS_COMMIT=e87a74a
KAIROS_REPO=${KAIROS_REPO:-$KAIROS_SRC};               KAIROS_COMMIT=16eb4b9
GRANITE_REPO=${GRANITE_REPO:-/scratch/ctadler/src_ext/granite-tsfm}; GRANITE_COMMIT=4033eae
UV=${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}
LOCK=$HERE/${TSFM_LOCK:-requirements.lock}  # copied into the image as /opt/env/requirements.lock
[[ -f $LOCK ]] || { echo "no lock $LOCK" >&2; exit 1; }
BUILD_DIR=${BUILD_DIR:-$(dirname "$LOCAL_SCRATCH")/tsfm-build}
STAGE=$BUILD_DIR/stage
export APPTAINER_TMPDIR=$BUILD_DIR/tmp APPTAINER_CACHEDIR=$BUILD_DIR/cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
if [[ ${1:-} != --publish-only ]]; then
rm -rf "$STAGE"; mkdir -p "$STAGE/src_ext"

declare -A FULL
stage_src() {  # name repo short-commit [subdir-check]
  local name=$1 repo=$2 short=$3 full
  full=$(git -C "$repo" rev-parse --verify "$short^{commit}")
  [[ $full == "$short"* ]] || { echo "commit mismatch for $name" >&2; exit 1; }
  mkdir -p "$STAGE/src_ext/$name"
  git -C "$repo" archive "$full" | tar -x -C "$STAGE/src_ext/$name"
  FULL[$name]=$full
}
stage_src uni2ts "$UNI2TS_REPO" $UNI2TS_COMMIT
stage_src kairos "$KAIROS_REPO" $KAIROS_COMMIT
stage_src granite-tsfm "$GRANITE_REPO" $GRANITE_COMMIT
cp "$UV" "$STAGE/uv"
cp "$LOCK" "$STAGE/requirements.lock"; cp "$HERE/requirements.in" "$STAGE/"

cat > "$STAGE/build_info.json" <<EOF
{"built_utc": "$(date -u +%FT%TZ)", "build_host": "$(hostname -s)", "repo_commit": "$(git -C "$REPO" rev-parse HEAD)",
 "python": "$PYVER", "uv": "$("$UV" --version | awk '{print $2}')",
 "base": "$(awk '/^From:/{print $2}' "$HERE/tsfm.def")",
 "lock": "$(basename "$LOCK")", "lock_sha256": "$(sha256sum "$LOCK" | cut -c1-64)",
 "def_sha256": "$(sha256sum "$HERE/tsfm.def" | cut -c1-64)",
 "src_ext": {"uni2ts": "${FULL[uni2ts]}", "kairos": "${FULL[kairos]}", "granite-tsfm": "${FULL[granite-tsfm]}"},
 "timestral": "a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff"}
EOF

apptainer build --force --fakeroot --build-arg STAGE="$STAGE" --build-arg PYVER="$PYVER" \
  "$BUILD_DIR/tsfm.sif" "$HERE/tsfm.def"
fi
SHA=$(sha256sum "$BUILD_DIR/tsfm.sif" | cut -c1-64)
NAME=tsfm-${SHA:0:12}.sif
echo "built $BUILD_DIR/tsfm.sif sha256=$SHA"

if [[ ${1:-} == --publish || ${1:-} == --publish-only || ${1:-} == --publish-side ]]; then
  ENVS=$NAS_ROOT/envs; mkdir -p "$ENVS"
  if [[ ! -f $ENVS/$NAME ]]; then
    cp "$BUILD_DIR/tsfm.sif" "$ENVS/.$NAME.partial"
    [[ $(sha256sum "$ENVS/.$NAME.partial" | cut -c1-64) == "$SHA" ]] || { echo "copy corrupted" >&2; exit 1; }
    mv "$ENVS/.$NAME.partial" "$ENVS/$NAME"
  fi
  python3 - "$STAGE/build_info.json" "$ENVS/${NAME%.sif}.json" "$SHA" "$(stat -c %s "$ENVS/$NAME")" <<'PY'
import json, sys
info = json.load(open(sys.argv[1])); info.update(sha256=sys.argv[3], bytes=int(sys.argv[4]))
json.dump(info, open(sys.argv[2], "w"), indent=1)
PY
  cp "$STAGE/requirements.lock" "$ENVS/${NAME%.sif}.requirements.lock"
  if [[ $1 == --publish-side ]]; then
    echo "published $ENVS/$NAME (envs/CURRENT unchanged)"
  else
    echo "$NAME" > "$ENVS/.CURRENT.tmp" && mv "$ENVS/.CURRENT.tmp" "$ENVS/CURRENT"
    echo "published $ENVS/$NAME (CURRENT)"
  fi
fi
