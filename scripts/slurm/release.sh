#!/bin/bash
# Release step (D7): publish the committed code of HEAD to $NAS_ROOT/releases/<git-sha>/ (immutable).
# Jobs run only from a release (code hash = this sha). A new release during the grid needs Coen's sign-off
# and a deviation-log entry.
#
#   scripts/slurm/release.sh            # from a clean checkout; prints the release dir
#
# Content: `git archive HEAD` of src/ configs/ scripts/ container/ tests/ data/ pyproject.toml (no results/, docs/),
# plus RELEASE.json and SHA256SUMS (checked by nodecache.sh when a node stages the release).
set -euo pipefail
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
. "$REPO/scripts/slurm/lib.sh"; tsfm_env "$REPO"
cd "$REPO"
if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
  echo "refusing: uncommitted changes to tracked files (a release is a commit)" >&2; git status --short >&2; exit 1
fi
SHA=$(git rev-parse HEAD)
DEST=$NAS_ROOT/releases/$SHA
if [[ -f $DEST/RELEASE.json ]]; then echo "$DEST"; exit 0; fi
TMP=$NAS_ROOT/releases/.partial-$SHA-$$
mkdir -p "$TMP"
PATHS=(src configs scripts container tests pyproject.toml)
[[ -n $(git ls-files data) ]] && PATHS+=(data)
git archive "$SHA" -- "${PATHS[@]}" | tar -x -C "$TMP"
NFILES=$(find "$TMP" -type f | wc -l); BYTES=$(du -sb "$TMP" | cut -f1)
printf '{"sha":"%s","created_utc":"%s","branch":"%s","subject":%s,"files":%s,"bytes":%s,"host":"%s"}\n' \
  "$SHA" "$(date -u +%FT%TZ)" "$(git rev-parse --abbrev-ref HEAD)" "$(tsfm_json_str "$(git log -1 --format=%s)")" \
  "$NFILES" "$BYTES" "$(hostname -s)" > "$TMP/RELEASE.json"
(cd "$TMP" && find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum > SHA256SUMS)
chmod -R a-w "$TMP"/* 2>/dev/null || true
mv "$TMP" "$DEST"
echo "$DEST"
