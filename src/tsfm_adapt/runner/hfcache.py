"""C4: the NAS HF cache with every roster checkpoint at its cached revision, and configs/roster.yaml.

Layout (flat hub layout, as on markov-2, so ``HF_HUB_CACHE = HF_HOME``; Kairos globs
``$HF_HOME/models--*`` directly):

    $NAS_ROOT/hf_cache/models--<org>--<name>/{refs/<ref>, snapshots/<rev>/<file> -> ../../blobs/<id>, blobs/<id>}
    $NAS_ROOT/hf_cache/manifests/<org>--<name>@<rev>.json     {repo, revision, ref, files: {rel: {bytes, sha256}}}

Only the snapshot each model was validated with is copied (the single snapshot in the local cache),
plus the blobs it links to and its ref. Every blob is checked against its content-addressed name
(LFS blobs: sha256; small git blobs: git blob sha1) before the model directory is renamed into place.

    PYTHONPATH=src python -m tsfm_adapt.runner.hfcache sync  --src "$HF_HUB_CACHE"   # the validated local cache
    PYTHONPATH=src python -m tsfm_adapt.runner.hfcache verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

# Roster (spec §1.3). ref = the ref the adapters load (FlowState pins 'r1.1', the rest use 'main').
ROSTER: dict[str, tuple[str, str]] = {
    "chronos2-28m": ("autogluon/chronos-2-small", "main"),
    "chronos2-120m": ("amazon/chronos-2", "main"),
    "chronos2-synth": ("autogluon/chronos-2-synth", "main"),
    "chronos3-25m": ("amazon/chronos-3-tiny", "main"),
    "chronos3-46m": ("amazon/chronos-3-mini", "main"),
    "chronos3-156m": ("amazon/chronos-3-small", "main"),
    "toto2-4m": ("Datadog/Toto-2.0-4m", "main"),
    "toto2-22m": ("Datadog/Toto-2.0-22m", "main"),
    "toto2-313m": ("Datadog/Toto-2.0-313m", "main"),
    "timestral-5m": ("mistralai/Timestral-5M", "main"),
    "timestral-28m": ("mistralai/Timestral-28M", "main"),
    "timestral-123m": ("mistralai/Timestral-123M", "main"),
    "timestral-209m": ("mistralai/Timestral-209M", "main"),
    "flowstate-r1.1": ("ibm-granite/granite-timeseries-flowstate-r1", "r1.1"),
    "moirai2-11m": ("Salesforce/moirai-2.0-R-small", "main"),
    "kairos-23m": ("mldi-lab/Kairos_23m", "main"),
    "tirex2-83m": ("NX-AI/TiRex-2", "main"),
    "timesfm25-200m": ("google/timesfm-2.5-200m-pytorch", "main"),
    "timesfm3-331m": ("google/timesfm-3.0-pytorch", "main"),
}
PART2 = {"chronos2-28m", "chronos3-25m", "toto2-22m", "timestral-28m", "flowstate-r1.1", "moirai2-11m",
         "kairos-23m", "timestral-5m", "timestral-123m", "timestral-209m"}


def repo_dir(cache: Path, repo: str) -> Path:
    return Path(cache) / ("models--" + repo.replace("/", "--"))


def manifest_path(cache: Path, repo: str, rev: str) -> Path:
    return Path(cache) / "manifests" / f"{repo.replace('/', '--')}@{rev}.json"


def _sha256(p: Path, buf: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def _git_blob_sha1(p: Path) -> str:
    data = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_blob(p: Path) -> str:
    """Verify a blob against its name; return its sha256."""
    name, sha = p.name, _sha256(p)
    if len(name) == 64:
        ok = sha == name
    elif len(name) == 40:
        ok = _git_blob_sha1(p) == name
    else:
        raise ValueError(f"unexpected blob name {p}")
    if not ok:
        raise ValueError(f"blob {p} does not match its content hash")
    return sha


def snapshot_files(mdir: Path, rev: str) -> dict[str, Path]:
    snap = mdir / "snapshots" / rev
    out = {}
    for p in sorted(snap.rglob("*")):
        if p.is_symlink() or p.is_file():
            out[str(p.relative_to(snap))] = p
    return out


def copy_model(src_cache: Path, dst_cache: Path, repo: str, ref: str) -> dict:
    """Copy one model's cached snapshot to dst (temp dir, verify, rename). Returns its manifest."""
    s = repo_dir(src_cache, repo)
    rev = (s / "refs" / ref).read_text().strip()
    snaps = [p.name for p in (s / "snapshots").iterdir()]
    if snaps != [rev]:
        raise RuntimeError(f"{repo}: expected exactly the snapshot {rev}, found {snaps}")
    d = repo_dir(dst_cache, repo)
    mpath = manifest_path(dst_cache, repo, rev)
    if d.exists() and mpath.exists():
        m = json.loads(mpath.read_text())
        verify_model(dst_cache, m, full=False)
        return m
    tmp = d.with_name(f".partial-{d.name}")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "refs").mkdir(parents=True)
    (tmp / "blobs").mkdir()
    (tmp / "snapshots" / rev).mkdir(parents=True)
    (tmp / "refs" / ref).write_text(rev)
    files = {}
    for rel, link in snapshot_files(s, rev).items():
        # first hop gives the HF blob name; the content may sit behind further links (dedup store)
        blob = Path(os.path.normpath(link.parent / os.readlink(link)))
        if blob.parent.name != "blobs":
            raise RuntimeError(f"{repo}/{rel} is not a blob link")
        dst_blob = tmp / "blobs" / blob.name
        if not dst_blob.exists():
            shutil.copyfile(blob.resolve(), dst_blob)
        sha = check_blob(dst_blob)
        tgt = tmp / "snapshots" / rev / rel
        tgt.parent.mkdir(parents=True, exist_ok=True)
        depth = len(Path(rel).parts) + 1
        os.symlink("../" * depth + "blobs/" + blob.name, tgt)
        files[rel] = {"bytes": dst_blob.stat().st_size, "sha256": sha, "blob": blob.name}
    m = {"repo": repo, "revision": rev, "ref": ref, "files": files,
         "bytes": sum(f["bytes"] for f in files.values())}
    if d.exists():
        raise RuntimeError(f"{d} exists without a manifest; inspect it by hand")
    os.rename(tmp, d)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.with_suffix(".part").write_text(json.dumps(m, indent=1, sort_keys=True))
    os.replace(mpath.with_suffix(".part"), mpath)
    return m


def verify_model(cache: Path, m: dict, full: bool = True) -> None:
    """Quick (sizes + links) or full (sha256) check of one model directory against its manifest."""
    d = repo_dir(cache, m["repo"])
    if (d / "refs" / m["ref"]).read_text().strip() != m["revision"]:
        raise ValueError(f"{m['repo']}: ref {m['ref']} != {m['revision']}")
    for rel, f in m["files"].items():
        p = d / "snapshots" / m["revision"] / rel
        if p.stat().st_size != f["bytes"]:
            raise ValueError(f"{p}: size")
        if full and _sha256(p) != f["sha256"]:
            raise ValueError(f"{p}: sha256")


def roster_yaml(manifests: dict[str, dict], src: str) -> str:
    lines = [
        "# Roster checkpoints with pinned revisions (spec §1.3, R4-E9). Written by",
        "# `python -m tsfm_adapt.runner.hfcache sync`; the NAS copy is $NAS_ROOT/hf_cache (flat hub layout,",
        "# HF_HUB_CACHE = HF_HOME), per-file sha256 in $NAS_ROOT/hf_cache/manifests/<repo>@<revision>.json.",
        f"# Source: the local cache every gate/pilot run used ({src}); one snapshot per model.",
        "models:",
    ]
    for mid, m in manifests.items():
        msha = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
        lines += [f"  {mid}:", f"    hf_repo: {m['repo']}", f"    ref: {m['ref']}", f"    revision: {m['revision']}",
                  f"    bytes: {m['bytes']}", f"    n_files: {len(m['files'])}", f"    manifest_sha256: {msha}",
                  f"    part2: {'true' if mid in PART2 else 'false'}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    from tsfm_adapt.settings import get_settings
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("sync", "verify"))
    ap.add_argument("--src", default=os.environ.get("HF_HUB_CACHE"))
    ap.add_argument("--dst", default=None)
    ap.add_argument("--roster-out", default=str(get_settings().repo / "configs" / "roster.yaml"))
    ap.add_argument("--models", default=",".join(ROSTER))
    a = ap.parse_args(argv)
    dst = Path(a.dst or get_settings().nas.hf_cache)
    models = a.models.split(",")
    if a.cmd == "sync":
        mans = {}
        for mid in models:
            repo, ref = ROSTER[mid]
            m = copy_model(Path(a.src), dst, repo, ref)
            mans[mid] = m
            print(f"{mid:16s} {repo:45s} {m['revision'][:12]} {m['bytes'] / 1e6:8.1f} MB", flush=True)
        for mid, m in mans.items():
            verify_model(dst, m, full=True)
        if set(models) == set(ROSTER):
            Path(a.roster_out).write_text(roster_yaml(mans, a.src))
            print(f"wrote {a.roster_out}; total {sum(m['bytes'] for m in mans.values()) / 1e9:.2f} GB")
    else:
        for mid in models:
            repo, _ = ROSTER[mid]
            hits = list((dst / "manifests").glob(f"{repo.replace('/', '--')}@*.json"))
            if len(hits) != 1:
                print(f"{mid}: {len(hits)} manifests"); return 1
            verify_model(dst, json.loads(hits[0].read_text()), full=True)
            print(f"{mid}: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
