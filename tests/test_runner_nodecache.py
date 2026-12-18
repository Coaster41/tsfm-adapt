"""scripts/slurm/nodecache.sh: fill, verify, READY, purge-safety, concurrency, eviction (CPU, local tmp only)."""

from __future__ import annotations

import fcntl
import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "slurm" / "nodecache.sh"


def nc(cache: Path, *args, env=None, check=True):
    e = {**os.environ, "CACHE_ROOT": str(cache), "TSFM_CACHE_RESERVE_GB": "0", **(env or {})}
    p = subprocess.run(["bash", str(SCRIPT), *map(str, args)], env=e, capture_output=True, text=True)
    if check and p.returncode:
        raise AssertionError(p.stderr)
    return p


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def src(tmp_path):
    s = tmp_path / "src"
    (s / "snapshots" / "abc").mkdir(parents=True)
    (s / "blobs").mkdir()
    (s / "blobs" / "b1").write_bytes(os.urandom(200_000))
    (s / "blobs" / "b2").write_text("{}")
    os.symlink("../../blobs/b1", s / "snapshots" / "abc" / "model.safetensors")
    os.symlink("../../blobs/b2", s / "snapshots" / "abc" / "config.json")
    (s / "refs").mkdir()
    (s / "refs" / "main").write_text("abc")
    f = tmp_path / "image.sif"
    f.write_bytes(os.urandom(300_000))
    return s, f


def test_file_item_fill_and_reuse(tmp_path, src):
    _, f = src
    cache = tmp_path / "cache"
    h = sha(f)
    out = Path(nc(cache, "file", "env", h, f, h).stdout.strip())
    assert out.read_bytes() == f.read_bytes() and (out.parent / "READY").exists()
    r = nc(cache, "file", "env", h, f, h)
    assert "filled" not in r.stderr  # second use: no copy
    assert nc(cache, "check", "env", h).returncode == 0


def test_file_item_wrong_hash_refused(tmp_path, src):
    _, f = src
    cache = tmp_path / "cache"
    r = nc(cache, "file", "env", "k1", f, "0" * 64, check=False)
    assert r.returncode != 0 and not (cache / "env" / "k1" / "READY").exists()


def test_dir_item_keeps_symlinks(tmp_path, src):
    s, _ = src
    cache = tmp_path / "cache"
    out = Path(nc(cache, "dir", "models", "abc", s).stdout.strip())
    link = out / "snapshots" / "abc" / "model.safetensors"
    assert link.is_symlink() and link.read_bytes() == (s / "blobs" / "b1").read_bytes()


def test_purged_file_triggers_refill(tmp_path, src):
    s, _ = src
    cache = tmp_path / "cache"
    out = Path(nc(cache, "dir", "models", "abc", s).stdout.strip())
    (out / "blobs" / "b1").unlink()  # a purge removed part of the tree; READY survived
    assert nc(cache, "check", "models", "abc", check=False).returncode != 0
    r = nc(cache, "dir", "models", "abc", s)
    assert "filled" in r.stderr and (out / "blobs" / "b1").exists()


def test_truncated_file_triggers_refill(tmp_path, src):
    _, f = src
    cache = tmp_path / "cache"
    out = Path(nc(cache, "file", "env", "k", f).stdout.strip())
    out.write_bytes(b"x")
    assert "filled" in nc(cache, "file", "env", "k", f).stderr
    assert out.read_bytes() == f.read_bytes()


def test_concurrent_fill_copies_once(tmp_path, src):
    _, f = src
    cache = tmp_path / "cache"
    with ThreadPoolExecutor(6) as ex:
        rs = list(ex.map(lambda _: nc(cache, "file", "env", "k", f), range(6)))
    assert sum("filled" in r.stderr for r in rs) == 1
    assert len({r.stdout for r in rs}) == 1


def test_eviction_skips_entries_in_use(tmp_path):
    cache = tmp_path / "cache"
    files = []
    for i in range(3):
        p = tmp_path / f"f{i}"
        p.write_bytes(os.urandom(400_000))
        files.append(p)
    env = {"TSFM_CACHE_MAX_BYTES": "1000000"}  # ~1 MB: room for two entries
    nc(cache, "file", "data", "a", files[0], env=env)
    nc(cache, "file", "data", "b", files[1], env=env)
    os.utime(cache / "data" / "a" / "READY", (1, 1))  # 'a' is the least recently used ...
    fd = os.open(cache / "locks" / "data@a.lock", os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_SH)  # ... but a job holds it
    try:
        nc(cache, "file", "data", "c", files[2], env=env)
    finally:
        os.close(fd)
    assert (cache / "data" / "a" / "READY").exists()      # in use: kept
    assert not (cache / "data" / "b").exists()            # evicted instead
    assert (cache / "data" / "c" / "READY").exists()


def test_bad_key_rejected(tmp_path, src):
    _, f = src
    assert nc(tmp_path / "c", "file", "env", "../x", f, check=False).returncode != 0


def test_concurrent_cache_scan_race_does_not_kill_fill(tmp_path, src):
    """214725_2: du over the cache exits 1 when a concurrent fill's .tmp dir vanishes mid-walk; under pipefail the
    fill died silently. The scan's total is still used, and the fill succeeds without an ERROR line."""
    s, _ = src
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "du").write_text('#!/bin/bash\n/usr/bin/du "$@"; rc=$?\n'
                             '[[ " $* " == *" --exclude=locks "* ]] && { echo "du: cannot access x: gone" >&2; exit 1; }\n'
                             'exit $rc\n')
    (shim / "du").chmod(0o755)
    p = nc(tmp_path / "cache", "dir", "models", "abc", s, env={"PATH": f"{shim}:{os.environ['PATH']}"})
    assert Path(p.stdout.strip(), "refs", "main").read_text() == "abc"
    assert "ERROR" not in p.stderr


def test_unexpected_failure_is_logged(tmp_path, src):
    """Failures that are not die() calls name the line and command instead of exiting silently."""
    s, _ = src
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "sort").write_text("#!/bin/bash\nexit 3\n")
    (shim / "sort").chmod(0o755)
    p = nc(tmp_path / "cache", "dir", "models", "abc", s, env={"PATH": f"{shim}:{os.environ['PATH']}"}, check=False)
    assert p.returncode != 0 and "ERROR: exit" in p.stderr and "line" in p.stderr
