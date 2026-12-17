"""Encrypt the true test targets of sealed series (§9, F7) with Coen's public keys.

    PYTHONPATH=src python scripts/data/seal_targets.py --pubkey unseen_dev=/path/unseen_dev.asc \
        --pubkey holdout=/path/holdout.asc [ids...]

Only public keys are used (GPG, a throw-away GNUPGHOME in a temp dir); the secret keys stay with Coen,
off the NAS. Sealed series = development `unseen` entities (root unseen_dev) and every hold-out series
(root holdout). `test_unsampled` is not sealed (gated in analysis code).

For each dataset with sealed series the build is recomputed in memory from raw (deterministic), checked
against the frozen MANIFEST (splits, test windows and entities must hash identically), and
    $NAS/results/sealed/<root>/targets/<dataset_id>.npz.gpg     npz: series_idx, test_start, offsets, values
    $NAS/results/sealed/<root>/targets/<dataset_id>.json        plaintext index: n series, sha256 of the npz
                                                                plaintext and of the .gpg, key fingerprint
is written (temp + rename). Nothing unencrypted is written to disk.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from tsfm_adapt.contracts.hashing import sha256_file
from tsfm_adapt.contracts.tables import frozen_dir
from tsfm_adapt.data.build import registry, sources, tables, write
from tsfm_adapt.settings import get_settings


def _gpg(home: Path, *args, inp: bytes | None = None) -> bytes:
    r = subprocess.run(["gpg", "--homedir", str(home), "--batch", "--yes", *args], input=inp, capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode())
    return r.stdout


def _import_key(home: Path, path: Path) -> str:
    _gpg(home, "--import", str(path))
    out = _gpg(home, "--with-colons", "--fingerprint", "--import-options", "show-only", "--import", str(path)).decode()
    fprs = [l.split(":")[9] for l in out.splitlines() if l.startswith("fpr:")]
    return fprs[0]


def _check_frozen(d: str, fz, nas_root: Path) -> None:
    """Recompute frozen tables into a temp dir and compare file hashes with the live frozen MANIFEST."""
    live = json.loads((frozen_dir(nas_root, d) / "MANIFEST.json").read_text())["files"]
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        fz.splits.to_parquet(t / "splits.parquet", index=False)
        fz.test[["series_idx", "target_start", "entity_id", "group", "in_testsub", "half"]].to_parquet(
            t / "test_windows.parquet", index=False)
        for f in ("splits.parquet", "test_windows.parquet"):
            if sha256_file(t / f) != live[f]:
                raise RuntimeError(f"{d}/{f}: recomputed table differs from the frozen one; rebuild first")


def seal_one(d: str, keys: dict[str, tuple[Path, str]]) -> dict:
    spec = registry.BY_ID[d]
    s = get_settings()
    prep = tables.prepare(sources.read(spec, s.nas.raw), spec.H)
    fz = tables.compute(d, prep, spec.H, spec.role, spec.single_window)
    _check_frozen(d, fz, s.nas.root)
    mask = write.sealed_mask(fz, spec.role)
    if not mask.any():
        return {"dataset_id": d, "n_sealed": 0}
    root = "holdout" if spec.role == "holdout" else "unseen_dev"
    home, fpr = keys[root]
    idx = np.flatnonzero(mask)
    ts = fz.splits.test_start.to_numpy()[idx]
    vals = [prep.recs[i].values[t:] for i, t in zip(idx, ts)]
    buf = io.BytesIO()
    np.savez(buf, series_idx=idx.astype(np.int32), test_start=ts.astype(np.int64),
             offsets=np.concatenate([[0], np.cumsum([len(v) for v in vals])]).astype(np.int64),
             values=np.concatenate(vals).astype(np.float32))
    plain = buf.getvalue()
    enc = _gpg(home, "--trust-model", "always", "--encrypt", "--recipient", fpr, inp=plain)
    out = s.nas.sealed / root / "targets"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".{d}.npz.gpg.tmp"
    tmp.write_bytes(enc)
    os.replace(tmp, out / f"{d}.npz.gpg")
    meta = {"dataset_id": d, "root": root, "n_sealed_series": int(len(idx)), "n_values": int(sum(map(len, vals))),
            "plaintext_sha256": hashlib.sha256(plain).hexdigest(), "gpg_sha256": hashlib.sha256(enc).hexdigest(),
            "key_fingerprint": fpr, "frozen_manifest_sha256": sha256_file(frozen_dir(s.nas.root, d) / "MANIFEST.json"),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    (out / f"{d}.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--pubkey", action="append", required=True, help="root=path to an ASCII-armoured public key")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as home:
        home = Path(home)
        os.chmod(home, 0o700)
        keys = {}
        for kv in a.pubkey:
            root, path = kv.split("=", 1)
            h = home / root
            h.mkdir(mode=0o700)
            keys[root] = (h, _import_key(h, Path(path)))
        assert set(keys) == {"unseen_dev", "holdout"}, "need one public key per sealed root"
        assert keys["unseen_dev"][1] != keys["holdout"][1], "the two roots need separate keys"
        ids = a.ids or [x.dataset_id for x in registry.SPECS if x.role in ("development", "holdout")]
        for d in ids:
            print(json.dumps(seal_one(d, keys)), flush=True)


if __name__ == "__main__":
    sys.exit(main())
