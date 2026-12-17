"""Write processed/<id>/ and frozen/<id>/ (docs/CONTRACTS.md §2) atomically (temp sibling + rename).

Sealing (§9, F7): for sealed series (development ``unseen`` entities, every hold-out series) the test region
``[test_start, length)`` is NaN in values.npy and ``test_sealed`` is True. The true values are returned to the
caller (``sealed_targets``) for encryption by ``seal``; nothing unencrypted is written here.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from tsfm_adapt.contracts.hashing import sha256_file
from tsfm_adapt.contracts.tables import (ENTITY_COLUMNS, POOL_SEGMENT_COLUMNS, SERIES_COLUMNS, SPLITS_COLUMNS,
                                         TEST_COLUMNS, VAL_COLUMNS, frozen_dir, processed_dir, write_manifest)
from tsfm_adapt.data.build.records import SeriesRec
from tsfm_adapt.data.build.tables import Frozen


def code_hash() -> str:
    from tsfm_adapt.settings import REPO_ROOT

    sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", "src/tsfm_adapt/data",
                            "scripts/data"], capture_output=True, text=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def _swap(tmp: Path, final: Path) -> None:
    old = final.with_name(f".{final.name}.old")
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        os.rename(final, old)
    os.rename(tmp, final)
    if old.exists():
        shutil.rmtree(old)


def _tmp(final: Path) -> Path:
    t = final.with_name(f".{final.name}.tmp-{os.getpid()}")
    if t.exists():
        shutil.rmtree(t)
    t.mkdir(parents=True)
    return t


def sealed_mask(fz: Frozen, role: str) -> np.ndarray:
    if role == "holdout":
        return np.ones(len(fz.series), bool)
    unseen = set(fz.entities.entity_id[fz.entities.unseen])
    return fz.series.entity_id.isin(unseen).to_numpy()


def write_dataset(nas_root: Path, fz: Frozen, recs: list[SeriesRec], role: str, extra_counts: dict,
                  chash: str) -> tuple[dict, dict, dict[int, np.ndarray]]:
    """Returns (processed manifest, frozen manifest, sealed_targets {series_idx: true test-region values})."""
    pdir, fdir = processed_dir(nas_root, fz.dataset_id), frozen_dir(nas_root, fz.dataset_id)
    pdir.parent.mkdir(parents=True, exist_ok=True)
    fdir.parent.mkdir(parents=True, exist_ok=True)

    sealed = sealed_mask(fz, role)
    fz.series["test_sealed"] = sealed
    sealed_targets: dict[int, np.ndarray] = {}

    # ---- processed
    tp = _tmp(pdir)
    total = int(fz.series.length.sum())
    vals = np.lib.format.open_memmap(tp / "values.npy", mode="w+", dtype=np.float32, shape=(total,))
    ts = fz.splits.test_start.to_numpy()
    for i, r in enumerate(recs):
        o = int(fz.series.offset.iat[i])
        v = r.values
        vals[o: o + len(v)] = v
        if sealed[i]:
            sealed_targets[i] = v[ts[i]:].copy()
            vals[o + ts[i]: o + len(v)] = np.nan
    vals.flush()
    del vals
    ser = fz.series[list(SERIES_COLUMNS)].astype({"series_idx": np.int32, "offset": np.int64, "length": np.int64,
                                                  "test_sealed": bool})
    ser.to_parquet(tp / "series.parquet", index=False)
    pman = write_manifest(tp, fz.dataset_id, chash, keys={}, counts={
        "n_series": len(ser), "n_values": total, "n_sealed_series": int(sealed.sum()), **extra_counts})
    _swap(tp, pdir)

    # ---- frozen
    tf = _tmp(fdir)
    (tf / "draws").mkdir()
    fz.splits[list(SPLITS_COLUMNS)].astype({"series_idx": np.int32}).to_parquet(tf / "splits.parquet", index=False)
    fz.pool_segments[list(POOL_SEGMENT_COLUMNS)].to_parquet(tf / "pool_segments.parquet", index=False)
    fz.val[list(VAL_COLUMNS)].to_parquet(tf / "val_windows.parquet", index=False)
    fz.test[list(TEST_COLUMNS)].to_parquet(tf / "test_windows.parquet", index=False)
    fz.entities[list(ENTITY_COLUMNS) + ["n_test_windows"]].to_parquet(tf / "entities.parquet", index=False)
    for k, d in fz.draws.items():
        np.save(tf / "draws" / f"seed{k}.npy", d)
    counts = {k: v for k, v in fz.counts.items()}
    counts["processed_manifest_sha256"] = sha256_file(pdir / "MANIFEST.json")
    fman = write_manifest(tf, fz.dataset_id, chash, keys=fz.keys, counts=counts)
    _swap(tf, fdir)
    return pman, fman, sealed_targets
