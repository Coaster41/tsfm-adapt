"""Hashes used in DONE files, manifests and run records (docs/CONTRACTS.md §0)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _norm(x: Any) -> Any:
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError("non-finite float in hashed config")
        return x
    if isinstance(x, dict):
        return {str(k): _norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    if hasattr(x, "item") and callable(x.item):  # numpy scalar
        return _norm(x.item())
    if isinstance(x, Path):
        return str(x)
    return x


def canonical_json(obj: Any) -> str:
    """Sorted keys, no whitespace, UTF-8, floats via repr; the input to every config hash."""
    return json.dumps(_norm(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(p: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def config_hash(resolved_config: dict) -> str:
    """Hash of the fully resolved run configuration (see outputs.RunRecord.config)."""
    return sha256_text(canonical_json(resolved_config))
