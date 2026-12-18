"""The Denali image lock is the validated lock with only the overridden packages changed (and is current)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

C = Path(__file__).resolve().parents[1] / "container"
spec = importlib.util.spec_from_file_location("denali_lock", C / "denali_lock.py")
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


def _entries(text: str) -> dict:
    return {b.split("==")[0].lower(): b for b in dl.blocks(text) if "==" in b.split("\n")[0]}


def test_committed_denali_lock_is_current_and_differs_only_in_overrides():
    base, den = (C / "requirements.lock").read_text(), (C / "requirements.denali.lock").read_text()
    assert den == dl.derive(base)
    b, d = _entries(base), _entries(den)
    assert b.keys() == d.keys()
    assert {k for k in b if b[k] != d[k]} == set(dl.OVERRIDES)
    for name, (ver, hashes) in dl.OVERRIDES.items():
        assert d[name].startswith(f"{name}=={ver} ") and all(h in d[name] for h in hashes)


def test_override_of_missing_package_is_an_error():
    with pytest.raises(SystemExit):
        dl.derive("a==1 \\\n    --hash=sha256:00\n", {"nope": ("1", ("x",))})
