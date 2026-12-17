"""Read-only verification of everything the data worktree wrote to the NAS. Deletes nothing.

    PYTHONPATH=src python scripts/data/verify_nas.py [--workers 8]

Checks: processed/<id>/ and frozen/<id>/ (33 datasets + processed/refcorpus) against MANIFEST.json;
raw items written by data (sleep_edf_hypnograms, kdd_cup_2018_monash) against SOURCE.json;
results/sealed/*/targets/*.npz.gpg against their index json; frozen MANIFEST sha vs data/frozen_manifest.json.
Lists files without a manifest entry and leftover temp/partial/old entries.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tsfm_adapt.contracts.hashing import sha256_file
from tsfm_adapt.data.build import registry
from tsfm_adapt.settings import REPO_ROOT, get_settings

RAW_ITEMS = ("sleep_edf_hypnograms", "kdd_cup_2018_monash")
TEMP_MARKERS = (".tmp", ".partial", ".old")


def check_manifest_dir(d: Path) -> dict:
    out = {"dir": str(d), "ok": False, "bad": [], "missing": [], "extra": []}
    mp = d / "MANIFEST.json"
    if not mp.exists():
        out["bad"].append("no MANIFEST.json")
        return out
    files = json.loads(mp.read_text())["files"]
    for rel, h in files.items():
        p = d / rel
        if not p.exists():
            out["missing"].append(rel)
        elif sha256_file(p) != h:
            out["bad"].append(rel)
    present = {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()} - {"MANIFEST.json"}
    out["extra"] = sorted(present - set(files))
    out["ok"] = not (out["bad"] or out["missing"])
    out["sha"] = sha256_file(mp)
    return out


def check_source_dir(d: Path) -> dict:
    out = {"dir": str(d), "ok": False, "bad": [], "missing": [], "extra": []}
    sp = d / "SOURCE.json"
    if not sp.exists():
        out["bad"].append("no SOURCE.json")
        return out
    files = {f["path"]: f["sha256"] for f in json.loads(sp.read_text())["files"]}
    for rel, h in files.items():
        p = d / rel
        if not p.exists():
            out["missing"].append(rel)
        elif sha256_file(p) != h:
            out["bad"].append(rel)
    present = {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()} - {"SOURCE.json"}
    out["extra"] = sorted(present - set(files))
    out["ok"] = not (out["bad"] or out["missing"])
    return out


def check_sealed(f: Path) -> dict:
    j = f.with_name(f.name.replace(".npz.gpg", ".json"))
    out = {"dir": str(f), "ok": False, "bad": [], "missing": [], "extra": []}
    if not j.exists():
        out["missing"].append(j.name)
        return out
    m = json.loads(j.read_text())
    if sha256_file(f) != m["gpg_sha256"]:
        out["bad"].append("gpg sha mismatch")
    with open(f, "rb") as fh:
        head = fh.read(4)
    if head[:2] == b"PK" or head == b"\x93NUM":
        out["bad"].append("looks unencrypted")
    out["ok"] = not out["bad"]
    out["n_sealed_series"] = m["n_sealed_series"]
    out["dataset_id"] = m["dataset_id"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    nas = get_settings().nas
    ids = [s.dataset_id for s in registry.SPECS]
    dirs = [nas.processed / i for i in ids] + [nas.processed / "refcorpus"] + [nas.frozen / i for i in ids]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(check_manifest_dir, dirs))
    res += [check_source_dir(nas.raw / r) for r in RAW_ITEMS]
    sealed = sorted(nas.sealed.glob("*/targets/*.npz.gpg"))
    res += [check_sealed(f) for f in sealed]

    fm = json.loads((REPO_ROOT / "data" / "frozen_manifest.json").read_text())
    repo_mismatch = [i for i in ids if fm.get(i) != next(r.get("sha") for r in res if r["dir"] == str(nas.frozen / i))]

    temps = []
    for root in (nas.raw, nas.processed, nas.frozen, nas.sealed):
        for p in root.rglob("*") if root == nas.sealed else root.iterdir():
            if any(m in p.name for m in TEMP_MARKERS):
                temps.append(str(p))

    bad = [r for r in res if not r["ok"]]
    extra = [(r["dir"], r["extra"]) for r in res if r["extra"]]
    print(json.dumps({
        "checked": len(res), "ok": len(res) - len(bad), "failed": [(r["dir"], r["bad"], r["missing"]) for r in bad],
        "files_without_manifest_entry": extra, "frozen_manifest_repo_mismatch": repo_mismatch,
        "temp_or_partial_entries": temps,
        "sealed": {r["dataset_id"]: r["n_sealed_series"] for r in res if "dataset_id" in r},
    }, indent=1))
    sys.exit(1 if bad or repo_mismatch else 0)


if __name__ == "__main__":
    main()
