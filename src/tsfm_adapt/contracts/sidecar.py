"""ΔW and adapter areas outside the run directories, and fp32 supersession markers (CONTRACTS §4a, M10).

    <LOCAL_SCRATCH>/sidecar/<area>/<model>/<dataset>/<run_id>/<file>      staging on node-local disk
    results/<area>/<model>/<dataset>/<run_id>/{<file>, MANIFEST.json}      NAS, published by one rename
    results/superseded/<model>__<dataset>__<method>.json                   fp32 marker, O_EXCL, never rewritten

area ``deltaw``  : ``delta_w.safetensors``, fp32 ``named_parameters()`` diff at ft_effect; full FT only,
                   Part 2 models, budgets 4096 and 32768, development datasets. No head-only (or LoRA) ΔW:
                   the adapter is the update.
area ``adapters``: ``adapter.safetensors``, head-only and LoRA adapters at ft_effect, all models.

Flow (M10): every training run writes its file into the staging dir, never into its run dir. After the
cell's LR selection, ``publish_sidecar`` moves the selected LR's seed-0 file and the seeds 1-2 (and
replacement) files to the NAS; ``discard_staged`` removes the unselected LRs' files. Published run
directories and their DONE hashes are unaffected. If a selected seed-0 file is missing at publish time
(the task restarted on another node after the sweep), the executor reruns that run into a scratch
temp dir (deterministic), checks its outputs against the published DONE as for a duplicate, and
publishes only the sidecar file.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import struct
from pathlib import Path

from tsfm_adapt.contracts import SCHEMA_VERSION
from tsfm_adapt.contracts.hashing import sha256_file
from tsfm_adapt.contracts.runspec import METHODS, RunSpec

AREAS = ("deltaw", "adapters")
FILENAME = {"deltaw": "delta_w.safetensors", "adapters": "adapter.safetensors"}
AREA_METHODS = {"deltaw": ("full",), "adapters": ("head", "lora")}
PART2_MODELS = ("chronos2-28m", "chronos3-25m", "toto2-22m", "timestral-28m", "flowstate-r1.1", "moirai2-11m",
                "kairos-23m", "timestral-5m", "timestral-123m", "timestral-209m")
DELTAW_BUDGETS = (4096, 32768)
TRAINING_ROLES = ("sweep", "seed", "replacement")
MANIFEST = "MANIFEST.json"


def _area(area: str) -> str:
    if area not in AREAS:
        raise ValueError(f"area {area!r}")
    return area


def wants(area: str, spec: RunSpec, dataset_role: str) -> bool:
    """Does this training run produce a file for ``area``? (Eligibility of a dev dataset is the caller's.)"""
    _area(area)
    if spec.role not in TRAINING_ROLES or spec.method not in AREA_METHODS[area]:
        return False
    if area == "deltaw":
        return spec.model in PART2_MODELS and spec.budget in DELTAW_BUDGETS and dataset_role == "development"
    return True


# ---- paths ------------------------------------------------------------------------------------------
def stage_dir(local_root: Path, area: str, spec: RunSpec) -> Path:
    return Path(local_root) / "sidecar" / _area(area) / spec.model / spec.dataset / spec.run_id


def area_dir(results_root: Path, area: str, spec: RunSpec) -> Path:
    return Path(results_root) / _area(area) / spec.model / spec.dataset / spec.run_id


def staged_file(local_root: Path, area: str, spec: RunSpec) -> Path:
    return stage_dir(local_root, area, spec) / FILENAME[area]


# ---- safetensors header (stdlib; no torch) ----------------------------------------------------------
def safetensors_dtypes(path: Path) -> set[str]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    return {v["dtype"] for k, v in hdr.items() if k != "__metadata__"}


# ---- publish / discard ------------------------------------------------------------------------------
def publish_sidecar(local_root: Path, results_root: Path, area: str, spec: RunSpec, dataset_role: str,
                    selected_lr: str, run_done: dict, cluster: str, job: str, attempt: int) -> str:
    """Move a staged file to the NAS area with its MANIFEST.json (written last), then one rename.
    Only runs at the selected LR may be published. ``run_done`` = the run's published DONE.json.
    Returns 'published' | 'duplicate_identical' | 'duplicate_mismatch' (kept as .dup-*, alarm)."""
    if spec.role not in TRAINING_ROLES or spec.lr_mult != selected_lr:
        raise ValueError(f"{spec.run_id}: only selected-LR training runs are published (selected {selected_lr})")
    if not wants(area, spec, dataset_role):
        raise ValueError(f"{spec.run_id}: no {area} file for this run (M10)")
    if run_done.get("run_id") != spec.run_id or run_done.get("status") != "ok":
        raise ValueError(f"{spec.run_id}: needs the run's own DONE with status ok")
    src = staged_file(local_root, area, spec)
    if area == "deltaw" and safetensors_dtypes(src) != {"F32"}:
        raise ValueError(f"{src}: ΔW is stored in fp32")
    final = area_dir(results_root, area, spec)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.parent / f".{final.name}.tmp-{cluster}-{job}-a{attempt}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    shutil.copyfile(src, tmp / FILENAME[area])
    man = {"schema_version": SCHEMA_VERSION, "area": area, "run_id": spec.run_id, "spec": spec.to_dict(),
           "selected_lr": selected_lr, "files": {FILENAME[area]: sha256_file(tmp / FILENAME[area])},
           "run_config_hash": run_done["config_hash"], "run_code_hash": run_done["code_hash"],
           "run_outputs_sha256": _outputs_digest(run_done),
           "published_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "cluster": cluster}
    with open(tmp / MANIFEST, "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.rename(tmp, final)
        result = "published"
    except OSError:
        old = read_manifest(final)
        if old is None:
            raise
        if old["files"] == man["files"]:
            shutil.rmtree(tmp)
            result = "duplicate_identical"
        else:
            os.rename(tmp, final.parent / f"{final.name}.dup-{tmp.name.rsplit('.tmp-', 1)[-1]}")
            result = "duplicate_mismatch"
    shutil.rmtree(stage_dir(local_root, area, spec), ignore_errors=True)
    return result


def _outputs_digest(done: dict) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(done["outputs"], sort_keys=True).encode()).hexdigest()


def discard_staged(local_root: Path, spec: RunSpec) -> None:
    """Drop a run's staged files in every area (unselected LRs, diverged runs)."""
    for area in AREAS:
        shutil.rmtree(stage_dir(local_root, area, spec), ignore_errors=True)


def read_manifest(final: Path) -> dict | None:
    try:
        return json.loads((Path(final) / MANIFEST).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def is_published(results_root: Path, area: str, spec: RunSpec, config_hash: str, code_hash: str) -> bool:
    m = read_manifest(area_dir(results_root, area, spec))
    return m is not None and m["run_config_hash"] == config_hash and m["run_code_hash"] == code_hash


def index(results_root: Path, area: str) -> list[dict]:
    """All published manifests of an area (the area's manifest = the set of these files)."""
    root = Path(results_root) / _area(area)
    return [json.loads(p.read_text()) for p in sorted(root.glob(f"*/*/*/{MANIFEST}"))]


# ---- fp32 supersession (M10, §4.3) ------------------------------------------------------------------
def superseded_path(results_root: Path, model: str, dataset: str, method: str) -> Path:
    if method not in METHODS:
        raise ValueError(method)
    return Path(results_root) / "superseded" / f"{model}__{dataset}__{method}.json"


def mark_fp32(results_root: Path, model: str, dataset: str, method: str, trigger_run_id: str,
              budgets_affected: list[int]) -> bool:
    """Record that (model, dataset, method) moved to fp32: every bf16 run of the triple (all budgets,
    incl. the fallback run itself) is superseded by the fp32 cells. Written by the cell executor when
    a seed-0 run falls back, before it returns ``fp32_followup``. Idempotent: False if already marked."""
    p = superseded_path(results_root, model, dataset, method)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "model": model, "dataset": dataset, "method": method,
                   "trigger_run_id": trigger_run_id, "budgets_affected": sorted(budgets_affected),
                   "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, f)
    return True


def fp32_triples(results_root: Path) -> set[tuple[str, str, str]]:
    out = set()
    for p in (Path(results_root) / "superseded").glob("*.json"):
        d = json.loads(p.read_text())
        out.add((d["model"], d["dataset"], d["method"]))
    return out


def analysis_precision(model: str, dataset: str, method: str, triples: set) -> str:
    """Precision analysis uses for a (model, dataset, method), and for its ZS comparison (§4.3)."""
    return "fp32" if (model, dataset, method) in triples else "bf16"


def is_superseded(spec: RunSpec, triples: set) -> bool:
    """A bf16 training run whose triple moved to fp32. ZS runs are never superseded: analysis picks the
    ZS precision with ``analysis_precision`` for each method."""
    return spec.method in METHODS and spec.precision == "bf16" and (spec.model, spec.dataset, spec.method) in triples
