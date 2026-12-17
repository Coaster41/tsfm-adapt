"""Per-run outputs: directory layout, atomic publish, DONE, forecasts, run record (docs/CONTRACTS.md §4).

    results/runs/<model>/<dataset>/<run_id>/            published by one os.rename of a temp dir
        record.json                                     RunRecord (validation-side only; no test metrics)
        sampled_idx.npy                                 int32 [steps_run, 32] pool window ids per optimizer step
        forecasts/<group>__<ckpt>.npy                   float16 q / s_w  [n_windows, n_levels, H]  (M10)
        forecasts/<group>__<ckpt>.scale.npy             float32 s_w [n_windows] = max |q| per window (1 if 0)
        DONE.json                                       written last, inside the temp dir
    results/sealed/<root>/forecasts/<model>/<dataset>/<run_id>/<group>__<ckpt>{,.scale}.npy  sealed groups (§9.1)

No ΔW, adapter or checkpoint file is ever inside a run directory (M10): they go to the separate
``deltaw/`` and ``adapters/`` areas (``contracts.sidecar``); D14 intermediate checkpoints are off.

A run is finished iff ``DONE.json`` exists in the published directory and its config and code hashes
equal the current ones (M7). Exceptions, OOM and kills leave no DONE: the run restarts from step 0.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from tsfm_adapt.contracts import SCHEMA_VERSION
from tsfm_adapt.contracts.hashing import sha256_file
from tsfm_adapt.contracts.runspec import RunSpec

FORECAST_DTYPE = np.float16
SCALE_DTYPE = np.float32
SCALE_SUFFIX = ".scale.npy"
CKPTS = ("ft_effect", "zs")  # M10: no separate deployed file
FORECAST_GROUPS = ("test", "unseen", "draws")  # 'draws' = zs_l1 on the union of draw windows
SAMPLED_IDX_DTYPE = np.int32
DONE_STATUSES = ("ok", "diverged")  # a diverged run is finished (excluded from selection, §4.3)
# Never inside a run directory (M10): ΔW/adapters live in contracts.sidecar areas; D14 checkpoints are off.
RUN_DIR_FORBIDDEN = re.compile(r"(\.safetensors|\.pt|\.bin)$|(^|/)ckpts/")

# ---- record schema --------------------------------------------------------------------------------
RECORD_REQUIRED = {
    # identity (schema_version is set by write_record, not by the caller)
    "run_id", "cell_id", "spec",
    # resolved config and hashes (§4.1, §13.1)
    "config", "config_hash", "code_hash", "image_hash", "frozen_sha256", "model_revision",
    "train_ids_sha256", "val_ids_sha256", "test_ids_sha256", "sampled_idx_sha256",
    # parameters (§4.1, G9)
    "n_params_total", "n_params_trainable", "trainable_fraction", "head_params", "head_depth",
    "lora_modules", "dead_params",
    # precision and hardware (§4.1, R4-E19)
    "precision", "fp32_fallback", "cluster", "host", "gpu_name", "torch_version", "cuda_version",
    "attention_kernel", "packed", "micro_batch", "C_used", "slurm_job_id", "array_task_id", "attempt",
    # outcome: validation side only (§5.3, §9.4)
    "status", "divergence_reason", "steps_run", "cap_hit", "ft_effect_step", "deployed_step",
    "val_loss_step0", "ft_effect_val_loss", "deployed_val_loss", "val_history", "wall_s",
    # outputs
    "quantile_levels", "forecast_files",
}
# Any key matching this is refused: run outputs never carry test metrics (§9.4, §13.5).
FORBIDDEN_KEY = re.compile(r"(^|_)(test|unseen|holdout)_?(mase|wql|crps|pce|ece|siw|metric|err|loss|g)(_|$)", re.I)


def check_record(rec: dict) -> None:
    missing = RECORD_REQUIRED - rec.keys()
    if missing:
        raise ValueError(f"run record missing {sorted(missing)}")
    bad = [k for k in _all_keys(rec) if FORBIDDEN_KEY.search(k)]
    if bad:
        raise ValueError(f"run record contains test-metric-like keys {bad}")
    if rec["status"] not in DONE_STATUSES:
        raise ValueError(f"status {rec['status']!r}")


def _all_keys(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield str(k)
            yield from _all_keys(v)
    elif isinstance(d, list):
        for v in d:
            yield from _all_keys(v)


# ---- paths ------------------------------------------------------------------------------------------
def run_dir(results_root: Path, spec: RunSpec) -> Path:
    return Path(results_root) / "runs" / spec.model / spec.dataset / spec.run_id


def sealed_forecast_dir(results_root: Path, sealed_root: str, spec: RunSpec) -> Path:
    if sealed_root not in ("unseen_dev", "holdout"):
        raise ValueError(sealed_root)
    return Path(results_root) / "sealed" / sealed_root / "forecasts" / spec.model / spec.dataset / spec.run_id


def sealed_root_for(dataset_role: str, group: str) -> str | None:
    """Where a forecast group goes (§9.1): hold-out datasets -> 'holdout' for every group;
    development 'unseen' -> 'unseen_dev'; everything else is not sealed."""
    if dataset_role == "holdout":
        return "holdout"
    if group == "unseen":
        return "unseen_dev"
    return None


def forecast_name(group: str, ckpt: str) -> str:
    if group not in FORECAST_GROUPS or ckpt not in CKPTS:
        raise ValueError((group, ckpt))
    return f"{group}__{ckpt}.npy"


def scale_path(forecast_path: Path) -> Path:
    """The float32 s_w file stored next to a forecast file."""
    p = Path(forecast_path)
    return p.with_name(p.name[: -len(".npy")] + SCALE_SUFFIX)


def temp_dir(final: Path, cluster: str, job: str, attempt: int) -> Path:
    """Sibling of the final directory, so the publish rename stays inside one NFS directory."""
    return final.parent / f".{final.name}.tmp-{cluster}-{job}-a{attempt}"


# ---- writers ----------------------------------------------------------------------------------------
def window_scale(q: np.ndarray) -> np.ndarray:
    """s_w = max |q| over levels and steps of each window (finite values only); 1 where that is 0 or
    nothing is finite. Computed from the forecast itself, never from the loss scale (M10: the M2
    scale contains the target mean and would leak sealed-target magnitude)."""
    a = np.abs(np.asarray(q, dtype=np.float64)).reshape(len(q), -1)
    a = np.where(np.isfinite(a), a, 0.0)
    s = a.max(axis=1) if a.shape[1] else np.zeros(len(q))
    s = np.where(s > 0, s, 1.0).astype(SCALE_DTYPE)
    if not np.isfinite(s).all():  # |q| beyond float32 range
        raise ValueError("forecast magnitude exceeds float32")
    return s


def _save_npy(path: Path, arr: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.save(f, arr, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_file(path)


def write_forecast(path: Path, q: np.ndarray, n_levels: int, horizon: int) -> dict[str, str]:
    """Write one forecast (rows in the order of FrozenDataset.test_windows(group), or zs_l1_ids for
    'draws') as float16 q / s_w plus float32 s_w [n] (M10). ``q`` is the model's float32/float64
    output in data units; float16 input is refused (it may already have overflowed). Returns
    {str(path): sha256, str(scale_path): sha256}; pass both to make_done for sealed forecasts."""
    q = np.asarray(q)
    if q.dtype not in (np.float32, np.float64):
        raise TypeError(f"pass the float32/float64 forecast; the writer scales and casts (got {q.dtype})")
    if q.ndim != 3 or q.shape[1:] != (n_levels, horizon):
        raise ValueError(f"forecast shape {q.shape} != (n, {n_levels}, {horizon})")
    s = window_scale(q)
    z = (q / s[:, None, None]).astype(FORECAST_DTYPE)  # |z| <= 1: no float16 overflow
    path = Path(path)
    sp = scale_path(path)
    return {str(sp): _save_npy(sp, s), str(path): _save_npy(path, z)}


def write_sampled_idx(path: Path, idx: np.ndarray, batch: int = 32) -> str:
    idx = np.asarray(idx)
    if idx.ndim != 2 or idx.shape[1] != batch:
        raise ValueError(f"sampled_idx shape {idx.shape}")
    np.save(path, idx.astype(SAMPLED_IDX_DTYPE), allow_pickle=False)
    return sha256_file(path)


def write_record(path: Path, record: dict) -> dict:
    """Validate and write record.json; sets schema_version itself. Returns the written record."""
    rec = {**record, "schema_version": SCHEMA_VERSION}
    check_record(rec)
    write_json(path, rec)
    return rec


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def make_done(tmp: Path, spec: RunSpec, record: dict, sealed_files: dict[str, str] | None = None) -> dict:
    """Hash every file in the temp dir (plus already-written sealed files) and write DONE.json last."""
    check_record(record)
    outputs = {str(p.relative_to(tmp)): sha256_file(p) for p in sorted(tmp.rglob("*"))
               if p.is_file() and p.name != "DONE.json"}
    bad = [k for k in outputs if RUN_DIR_FORBIDDEN.search(k)]
    if bad:
        raise ValueError(f"weights/checkpoints do not belong in a run directory (use contracts.sidecar): {bad}")
    if record["status"] == "diverged" and (sealed_files or any(k.startswith("forecasts/") for k in outputs)):
        raise ValueError("diverged runs write no forecasts (M10)")
    done = {
        "schema_version": SCHEMA_VERSION, "run_id": spec.run_id, "spec": spec.to_dict(),
        "config_hash": record["config_hash"], "code_hash": record["code_hash"], "image_hash": record["image_hash"],
        "status": record["status"], "outputs": outputs, "sealed_outputs": dict(sealed_files or {}),
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "cluster": record["cluster"], "host": record["host"], "slurm_job_id": record["slurm_job_id"],
        "array_task_id": record["array_task_id"], "attempt": record["attempt"],
    }
    write_json(tmp / "DONE.json", done)
    return done


def publish(tmp: Path, final: Path) -> str:
    """Rename the finished temp dir into place. Returns 'published', 'duplicate_identical' or
    'duplicate_mismatch' (a second completion whose outputs differ: kept beside it as .dup-*, alarm)."""
    final.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(tmp, final)
        return "published"
    except OSError:
        if not (final / "DONE.json").exists():
            raise
    a = json.loads((final / "DONE.json").read_text())["outputs"]
    b = json.loads((tmp / "DONE.json").read_text())["outputs"]
    a.pop("record.json", None), b.pop("record.json", None)  # host/time fields legitimately differ
    if a == b:
        shutil.rmtree(tmp)
        return "duplicate_identical"
    os.rename(tmp, final.parent / f"{final.name}.dup-{tmp.name.rsplit('.tmp-', 1)[-1]}")
    return "duplicate_mismatch"


# ---- readers ----------------------------------------------------------------------------------------
def read_done(final: Path) -> dict | None:
    p = Path(final) / "DONE.json"
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def is_finished(final: Path, config_hash: str, code_hash: str, verify_outputs: bool = False) -> bool:
    d = read_done(final)
    if d is None or d.get("config_hash") != config_hash or d.get("code_hash") != code_hash:
        return False
    if verify_outputs:
        for rel, h in d["outputs"].items():
            if sha256_file(Path(final) / rel) != h:
                return False
        for absp, h in d.get("sealed_outputs", {}).items():
            if sha256_file(absp) != h:
                return False
    return True


def load_forecast(path: Path) -> np.ndarray:
    """Forecast in data units, float32 [n, levels, H] = float16 file * s_w."""
    z = np.load(path, allow_pickle=False)
    s = np.load(scale_path(path), allow_pickle=False)
    if z.dtype != FORECAST_DTYPE or s.dtype != SCALE_DTYPE or s.shape != (len(z),):
        raise ValueError(f"bad forecast pair {path}")
    return z.astype(np.float32) * s[:, None, None]


def load_forecast_scaled(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(float16 q / s_w memmap, float32 s_w): for scale-free metrics without materialising float32."""
    return np.load(path, mmap_mode="r", allow_pickle=False), np.load(scale_path(path), allow_pickle=False)
