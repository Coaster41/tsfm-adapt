"""Heartbeats, job events and attempt markers (docs/CONTRACTS.md §5).

Written by the array runner and the training loop's hooks; read only by the monitor on markov-2.
All files live on the NAS under ``status/``; every write is either temp-then-``os.replace``
(heartbeats) or an ``O_EXCL`` create of a new file (events, attempts), so readers never see a
partial file and no two writers share a file.

NFS lag: another host may see a new or updated file up to ~60 s late (attribute caching). The
monitor therefore (a) never treats "file missing" as "job dead" within ``NFS_LAG_S`` of the
expected time, and (b) judges staleness by the heartbeat's own ``seq`` advancing between two
of its polls, with the writer's ``utc`` only as a secondary check (clock skew across clusters).

    status/heartbeats/<cluster>/<job_key>.json                     overwritten every HEARTBEAT_EVERY_S
    status/jobs/<cluster>/<job_key>/<event>-r<restart>.json        one file per event, never rewritten
    status/attempts/<run_id>/attempt-<k>.json                      k = 1..MAX_ATTEMPTS, O_EXCL
    status/squeue.txt                                              Coen's one-shot paste (E3)

``job_key`` = ``<array_job_id>_<array_task_id>`` for arrays, ``<job_id>`` otherwise.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

from tsfm_adapt.contracts import SCHEMA_VERSION

HEARTBEAT_EVERY_S = 180
NFS_LAG_S = 60
STALE_AFTER_S = 3 * HEARTBEAT_EVERY_S + NFS_LAG_S
MAX_ATTEMPTS = 3
EVENTS = ("start", "end", "sigterm")
EXIT_REASONS = ("completed", "time_limit", "sigterm", "error", "node_fail")
PHASES = ("staging", "zs", "train", "eval", "select", "write", "idle")

HEARTBEAT_FIELDS = {
    "schema_version", "seq", "utc", "cluster", "host", "job_key", "slurm_job_id", "array_task_id",
    "restart_count", "submission", "phase", "cell_id", "run_id", "step", "step_cap",
    "last_val_loss", "best_val_loss",  # validation only
    "gpu_mem_alloc_gb", "gpu_mem_reserved_gb", "elapsed_s", "time_limit_s",
    "runs_done", "runs_total",
}
JOB_EVENT_FIELDS = {
    "schema_version", "event", "utc", "cluster", "host", "job_key", "slurm_job_id", "array_job_id",
    "array_task_id", "restart_count", "submission", "bundle", "gpu_name", "n_gpus", "time_limit_s",
}
JOB_END_FIELDS = JOB_EVENT_FIELDS | {"exit_reason", "elapsed_s", "gpu_seconds", "runs"}
# runs: {run_id: one of RUN_OUTCOMES}
RUN_OUTCOMES = ("done", "skipped_done", "diverged", "fp32_fallback", "failed", "attempts_exhausted", "not_started")

# §9.4 status whitelist: the only run-record fields the monitor and the daily report may read.
STATUS_WHITELIST = ("run_id", "cell_id", "status", "divergence_reason", "steps_run", "wall_s",
                    "val_loss_step0", "ft_effect_val_loss", "deployed_val_loss", "cap_hit",
                    "selected_lr", "fp32_fallback", "attempt")


def whitelisted(record: dict) -> dict:
    """Project a run record (or DONE) onto the §9.4 whitelist; the daily report uses only this."""
    return {k: record[k] for k in STATUS_WHITELIST if k in record}


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def job_key(env: dict | None = None) -> str:
    e = os.environ if env is None else env
    if e.get("SLURM_ARRAY_JOB_ID"):
        return f"{e['SLURM_ARRAY_JOB_ID']}_{e.get('SLURM_ARRAY_TASK_ID', '0')}"
    return e.get("SLURM_JOB_ID") or f"local-{os.getpid()}"


def heartbeat_path(status_root: Path, cluster: str, key: str) -> Path:
    return Path(status_root) / "heartbeats" / cluster / f"{key}.json"


def job_event_path(status_root: Path, cluster: str, key: str, event: str, restart: int) -> Path:
    if event not in EVENTS:
        raise ValueError(event)
    return Path(status_root) / "jobs" / cluster / key / f"{event}-r{restart}.json"


def write_heartbeat(status_root: Path, hb: dict) -> None:
    missing = HEARTBEAT_FIELDS - {"schema_version"} - hb.keys()  # the writer sets schema_version
    if missing:
        raise ValueError(f"heartbeat missing {sorted(missing)}")
    p = heartbeat_path(status_root, hb["cluster"], hb["job_key"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps({**hb, "schema_version": SCHEMA_VERSION}, allow_nan=False))
    os.replace(tmp, p)


def write_job_event(status_root: Path, ev: dict) -> Path:
    req = JOB_END_FIELDS if ev.get("event") == "end" else JOB_EVENT_FIELDS
    missing = req - {"schema_version"} - ev.keys()  # the writer sets schema_version
    if missing:
        raise ValueError(f"job event missing {sorted(missing)}")
    p = job_event_path(status_root, ev["cluster"], ev["job_key"], ev["event"], int(ev["restart_count"]))
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)  # never overwrite an event
    with os.fdopen(fd, "w") as f:
        json.dump({**ev, "schema_version": SCHEMA_VERSION}, f, allow_nan=False)
    return p


def claim_attempt(status_root: Path, run_id: str, info: dict) -> int | None:
    """Create the next free attempt marker; return its number, or None after MAX_ATTEMPTS (flag the run)."""
    d = Path(status_root) / "attempts" / run_id
    d.mkdir(parents=True, exist_ok=True)
    for k in range(1, MAX_ATTEMPTS + 1):
        try:
            fd = os.open(d / f"attempt-{k}.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w") as f:
            json.dump({**info, "attempt": k, "utc": utcnow()}, f)
        return k
    return None


def read_json_tolerant(p: Path) -> dict | None:
    """Monitor-side read: missing or (impossible with os.replace, but cheap to guard) partial -> None."""
    try:
        return json.loads(Path(p).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def is_stale(prev: dict | None, cur: dict | None, seconds_between_polls: float, now_utc: dt.datetime) -> bool:
    """Stale if the heartbeat's seq has not advanced over > STALE_AFTER_S of monitor time, or its own
    utc is older than STALE_AFTER_S (both thresholds include the NFS lag)."""
    if cur is None:
        return False  # missing is 'not started / pending or failed', not 'stale' (E3)
    t = dt.datetime.fromisoformat(cur["utc"])
    if (now_utc - t).total_seconds() > STALE_AFTER_S:
        return True
    return prev is not None and prev.get("seq") == cur.get("seq") and seconds_between_polls > STALE_AFTER_S
