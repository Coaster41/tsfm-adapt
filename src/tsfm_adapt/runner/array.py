"""Array runner (D1, D3, E1): one Slurm array task = a fixed list of whole cells from tasks.json.

    python -m tsfm_adapt.runner.array --submission <name> [--task N]      (inside the image; grid_job.sh)

1. start event (O_EXCL; CONTRACTS §5);
2. stage this task's models and datasets into the per-node cache (scripts/slurm/nodecache.sh), hold a
   shared lock on each entry for the job's lifetime, and point HF / the frozen tables at local views;
3. heartbeat: the executor beats on every step; a daemon thread also beats every 60 s, so long inference
   phases never look stale (the file is still rewritten at most every 180 s);
4. run the cells in order with train's ``execute_cell`` (finished runs are skipped by their DONE; attempt
   markers cap each run at 3 attempts); fp32 follow-ups (§4.3) go to jobs/<submission>/followups/;
5. end event with exit reason, elapsed, GPU-seconds (spend) and every run's outcome.
SIGTERM/SIGINT/SIGUSR1 (preemption, scancel, time limit): sigterm + end events, then exit 143 (Slurm
requeues spot jobs; the resubmission restarts unfinished runs from step 0). No claiming, no polling.

GPU packing (markov-2, submission ``pack`` = k > 1): grid_job.sh starts k runner processes on the element's
one GPU, slot s running task ``element * k + s``. Each slot has its own job key ``<array>_<element>.p<s>``
(heartbeat and events; train's heartbeat key is overridden), and its GPU-seconds are elapsed / k.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from tsfm_adapt.contracts import SCHEMA_VERSION
from tsfm_adapt.contracts import status as st
from tsfm_adapt.contracts.runspec import PROTOCOL_ROWS, CellSpec
from tsfm_adapt.runner.bundles import read_submission
from tsfm_adapt.runner.hfcache import ROSTER, repo_dir

HB_THREAD_EVERY_S = 60


class Job:
    def __init__(self, nas_root: Path, cluster: str, submission: str, task: int, env: dict | None = None,
                 time_limit_s: float = 0.0, n_gpus: int = 1, pack: int = 1, slot: int = 0):
        self.env = dict(os.environ if env is None else env)
        self.nas_root, self.cluster, self.submission, self.task = Path(nas_root), cluster, submission, task
        self.status_root = self.nas_root / "status"
        self.pack, self.slot = int(pack), int(slot)
        self.key = st.job_key(self.env) + (f".p{self.slot}" if self.pack > 1 else "")
        self.restart = int(self.env.get("SLURM_RESTART_COUNT", 0) or 0)
        self.t0 = time.time()
        self.time_limit_s = float(time_limit_s)
        self.n_gpus = n_gpus
        self.runs: dict[str, str] = {}
        self.errors: dict[str, str] = {}  # run_id -> short error text (OOM classification by the monitor)
        self.ended = False
        self._lock = threading.Lock()

    def _base(self, event: str) -> dict:
        e = self.env
        return {"schema_version": SCHEMA_VERSION, "event": event, "utc": st.utcnow(), "cluster": self.cluster,
                "host": socket.gethostname(),
                "job_key": self.key, "slurm_job_id": e.get("SLURM_JOB_ID", ""),
                "array_job_id": e.get("SLURM_ARRAY_JOB_ID", ""), "array_task_id": e.get("SLURM_ARRAY_TASK_ID", ""),
                "restart_count": self.restart, "submission": self.submission, "bundle": self.task,
                "gpu_name": e.get("TSFM_GPU_NAME", ""), "n_gpus": self.n_gpus, "time_limit_s": self.time_limit_s,
                "release": e.get("TSFM_RELEASE", ""), "image_sha256": e.get("TSFM_IMAGE_SHA256", ""),
                "python": platform.python_version(), "pack": self.pack, "pack_slot": self.slot}

    def event(self, event: str, **extra) -> None:
        try:
            st.write_job_event(self.status_root, {**self._base(event), **extra})
        except FileExistsError:
            pass  # an event is written once per (job, restart); a second writer loses silently

    def end(self, reason: str) -> None:
        with self._lock:
            if self.ended:
                return
            self.ended = True
            el = time.time() - self.t0
            self.event("end", exit_reason=reason, elapsed_s=round(el, 1), gpu_seconds=round(el * self.n_gpus / self.pack, 1),
                       runs=dict(self.runs), run_errors=dict(self.errors))


# ------------------------------------------------------------------------------------------- staging
def _nodecache(code_root: Path, *args: str) -> Path:
    p = subprocess.run(["bash", str(code_root / "scripts" / "slurm" / "nodecache.sh"), *args],
                       capture_output=True, text=True)
    sys.stderr.write(p.stderr)
    if p.returncode:
        raise RuntimeError(f"nodecache {' '.join(args)} failed")
    return Path(p.stdout.strip())


_HELD: list[int] = []


def _hold(cache_root: Path, kind: str, key: str) -> None:
    fd = os.open(cache_root / "locks" / f"{kind}@{key}.lock", os.O_RDWR | os.O_CREAT, 0o640)
    fcntl.flock(fd, fcntl.LOCK_SH)  # same lock type as flock(1): blocks eviction/gc of this entry
    _HELD.append(fd)


def _manifest_sha(nas_root: Path, area: str, dataset: str, csv_sha: str) -> str:
    if csv_sha:
        return csv_sha
    import hashlib
    return hashlib.sha256((nas_root / "data" / area / dataset / "MANIFEST.json").read_bytes()).hexdigest()


def stage(job: Job, models: list[str], datasets: list[str], code_root: Path, cache_root: Path,
          job_dir: Path, datasets_csv: Path | None) -> dict[str, Path]:
    """Copy models/datasets to the node cache; build local views. Returns {'hf': ..., 'nas_view': ...}."""
    import csv
    hub = job_dir / "hub"
    view = job_dir / "nasview"
    hub.mkdir(parents=True, exist_ok=True)
    rows = {}
    if datasets_csv and datasets_csv.exists():
        with open(datasets_csv) as f:
            rows = {r["dataset_id"]: r for r in csv.DictReader(f)}
    hf = job.nas_root / "hf_cache"
    for m in models:
        repo, _ = ROSTER[m]
        mans = list((hf / "manifests").glob(f"{repo.replace('/', '--')}@*.json"))
        if len(mans) != 1:
            raise RuntimeError(f"{m}: expected one manifest in {hf / 'manifests'}, found {len(mans)}")
        rev = json.loads(mans[0].read_text())["revision"]
        key = f"{repo.replace('/', '--')}.{rev}"
        local = _nodecache(code_root, "dir", "models", key, str(repo_dir(hf, repo)))
        _hold(cache_root, "models", key)
        link = hub / repo_dir(Path("."), repo).name
        if not link.exists():
            os.symlink(local, link)
    for d in datasets:
        r = rows.get(d, {})
        for area, col in (("processed", "processed_sha256"), ("frozen", "frozen_sha256")):
            key = f"{d}-{area[0]}.{_manifest_sha(job.nas_root, area, d, r.get(col, ''))[:16]}"
            local = _nodecache(code_root, "dir", "data", key, str(job.nas_root / "data" / area / d))
            _hold(cache_root, "data", key)
            tgt = view / "data" / area / d
            tgt.parent.mkdir(parents=True, exist_ok=True)
            if not tgt.exists():
                os.symlink(local, tgt)
    return {"hf": hub, "nas_view": view}


# ------------------------------------------------------------------------------------------- main
def run_task(job: Job, task: dict, *, executor, code_root: Path, cache_root: Path, job_dir: Path,
             stage_inputs: bool = True, image_hash: str = "", code_hash: str = "") -> int:
    job.event("start", n_cells=len(task["cells"]), worst_s=task.get("worst_s"))
    stop = threading.Event()

    def on_signal(signum, _frame):
        stop.set()
        job.event("sigterm", signal=signal.Signals(signum).name, elapsed_s=round(time.time() - job.t0, 1))
        near_limit = job.time_limit_s and (time.time() - job.t0) >= job.time_limit_s - 300
        job.end("time_limit" if near_limit else "sigterm")
        os._exit(143)

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(s, on_signal)

    cells = [CellSpec.from_dict(c) for c in task["cells"]]
    try:
        nas_view = job.nas_root
        if stage_inputs:
            views = stage(job, task["models"], task["datasets"], code_root, cache_root, job_dir,
                          code_root / "data" / "datasets.csv")
            os.environ["HF_HOME"] = os.environ["HF_HUB_CACHE"] = str(views["hf"])
            os.environ["HF_HUB_OFFLINE"] = "1"
            nas_view = views["nas_view"]
        runs_total = sum(PROTOCOL_ROWS[c.budget]["runs_per_cell"] for c in cells)
        hb = executor.make_heartbeat(job.status_root, job.cluster, job.submission, runs_total, job.time_limit_s)
        if isinstance(getattr(hb, "fields", None), dict):
            hb.fields["job_key"] = job.key  # packed slots: one heartbeat file each
        hb_lock = threading.Lock()
        raw_beat = hb.beat

        def beat(*a, **k):
            with hb_lock:
                return raw_beat(*a, **k)

        hb.beat = beat
        hb.beat(force=True, phase="staging")

        def pulse():
            while not stop.wait(HB_THREAD_EVERY_S):
                try:
                    hb.beat()
                except Exception:  # noqa: BLE001
                    pass

        threading.Thread(target=pulse, daemon=True).start()
        ctx = executor.make_context(results_root=job.nas_root / "results", status_root=job.status_root,
                                    nas_root=nas_view, cluster=job.cluster, code_hash=code_hash,
                                    image_hash=image_hash, heartbeat=hb, packed=job.pack > 1)
        for c in cells:
            if stop.is_set():
                break
            try:
                res = executor.execute_cell(c, ctx)
            except Exception as e:  # noqa: BLE001  (a cell-level crash must not take the other cells down)
                print(f"[runner] cell {c.cell_id} raised {type(e).__name__}: {e}", flush=True)
                for r in c.sweep_runs():
                    job.runs.setdefault(r.run_id, "failed")
                    job.errors.setdefault(r.run_id, f"cell raised {type(e).__name__}: {e}"[:300])
                continue
            job.runs.update(res.runs)
            job.errors.update({k: str(v)[:300] for k, v in (getattr(res, "errors", None) or {}).items()})
            print(json.dumps({"cell": c.cell_id, "status": res.status, "selected_lr": res.selected_lr}), flush=True)
            for f in getattr(res, "fp32_followup", []) or []:
                _write_followup(job, f, c)
        stop.set()
        hb.beat(force=True, phase="idle")
        job.end("completed")
        return 0
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        for c in cells:
            for r in c.sweep_runs():
                job.runs.setdefault(r.run_id, "not_started")
        job.end("error")
        print(f"[runner] task failed: {type(e).__name__}: {e}", flush=True)
        return 1


def _write_followup(job: Job, cell_dict: dict, source: CellSpec) -> None:
    c = CellSpec.from_dict(cell_dict)
    d = job.nas_root / "jobs" / job.submission / "followups"
    d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / f"{c.cell_id}.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)
    except FileExistsError:
        return
    with os.fdopen(fd, "w") as f:
        json.dump({"cell": c.to_dict(), "reason": "fp32_fallback", "from": source.cell_id, "utc": st.utcnow()}, f)


def main(argv=None) -> int:
    from tsfm_adapt.settings import get_settings
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=os.environ.get("TSFM_SUBMISSION"))
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1")))
    ap.add_argument("--slot", type=int, default=0, help="packing slot (grid_job.sh)")
    ap.add_argument("--no-stage", action="store_true", help="read models/data from the NAS directly (tests)")
    a = ap.parse_args(argv)
    s = get_settings()
    sub, tasks = read_submission(s.nas.jobs, a.submission)
    if sub["cluster"] != s.cluster:
        raise SystemExit(f"submission is for {sub['cluster']}, this is {s.cluster}")
    if a.task >= len(tasks):  # last packed element may have empty slots
        print(f"[runner] task {a.task} beyond {len(tasks)} tasks: nothing to do", flush=True)
        return 0
    task = tasks[a.task]
    assert task["task"] == a.task
    tl = float(os.environ.get("TSFM_TIME_LIMIT_S") or sub["time_limit_s"])
    job = Job(s.nas.root, s.cluster, a.submission, a.task, time_limit_s=tl, pack=int(sub.get("pack", 1)),
              slot=a.slot)
    executor = importlib.import_module(os.environ.get("TSFM_EXECUTOR_MODULE", "tsfm_adapt.runner.executor"))
    job_dir = s.local_scratch / "jobs" / job.key
    job_dir.mkdir(parents=True, exist_ok=True)
    return run_task(job, task, executor=executor, code_root=s.repo, cache_root=s.cache_root, job_dir=job_dir,
                    stage_inputs=not a.no_stage, image_hash=os.environ.get("TSFM_IMAGE_SHA256", ""),
                    code_hash=os.environ.get("TSFM_CODE_HASH", sub["release"]))


if __name__ == "__main__":
    sys.exit(main())
