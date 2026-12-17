"""Infra smoke executor: exercises the full job path (staging, image, heartbeats, events, signals) without
training. Select with ``TSFM_EXECUTOR_MODULE=tsfm_adapt.runner.smoke_executor``. Each cell "runs" its
sweep + seed runs for ``TSFM_SMOKE_SECONDS`` (default 20) seconds, beating every second; it imports torch
and touches the GPU once so the image's CUDA path is exercised. It writes no run outputs.
Also used by the monitor test (E5): ``TSFM_SMOKE_HANG=<s>`` stops heartbeats <s> seconds after start (the job
keeps running: stale), ``TSFM_SMOKE_FAIL=1`` reports a failed run.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from tsfm_adapt.contracts import status as st


@dataclass
class SmokeResult:
    status: str
    selected_lr: str | None
    runs: dict = field(default_factory=dict)
    fp32_followup: list = field(default_factory=list)


class SmokeHeartbeat:
    """Minimal heartbeat with the contract fields (train's class is used in real jobs)."""

    def __init__(self, status_root, cluster, submission, runs_total, time_limit_s, every_s=st.HEARTBEAT_EVERY_S):
        e = os.environ
        self.root, self.every_s, self.t0, self.last, self.seq = status_root, every_s, time.monotonic(), -1e18, 0
        self.fields = {"schema_version": 1, "cluster": cluster, "host": os.uname().nodename, "job_key": st.job_key(),
                       "slurm_job_id": e.get("SLURM_JOB_ID", ""), "array_task_id": e.get("SLURM_ARRAY_TASK_ID", ""),
                       "restart_count": int(e.get("SLURM_RESTART_COUNT", 0) or 0), "submission": submission,
                       "phase": "staging", "cell_id": None, "run_id": None, "step": 0, "step_cap": 0,
                       "last_val_loss": None, "best_val_loss": None, "gpu_mem_alloc_gb": 0.0,
                       "gpu_mem_reserved_gb": 0.0, "elapsed_s": 0.0, "time_limit_s": float(time_limit_s),
                       "runs_done": 0, "runs_total": runs_total}

    def beat(self, force=False, **kw):
        hang = os.environ.get("TSFM_SMOKE_HANG")
        if hang and time.monotonic() - self.t0 > float(hang):
            return False
        changed = any(k in ("phase", "run_id", "cell_id") and self.fields.get(k) != v for k, v in kw.items())
        self.fields.update(kw)
        now = time.monotonic()
        if not (force or changed or now - self.last >= self.every_s):
            return False
        self.last, self.seq = now, self.seq + 1
        self.fields.update(seq=self.seq, utc=st.utcnow(), elapsed_s=round(now - self.t0, 1))
        st.write_heartbeat(self.root, dict(self.fields))
        return True


def make_heartbeat(status_root, cluster, submission, runs_total, time_limit_s):
    return SmokeHeartbeat(status_root, cluster, submission, runs_total, time_limit_s)


def make_context(**kw):
    try:
        import torch
        if torch.cuda.is_available():
            a = torch.randn(1024, 1024, device="cuda")
            kw["gpu_check"] = float((a @ a).sum().item())
    except Exception as e:  # noqa: BLE001
        kw["gpu_check"] = repr(e)
    return kw


def execute_cell(cell, ctx):
    hb = ctx["heartbeat"]
    secs = float(os.environ.get("TSFM_SMOKE_SECONDS", "20"))
    runs = cell.sweep_runs() + cell.seed_runs(cell.row["lr_mults"][1])
    out = {}
    for i, r in enumerate(runs):
        t_end = time.monotonic() + secs / len(runs)
        step = 0
        while time.monotonic() < t_end:
            step += 1
            hb.beat(phase="train", cell_id=cell.cell_id, run_id=r.run_id, step=step, step_cap=cell.row["step_cap"])
            time.sleep(1.0)
        out[r.run_id] = "failed" if (os.environ.get("TSFM_SMOKE_FAIL") and i == 0) else "done"
        hb.beat(runs_done=hb.fields.get("runs_done", 0) + 1)
    status = "incomplete" if "failed" in out.values() else "complete"
    return SmokeResult(status, cell.row["lr_mults"][1], out)
