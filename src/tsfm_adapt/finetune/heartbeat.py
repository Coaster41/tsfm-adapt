"""Heartbeat hook for the training loop (CONTRACTS §5, ``contracts.status``).

The runner (infra) builds one ``Heartbeat`` per job with the job-level fields and passes it to
``execute_cell``; the executor and the loop call :meth:`beat` freely (every step is fine): the file
is rewritten at most every ``HEARTBEAT_EVERY_S`` seconds, or at once when the run or cell changes
(phase flips between train and eval do not force a write: NFS).
Fields are validation-side only. ``Heartbeat.null()`` is a no-op for tests and local runs.
"""

from __future__ import annotations

import os
import socket
import time
from pathlib import Path

from tsfm_adapt.contracts import SCHEMA_VERSION
from tsfm_adapt.contracts import status as st


class Heartbeat:
    def __init__(self, status_root: Path | None, cluster: str, submission: str = "", runs_total: int = 0,
                 time_limit_s: float = 0.0, env: dict | None = None, every_s: float = st.HEARTBEAT_EVERY_S,
                 clock=time.monotonic):
        e = os.environ if env is None else env
        self.root = Path(status_root) if status_root else None
        self.every_s, self.clock = every_s, clock
        self.t0 = clock()
        self.last_write = -1e18
        self.seq = 0
        self.writes = 0
        self.fields = {
            "schema_version": SCHEMA_VERSION, "cluster": cluster, "host": socket.gethostname(), "job_key": st.job_key(e),
            "slurm_job_id": e.get("SLURM_JOB_ID", ""), "array_task_id": e.get("SLURM_ARRAY_TASK_ID", ""),
            "restart_count": int(e.get("SLURM_RESTART_COUNT", 0) or 0), "submission": submission,
            "phase": "staging", "cell_id": None, "run_id": None, "step": 0, "step_cap": 0,
            "last_val_loss": None, "best_val_loss": None, "gpu_mem_alloc_gb": 0.0, "gpu_mem_reserved_gb": 0.0,
            "elapsed_s": 0.0, "time_limit_s": float(time_limit_s), "runs_done": 0, "runs_total": int(runs_total),
        }

    @classmethod
    def null(cls) -> "Heartbeat":
        return cls(None, "local")

    def beat(self, force: bool = False, **kw) -> bool:
        changed = any(k in ("run_id", "cell_id") and self.fields.get(k) != v for k, v in kw.items())
        for k, v in kw.items():
            if k not in st.HEARTBEAT_FIELDS:
                raise KeyError(f"not a heartbeat field: {k}")
            self.fields[k] = _finite_or_none(v)
        now = self.clock()
        if not (force or changed or now - self.last_write >= self.every_s):
            return False
        self.last_write = now
        self.seq += 1
        self.fields.update(seq=self.seq, utc=st.utcnow(), elapsed_s=round(now - self.t0, 1), **_gpu_mem())
        if self.root is not None:
            st.write_heartbeat(self.root, dict(self.fields))
        self.writes += 1
        return True


def _finite_or_none(v):
    if isinstance(v, float) and v != v or v in (float("inf"), float("-inf")):
        return None
    return v


def _gpu_mem() -> dict:
    try:
        import torch

        if torch.cuda.is_available():
            return {"gpu_mem_alloc_gb": round(torch.cuda.memory_allocated() / 2**30, 3),
                    "gpu_mem_reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 3)}
    except Exception:  # noqa: BLE001
        pass
    return {}
