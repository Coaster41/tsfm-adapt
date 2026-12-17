"""Lead smoke executor (phase B, 12-17): the real train executor through the real runner, with a short schedule
and outputs kept away from the grid. Select with ``TSFM_EXECUTOR_MODULE=tsfm_adapt.runner.train_smoke_executor``.

- Schedule override ``step_cap = $TSFM_SMOKE_STEPS`` (default 50), patience large (enters the config hash, so
  smoke DONEs never count as finished grid runs).
- Results under ``$NAS_ROOT/smoke/results`` and attempt markers under ``$NAS_ROOT/smoke/status`` (smoke run IDs
  equal grid run IDs; the grid's ``results/`` and ``status/attempts/`` stay untouched). Runner start/end events
  and heartbeats still go to ``status/`` under the smoke submission name (exercises the monitor).
"""

from __future__ import annotations

import os
from pathlib import Path

from tsfm_adapt.runner import executor as _real

make_heartbeat = _real.make_heartbeat
execute_cell = _real.execute_cell


def smoke_local_root(smoke_root: Path) -> Path:
    """Node-local ΔW/adapter staging of one smoke root (staging is keyed by run_id; smoke roots reuse run IDs)."""
    import hashlib
    from tsfm_adapt.settings import get_settings
    return get_settings().local_scratch / "smoke" / hashlib.sha1(str(Path(smoke_root)).encode()).hexdigest()[:12]


def make_context(*, results_root: Path, status_root: Path, nas_root: Path, cluster: str, code_hash: str,
                 image_hash: str, heartbeat, packed: bool = False):
    smoke = Path(os.environ.get("TSFM_SMOKE_ROOT") or Path(status_root).parent / "smoke")
    ctx = _real.make_context(results_root=smoke / "results", status_root=smoke / "status", nas_root=nas_root,
                             cluster=cluster, code_hash=code_hash, image_hash=image_hash, heartbeat=heartbeat,
                             packed=packed)
    ctx.local_root = smoke_local_root(smoke)  # concurrent smoke roots on one node never share ΔW/adapter staging
    steps = int(os.environ.get("TSFM_SMOKE_STEPS", "50"))
    ctx.schedule_override = {"step_cap": steps, "patience": 1000}
    if os.environ.get("TSFM_SMOKE_DEVICE"):  # tests only (CPU dry runs of the gates dispatcher)
        ctx.device = os.environ["TSFM_SMOKE_DEVICE"]
    return ctx
