"""Bridge from the array runner to train's cell executor (WORKSTREAMS hand-off train -> infra).

The runner only uses these three names, so a test (or a later executor) can provide a module with the
same functions via ``$TSFM_EXECUTOR_MODULE``. Train's code is imported lazily: the runner stages the node
and writes its start event before torch is imported.
"""

from __future__ import annotations

from pathlib import Path


def make_heartbeat(status_root: Path, cluster: str, submission: str, runs_total: int, time_limit_s: float):
    from tsfm_adapt.finetune.heartbeat import Heartbeat
    return Heartbeat(status_root, cluster, submission=submission, runs_total=runs_total, time_limit_s=time_limit_s)


def make_context(*, results_root: Path, status_root: Path, nas_root: Path, cluster: str, code_hash: str,
                 image_hash: str, heartbeat, packed: bool = False):
    """M10: D14 checkpoints are off; ΔW/adapters stage under LOCAL_SCRATCH (ExecContext.local_root default).
    ``packed`` is recorded in the run record (k runner processes share the GPU)."""
    from tsfm_adapt.finetune.run import ExecContext
    return ExecContext(results_root=results_root, status_root=status_root, nas_root=nas_root, cluster=cluster,
                       code_hash=code_hash, image_hash=image_hash, heartbeat=heartbeat, packed=packed)


def execute_cell(cell, ctx):
    from tsfm_adapt.finetune.cell import execute_cell as run
    return run(cell, ctx)  # CellResult: .status, .selected_lr, .runs {run_id: outcome}, .fp32_followup
