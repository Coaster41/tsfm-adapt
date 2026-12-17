"""Run a list of cells in this process: ``python -m tsfm_adapt.finetune.cli CELLS.json --results DIR``.

``CELLS.json`` is a list of ``CellSpec.to_dict()`` entries (infra's bundle format lists the same). This
is a thin local driver for tests, gates and packing; on the clusters infra's array runner calls
``cell.execute_cell`` itself and owns job events. Prints one JSON line per cell result and writes all
results to ``--report`` if given.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from tsfm_adapt.contracts.runspec import CellSpec
from tsfm_adapt.finetune.cell import execute_cell
from tsfm_adapt.finetune.heartbeat import Heartbeat
from tsfm_adapt.finetune.run import ExecContext


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", type=Path)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--status", type=Path, default=None)
    ap.add_argument("--nas-root", type=Path, default=None)
    ap.add_argument("--datasets-csv", type=Path, default=None)
    ap.add_argument("--schedule-override", default=None, help='JSON, e.g. {"step_cap": 50} (tests only)')
    ap.add_argument("--local-root", type=Path, default=None, help="node-local ΔW/adapter staging (default LOCAL_SCRATCH)")
    ap.add_argument("--packed", action="store_true")
    ap.add_argument("--cluster", default=os.environ.get("TSFM_CLUSTER", "local"))
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cells = [CellSpec.from_dict(d) for d in json.loads(a.cells.read_text())]
    hb = Heartbeat(a.status, a.cluster, runs_total=0) if a.status else Heartbeat.null()
    ctx = ExecContext(results_root=a.results, device=a.device, status_root=a.status, nas_root=a.nas_root,
                      datasets_csv=a.datasets_csv, cluster=a.cluster, packed=a.packed, local_root=a.local_root,
                      schedule_override=json.loads(a.schedule_override) if a.schedule_override else None,
                      heartbeat=hb)
    results = []
    for c in cells:
        t0 = time.time()
        r = execute_cell(c, ctx).to_dict() | {"wall_s": round(time.time() - t0, 1)}
        print(json.dumps(r), flush=True)
        results.append(r)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
