"""End-to-end GPU cell tests, one per method (skipped without CUDA or data), checked against CONTRACTS
with ``finetune.check_outputs`` (validation side only; no test target is read).

Default: the m4_hourly fixture in frozen-table format under ``$TSFM_FX`` (``protocol.pilot_frozen``, id
``m4h_fx``), budget 64, short schedule (cap 40). With ``TSFM_GPU_TEST_DATASET`` set, the real frozen
tables on the NAS are used instead (``TSFM_GPU_TEST_BUDGET``, default 64) with the real protocol
schedule unless ``TSFM_GPU_TEST_SHORT=1``; outputs go to ``TSFM_GPU_TEST_OUT`` (else pytest's tmp dir).
    PYTHONPATH=src python -m tsfm_adapt.protocol.pilot_frozen m4_hourly --root $TSFM_FX --id m4h_fx --unseen
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from tsfm_adapt.contracts import runspec as rs

FX = Path(os.environ.get("TSFM_FX", "/nonexistent"))
MODEL = os.environ.get("TSFM_GPU_TEST_MODEL", "chronos2-28m")
REAL = os.environ.get("TSFM_GPU_TEST_DATASET")
BUDGET = int(os.environ.get("TSFM_GPU_TEST_BUDGET", "64"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (REAL or (FX / "datasets.csv").exists()),
                                reason="needs CUDA and the m4h_fx fixture or TSFM_GPU_TEST_DATASET")


@pytest.mark.parametrize("method", ["head", "lora", "full"])
def test_gpu_cell(method, tmp_path):
    from tsfm_adapt.finetune.cell import execute_cell
    from tsfm_adapt.finetune.check_outputs import check_root
    from tsfm_adapt.finetune.heartbeat import Heartbeat
    from tsfm_adapt.finetune.run import _DATASET_CACHE, ExecContext

    _DATASET_CACHE.clear()
    root = Path(os.environ["TSFM_GPU_TEST_OUT"]) / f"{REAL}_b{BUDGET}_{method}" if os.environ.get(
        "TSFM_GPU_TEST_OUT") else tmp_path
    nas, csv = (None, None) if REAL else (FX, FX / "datasets.csv")
    short = not REAL or os.environ.get("TSFM_GPU_TEST_SHORT") == "1"
    hb = Heartbeat(root / "status", "markov2", runs_total=12)
    ctx = ExecContext(results_root=root / "results", device="cuda", nas_root=nas, datasets_csv=csv,
                      status_root=root / "status", cluster="markov2", local_root=root / "local", heartbeat=hb,
                      schedule_override={"step_cap": 40, "eval_every": 20, "patience": 2} if short else None,
                      accept_tables_schema1=bool(REAL))  # NAS tables are schema 1 (lead bug, TRAIN_REPORT)
    cell = rs.CellSpec(MODEL, REAL or "m4h_fx", method, BUDGET)
    res = execute_cell(cell, ctx)
    rep = res.to_dict()
    (root / "cell_report.json").write_text(json.dumps(rep, indent=1))
    assert res.status == "complete", rep
    chk = check_root(ctx.results_root, ctx.local_root, ctx.status_root, [rep], nas, csv)
    (root / "check.json").write_text(json.dumps(chk, indent=1))
    assert chk["n_issues"] == 0, chk["issues"][:20]
    assert chk["n_heartbeats"] >= 1
    assert chk["n_sidecars"] == (3 if method in ("head", "lora") else 0)  # chronos2-28m b64/512: no ΔW
