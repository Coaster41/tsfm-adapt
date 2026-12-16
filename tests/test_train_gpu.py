"""End-to-end GPU cell tests, one per method (skipped without CUDA or the fixture).

Fixture: m4_hourly in the frozen-table format (``protocol.pilot_frozen``, id ``m4h_fx``, 20% unseen
entities), under ``$TSFM_FX``. Short schedule override (cap 40) so a cell takes about a minute.
    PYTHONPATH=src python -m tsfm_adapt.protocol.pilot_frozen m4_hourly --root $TSFM_FX --id m4h_fx --unseen
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tsfm_adapt.contracts import outputs as out
from tsfm_adapt.contracts import runspec as rs

FX = Path(os.environ.get("TSFM_FX", "/nonexistent"))
MODEL = os.environ.get("TSFM_GPU_TEST_MODEL", "chronos2-28m")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (FX / "datasets.csv").exists(),
                                reason="needs CUDA and the m4h_fx fixture")


@pytest.mark.parametrize("method", ["head", "lora", "full"])
def test_gpu_cell(method, tmp_path):
    from tsfm_adapt.finetune.cell import execute_cell
    from tsfm_adapt.finetune.run import ExecContext, _DATASET_CACHE

    _DATASET_CACHE.clear()
    ctx = ExecContext(results_root=tmp_path, device="cuda", nas_root=FX, datasets_csv=FX / "datasets.csv",
                      status_root=tmp_path / "status", cluster="markov2",
                      schedule_override={"step_cap": 40, "eval_every": 20, "patience": 2})
    cell = rs.CellSpec(MODEL, "m4h_fx", method, 64)
    res = execute_cell(cell, ctx)
    assert res.status == "complete", res
    for spec in cell.sweep_runs() + cell.seed_runs(res.selected_lr):
        d = out.run_dir(tmp_path, spec)
        rec = json.loads((d / "record.json").read_text())
        assert rec["status"] == "ok" and rec["gpu_name"].startswith("NVIDIA")
        f = np.load(d / "forecasts" / "test__ft_effect.npy")
        assert f.dtype == np.float16 and f.shape[1:] == (len(rec["quantile_levels"]), 48)
        assert not np.isnan(f).any()
        # float16 overflow (|q| > 65504: 1.8% of m4_hourly values exceed it) is counted, not hidden
        n_inf = int(np.isinf(f).sum())
        assert n_inf == next(x["f16_overflow"] for x in rec["forecast_files"] if x["file"].endswith("test__ft_effect.npy"))
        assert (d / "adapter.safetensors").exists() == (method in ("head", "lora"))
        assert rec["buffers_equal_base"]
    sealed = tmp_path / "sealed" / "unseen_dev" / "forecasts" / MODEL / "m4h_fx"
    assert len(list(sealed.rglob("unseen__*.npy"))) == 6 + 1  # 6 runs + ZS
