"""Bundle generator, cost model and submit-line generator (CPU, no NAS)."""

from __future__ import annotations

import json

import pytest

from tsfm_adapt.contracts.runspec import CellSpec, worst_case_steps
from tsfm_adapt.runner import bundles as bd
from tsfm_adapt.runner import costmodel as cm
from tsfm_adapt.runner import submit as sm


def _ds():
    return {
        "dev_big": cm.DatasetInfo("dev_big", "development", 48, 2048, 512, 10000, 10**7, (64, 512, 4096, 32768)),
        "dev_small": cm.DatasetInfo("dev_small", "development", 12, 512, 100, 200, 3000, (64, 512, 4096)),
        "hold": cm.DatasetInfo("hold", "holdout", 30, 512, 512, 800, 300000, (4096,)),
    }


def test_build_cells_respects_budgets_run():
    cells = bd.build_cells(["chronos2-28m"], _ds())
    by = {(c.dataset, c.budget) for c in cells}
    assert ("hold", 4096) in by and not any(d == "hold" and b != 4096 for d, b in by)
    assert ("dev_small", 32768) not in by
    assert len(cells) == 3 * (4 + 3 + 1)


@pytest.mark.parametrize("hours", [21, 23])
def test_pack_capacity_and_completeness(hours):
    ds = _ds()
    cells = bd.build_cells(["chronos2-28m", "tirex2-83m", "flowstate-r1.1"], ds)
    tasks = bd.pack(cells, ds, "denali", hours * 3600)
    placed = [c for t in tasks for c in t.cells]
    assert sorted(placed, key=bd.priority) == sorted(cells, key=bd.priority)  # every cell exactly once
    for t in tasks:
        assert t.worst_s <= 0.7 * hours * 3600
        assert len({c.model for c in t.cells}) == 1  # one model staged per task
        # worst case recomputed independently: overhead + cells + one ZS per dataset
        w = cm.TASK_OVERHEAD_S + sum(cm.cell_seconds(c, ds[c.dataset], worst=True, cluster="denali",
                                                     include_zs=False) for c in t.cells)
        w += sum(cm.zs_seconds(t.cells[0].model, ds[d], "denali") for d in {c.dataset for c in t.cells})
        assert w == pytest.approx(t.worst_s)
    assert [t.task for t in tasks] == list(range(len(tasks)))


def test_worst_case_uses_step_cap():
    ds = _ds()["dev_big"]
    c = CellSpec("tirex2-83m", "dev_big", "full", 32768)
    steps_part = 5 * 5000 * cm.step_s("tirex2-83m", "full", 2048)
    assert worst_case_steps(c) == 25000
    assert cm.cell_seconds(c, ds, worst=True, include_zs=False) > steps_part
    assert cm.cell_seconds(c, ds, worst=False, include_zs=False) < cm.cell_seconds(c, ds, worst=True, include_zs=False)


def test_pack_refuses_cell_larger_than_capacity():
    ds = _ds()
    with pytest.raises(ValueError, match="raise --time"):
        bd.pack([CellSpec("tirex2-83m", "dev_big", "full", 32768)], ds, "markov2", 3600)


def test_priority_order_4096_first_part2_full_first():
    ds = _ds()
    tasks = bd.pack(bd.build_cells(["kairos-23m"], ds), ds, "denali", 23 * 3600)
    first = tasks[0].cells[0]
    assert first.budget == 4096 and first.method == "full"


def test_array_spec_compacts():
    assert sm.array_spec([0, 1, 2, 5, 7, 8], 4) == "0-2,5,7-8%4"
    assert sm.array_spec([3], 0) == "3"


def test_sbatch_line_denali_m7_flags(tmp_path):
    sub = {"submission": "denali-x", "cluster": "denali", "release": "a" * 40, "image": "tsfm-798541bad544.sif",
           "image_sha256": "b" * 64, "time_limit_s": 23 * 3600, "throttle": 8}
    from tsfm_adapt.settings import load_settings
    line = sm.sbatch_line(sub, tmp_path, load_settings("denali").values, [0, 1, 2, 9])
    for flag in ("--partition=spot.p", "--qos=normal", "--account=denali_datalab.a", "'--exclude=denali-[11-16]'",
                 "--gres=gpu:1", "--cpus-per-task=16", "--mem=150G", "--requeue", "--chdir=/tmp", "--time=23:00:00",
                 "--array=0-2,9%8", "--parsable", "grid_denali.sbatch", "| tee -a"):
        assert flag in line, flag
    assert "\n" not in line


def test_write_submission_immutable(tmp_path):
    ds = _ds()
    tasks = bd.pack(bd.build_cells(["chronos2-28m"], ds), ds, "markov2", 12 * 3600)
    kw = dict(cluster="markov2", tasks=tasks, release="r", image="i.sif", image_sha256="s", time_limit_s=43200,
              throttle=2, usd_per_gpu_h=None)
    d = bd.write_submission(tmp_path, "sub1", **kw)
    sub, tl = bd.read_submission(tmp_path, "sub1")
    assert sub["n_tasks"] == len(tl) == len(tasks) and json.loads((d / "tasks.json").read_text())[0]["task"] == 0
    with pytest.raises(FileExistsError):
        bd.write_submission(tmp_path, "sub1", **kw)
