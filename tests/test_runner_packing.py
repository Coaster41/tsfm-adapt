"""GPU packing (markov-2): task -> element mapping, sbatch lines, GPU-hours, per-slot job keys and shell events;
plus the cluster defaults this change added (HF_HUB_CACHE, Denali $/GPU-h). CPU only, no NAS."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tsfm_adapt.runner import array as ar
from tsfm_adapt.runner import bundles as bd
from tsfm_adapt.runner import submit as sm
from tsfm_adapt.settings import load_settings

sys.path.insert(0, str(Path(__file__).parent))
import test_runner_array as tra  # noqa: E402  (fake executor)
from test_runner_bundles import _ds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _sub(pack=3, slow=1.5, n=7):
    return {"submission": "p", "cluster": "markov2", "release": "r" * 40, "image": "i.sif", "image_sha256": "s",
            "time_limit_s": 3600, "throttle": 4, "pack": pack, "pack_slowdown": slow, "n_tasks": n}


def test_elements_and_sbatch_line():
    sub = _sub()
    assert sm.elements(sub, [0, 1, 2, 3, 6]) == [0, 1, 2]
    assert sm.elements({**sub, "pack": 1}, [0, 5]) == [0, 5]
    line = sm.sbatch_line(sub, Path("/nas"), load_settings("markov2").values, [4, 5])  # both in element 1
    assert "--array=1%4" in line and "TSFM_PACK=3" in line
    assert "--cpus-per-task=8" in line and "--mem=48G" in line and "--gres=gpu:1" in line
    line4 = sm.sbatch_line({**sub, "pack": 4}, Path("/nas"), load_settings("markov2").values, [4])
    assert "--cpus-per-task=8" in line4 and "--mem=56G" in line4
    line1 = sm.sbatch_line({**sub, "pack": 1}, Path("/nas"), load_settings("markov2").values, [4, 5])
    assert "--array=4-5%4" in line1 and "--cpus-per-task=8" in line1 and "--mem=48G" in line1


def test_pack_slowdown_capacity_and_gpu_hours(tmp_path):
    ds = _ds()
    cells = bd.build_cells(["chronos2-28m"], ds)
    t1 = bd.pack(cells, ds, "markov2", 6 * 3600)
    t3 = bd.pack(cells, ds, "markov2", 6 * 3600, slowdown=2.0)
    assert all(t.worst_s * 2.0 <= 0.7 * 6 * 3600 for t in t3) and len(t3) >= len(t1)
    kw = dict(cluster="markov2", release="r" * 40, image="i.sif", image_sha256="s", time_limit_s=6 * 3600,
              throttle=4, usd_per_gpu_h=None)
    d1 = bd.write_submission(tmp_path, "a", tasks=t3, **kw)
    d3 = bd.write_submission(tmp_path, "b", tasks=t3, pack=3, pack_slowdown=2.0, **kw)
    s1, s3 = (json.loads((d / "submission.json").read_text()) for d in (d1, d3))
    assert s3["gpu_hours_expected"] == pytest.approx(s1["gpu_hours_expected"] * 2 / 3, abs=0.1)
    assert s3["n_elements"] == -(-len(t3) // 3) and s1["pack"] == 1
    with pytest.raises(ValueError):
        bd.write_submission(tmp_path, "c", tasks=t3, pack=0, **kw)


def test_packed_job_keys_events_and_heartbeat(tmp_path):
    nas = tmp_path / "nas"
    tasks = [tra._task(["d1"], i) for i in range(4)]
    sub = {**_sub(pack=2, slow=1.0, n=4)}
    (nas / "jobs" / "p").mkdir(parents=True)
    env = tra._env(1)  # element 1 runs tasks 2 and 3
    hbs = []

    class Ex:
        execute_cell = staticmethod(tra.execute_cell)
        make_context = staticmethod(tra.make_context)

        @staticmethod
        def make_heartbeat(*a):
            hb = tra.make_heartbeat(*a)
            hbs.append(hb)
            return hb

    for slot in (0, 1):
        t = 1 * 2 + slot
        job = ar.Job(nas, "markov2", "p", t, env=env, time_limit_s=3600, pack=2, slot=slot)
        assert job.key == f"777_1.p{slot}"
        assert ar.run_task(job, tasks[t], executor=Ex, code_root=ROOT, cache_root=tmp_path,
                           job_dir=tmp_path / f"j{slot}", stage_inputs=False) == 0
    assert [h.fields["job_key"] for h in hbs] == ["777_1.p0", "777_1.p1"]
    for slot in (0, 1):
        ev = tra._events(nas, f"777_1.p{slot}")
        end = ev["end-r0"]
        assert end["bundle"] == 2 + slot and end["pack"] == 2 and end["pack_slot"] == slot
        assert end["python"].count(".") == 2 and end["array_task_id"] == "1"
        assert end["gpu_seconds"] == pytest.approx(end["elapsed_s"] / 2, abs=0.1)
    states = sm.task_states(nas, sub, tasks)
    assert [states[t]["state"] for t in range(4)] == ["not_started", "not_started", "finished", "finished"]
    assert sm.elements(sub, sm.unfinished(states)) == [0]


def test_shell_event_slot(tmp_path):
    lib = ROOT / "scripts" / "slurm" / "lib.sh"
    env = {"PATH": "/usr/bin:/bin", "NAS_ROOT": str(tmp_path), "TSFM_CLUSTER": "markov2", "TSFM_PACK": "3",
           "SLURM_ARRAY_JOB_ID": "55", "SLURM_ARRAY_TASK_ID": "2", "SLURM_JOB_ID": "56", "TSFM_SUBMISSION": "p",
           "TSFM_T0": "0", "TSFM_N_GPUS": "1"}
    subprocess.run(["bash", "-c", f'. "{lib}"; tsfm_event start "" "" 1; tsfm_event end error "" 1'],
                   env=env, check=True)
    d = tmp_path / "status" / "jobs" / "markov2" / "55_2.p1"
    start, end = (json.loads((d / f"{e}-r0.json").read_text()) for e in ("start", "end"))
    assert start["bundle"] == "7" and start["job_key"] == "55_2.p1" and start["pack_slot"] == 1
    assert end["exit_reason"] == "error"


def test_runner_skips_task_past_end(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    (nas / "jobs" / "p").mkdir(parents=True)
    (nas / "jobs" / "p" / "submission.json").write_text(json.dumps(_sub(pack=2, n=1)))
    (nas / "jobs" / "p" / "tasks.json").write_text(json.dumps([tra._task(["d1"], 0)]))
    for k, v in {"TSFM_CLUSTER": "markov2", "NAS_ROOT": str(nas), "LOCAL_SCRATCH": str(tmp_path / "ls"),
                 "CACHE_ROOT": str(tmp_path / "c")}.items():
        monkeypatch.setenv(k, v)
    from tsfm_adapt import settings
    settings.get_settings.cache_clear()
    try:
        assert ar.main(["--submission", "p", "--task", "1", "--slot", "1", "--no-stage"]) == 0
    finally:
        settings.get_settings.cache_clear()
    assert not (nas / "status" / "jobs").exists()


def test_cluster_defaults_hf_hub_cache_and_price():
    for c in ("markov2", "denali"):
        s = load_settings(c, environ={"PATH": "/usr/bin", "USER": "u"})
        assert s.hf_hub_cache == s.hf_home
    assert float(load_settings("denali", environ={"USER": "u"}).get("TSFM_USD_PER_GPU_H")) == 0.62
    assert load_settings("markov2", environ={"USER": "u"}).get("TSFM_USD_PER_GPU_H") is None


def test_markov2_partition_split_datalab_cap_and_low():
    v = load_settings("markov2").values
    sub = {**_sub(pack=4, n=40), "throttle": 8, "low_throttle": 4}
    parts = sm.split_partitions(sub, v, list(range(10)))
    assert [(p, e, t) for p, e, t in parts] == [("datalab.p", [0, 1, 2, 3, 4], 4), ("low.p", [5, 6, 7, 8, 9], 4)]
    lines = sm.sbatch_lines(sub, Path("/nas"), v, list(range(40))).splitlines()
    assert len(lines) == 2 and "--partition=datalab.p" in lines[0] and "--array=0-4%4" in lines[0]
    assert "--partition=low.p" in lines[1] and "--array=5-9%4" in lines[1] and "--requeue" in lines[1]
    assert all("| tee -a /nas/jobs/p/jobids.txt" in ln for ln in lines)
    # resubmit of a few elements fits datalab.p alone; a named partition gives one line
    assert len(sm.sbatch_lines(sub, Path("/nas"), v, [0, 9]).splitlines()) == 1
    one = sm.sbatch_lines(sub, Path("/nas"), v, list(range(40)), partition="low.p")
    assert one.count("sbatch --parsable") == 1 and "--partition=low.p" in one
    # Denali: one line, its own throttle
    dsub = {**_sub(pack=1), "cluster": "denali", "throttle": 8}
    assert len(sm.split_partitions(dsub, load_settings("denali").values, [0, 1, 2])) == 1


def test_pack_defaults():
    assert sm.DEFAULT_PACK == {"markov2": 4, "denali": 1} and sm.PACK_SLOWDOWN[4] == 2.5
    assert sm.PACK_CLUSTERS == {"markov2"}


def test_fp32_followup_cells_from_records_and_markers(tmp_path):
    from types import SimpleNamespace

    from tsfm_adapt.contracts import sidecar as sc
    from tsfm_adapt.contracts.runspec import CellSpec
    ds = _ds()
    d0 = sorted(ds)[0]
    cells = bd.build_cells(["chronos2-28m"], {d0: ds[d0]}, ["head", "lora"])
    tasks = bd.pack(cells, {d0: ds[d0]}, "markov2", 23 * 3600)
    nas = SimpleNamespace(jobs=tmp_path / "jobs", results=tmp_path / "results", root=tmp_path)
    bd.write_submission(nas.jobs, "s", cluster="markov2", tasks=tasks, release="r" * 40, image="i.sif",
                        image_sha256="x", time_limit_s=23 * 3600, throttle=4, usd_per_gpu_h=None)
    sub, _ = bd.read_submission(nas.jobs, "s")
    assert sm.followup_cells(nas, sub) == {}
    lora = [c for c in cells if c.method == "lora"]
    # the executor marked the lora triple but was killed before writing its follow-up record
    sc.mark_fp32(nas.results, "chronos2-28m", d0, "lora", "rid", [c.budget for c in lora])
    got = sm.followup_cells(nas, sub)
    assert {c.cell_id for c in got.values()} == {c.as_fp32().cell_id for c in lora}
    assert all(c.precision == "fp32" and c.method == "lora" for c in got.values())
    # an executor record for the same cell does not duplicate it
    f = lora[0].as_fp32()
    (nas.jobs / "s" / "followups" / f"{f.cell_id}.json").write_text(json.dumps({"cell": f.to_dict()}))
    assert len(sm.followup_cells(nas, sub)) == len(lora)
    assert isinstance(next(iter(got.values())), CellSpec)


def test_model_max_pack_from_microbatch_yaml(tmp_path):
    y = tmp_path / "mb.yaml"
    y.write_text("train_micro_batch: 32\neval_batch:\n  a: {bf16: 512, fp32: 256, max_pack: 4}\n"
                 "  b: {bf16: 64, fp32: 32, max_pack: 2}\n  flowstate-r1.1: {bf16: 32, fp32: 32, max_pack: 1}\n")
    assert sm.model_max_pack(["a", "b", "c"], y) == {"a": 4, "b": 2}
    assert sm.model_max_pack(["a"], tmp_path / "missing.yaml") == {}
    if (ROOT / "configs" / "protocol_microbatch.yaml").exists():  # the frozen file parses and covers markov-2
        got = sm.model_max_pack(["chronos2-28m", "toto2-313m"], ROOT / "configs" / "protocol_microbatch.yaml")
        assert set(got) == {"chronos2-28m", "toto2-313m"} and all(1 <= v <= 4 for v in got.values())
