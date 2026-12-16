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
    assert "--cpus-per-task=12" in line and "--mem=72G" in line and "--gres=gpu:1" in line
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
