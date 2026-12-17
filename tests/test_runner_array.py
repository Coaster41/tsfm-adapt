"""Array runner with a fake executor: events, run outcomes, follow-ups, crash isolation, SIGTERM, resubmit."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from tsfm_adapt.contracts import status as st
from tsfm_adapt.contracts.runspec import CellSpec
from tsfm_adapt.runner import array as ar
from tsfm_adapt.runner import submit as sm

ROOT = Path(__file__).resolve().parents[1]


# ---- fake executor module interface (also imported by the SIGTERM subprocess via TSFM_EXECUTOR_MODULE)
@dataclass
class _Res:
    status: str
    selected_lr: str | None = None
    runs: dict = field(default_factory=dict)
    fp32_followup: list = field(default_factory=list)


class _HB:
    def __init__(self, root, cluster, submission):
        self.fields, self.root, self.cluster, self.sub, self.seq = {}, root, cluster, submission, 0

    def beat(self, force=False, **kw):
        self.seq += 1


def make_heartbeat(status_root, cluster, submission, runs_total, time_limit_s):
    return _HB(status_root, cluster, submission)


def make_context(**kw):
    return kw


def execute_cell(cell, ctx):
    if os.environ.get("FAKE_SLEEP"):
        time.sleep(float(os.environ["FAKE_SLEEP"]))
    if cell.dataset == "crash":
        raise RuntimeError("boom")
    runs = {r.run_id: "done" for r in cell.sweep_runs()}
    if cell.dataset == "oom":
        runs[cell.sweep_runs()[0].run_id] = "failed"
        return _Res("incomplete", None, runs)
    if cell.dataset == "fp32":
        return _Res("fp32_fallback", None, runs, [cell.as_fp32().to_dict()])
    runs.update({r.run_id: "done" for r in cell.seed_runs("m1")})
    return _Res("complete", "m1", runs)


# ---- helpers
def _task(datasets, task=0):
    cells = [CellSpec("chronos2-28m", d, "lora", 4096).to_dict() for d in datasets]
    return {"task": task, "cells": cells, "models": ["chronos2-28m"], "datasets": datasets, "worst_s": 1.0,
            "expected_s": 1.0}


def _env(task=0):
    return {"SLURM_ARRAY_JOB_ID": "777", "SLURM_ARRAY_TASK_ID": str(task), "SLURM_JOB_ID": "778",
            "SLURM_RESTART_COUNT": "0"}


def _events(nas, key="777_0"):
    d = nas / "status" / "jobs" / "markov2" / key
    return {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")}


def _run(tmp_path, datasets, task=0):
    nas = tmp_path / "nas"
    job = ar.Job(nas, "markov2", "subA", task, env=_env(task), time_limit_s=3600)
    rc = ar.run_task(job, _task(datasets, task), executor=sys.modules[__name__], code_root=ROOT,
                     cache_root=tmp_path / "cache", job_dir=tmp_path / "job", stage_inputs=False)
    return nas, rc


def test_completed_task_events(tmp_path):
    nas, rc = _run(tmp_path, ["d1", "d2"])
    ev = _events(nas)
    assert rc == 0 and set(ev) == {"start-r0", "end-r0"}
    end = ev["end-r0"]
    assert end["exit_reason"] == "completed" and end["submission"] == "subA" and end["bundle"] == 0
    assert len(end["runs"]) == 2 * 5 and set(end["runs"].values()) == {"done"}
    assert end["gpu_seconds"] >= 0 and st.JOB_END_FIELDS <= end.keys()


def test_cell_crash_isolated_and_fp32_followup(tmp_path):
    nas, rc = _run(tmp_path, ["crash", "fp32", "d3"])
    end = _events(nas)["end-r0"]
    assert rc == 0 and end["exit_reason"] == "completed"
    assert any(k.startswith("chronos2-28m__crash__") and v == "failed" for k, v in end["runs"].items())
    assert any(k.startswith("chronos2-28m__d3__") and v == "done" for k, v in end["runs"].items())
    fu = list((nas / "jobs" / "subA" / "followups").glob("*.json"))
    assert len(fu) == 1 and json.loads(fu[0].read_text())["cell"]["precision"] == "fp32"


def _write_sub(nas, tasks):
    d = nas / "jobs" / "subA"
    d.mkdir(parents=True, exist_ok=True)
    sub = {"submission": "subA", "cluster": "markov2", "release": "r" * 40, "image": "i.sif", "image_sha256": "s",
           "time_limit_s": 3600, "throttle": 2}
    (d / "submission.json").write_text(json.dumps(sub))
    (d / "tasks.json").write_text(json.dumps(tasks))
    return sub


def test_resubmit_names_only_unfinished(tmp_path):
    nas = tmp_path / "nas"
    tasks = [_task(["d1"], 0), _task(["oom"], 1), _task(["d2"], 2)]
    sub = _write_sub(nas, tasks)
    for t in (0, 1):  # task 2 never started
        job = ar.Job(nas, "markov2", "subA", t, env=_env(t), time_limit_s=3600)
        ar.run_task(job, tasks[t], executor=sys.modules[__name__], code_root=ROOT, cache_root=tmp_path,
                    job_dir=tmp_path / f"j{t}", stage_inputs=False)
    states = sm.task_states(nas, sub, tasks)
    assert states[0]["state"] == "finished"
    assert states[1]["state"] == "ended_unfinished"  # a failed run (OOM) -> resubmit
    assert states[2]["state"] == "not_started"
    assert sm.unfinished(states) == [1, 2]


def test_sigterm_writes_events_and_exits_143(tmp_path):
    nas = tmp_path / "nas"
    tasks = [_task(["d1", "d2"], 0)]
    _write_sub(nas, tasks)
    env = {**os.environ, **_env(0), "TSFM_CLUSTER": "markov2", "NAS_ROOT": str(nas),
           "LOCAL_SCRATCH": str(tmp_path / "ls"), "CACHE_ROOT": str(tmp_path / "c"),
           "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'tests'}", "TSFM_EXECUTOR_MODULE": "test_runner_array",
           "FAKE_SLEEP": "30"}
    p = subprocess.Popen([sys.executable, "-m", "tsfm_adapt.runner.array", "--submission", "subA", "--no-stage"],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for _ in range(100):
        if (nas / "status" / "jobs" / "markov2" / "777_0" / "start-r0.json").exists():
            break
        time.sleep(0.1)
    time.sleep(0.5)
    p.send_signal(signal.SIGTERM)
    assert p.wait(20) == 143, p.stdout.read().decode()
    ev = _events(nas)
    assert {"start-r0", "sigterm-r0", "end-r0"} <= set(ev)
    assert ev["end-r0"]["exit_reason"] == "sigterm" and ev["sigterm-r0"]["signal"] == "SIGTERM"
    states = sm.task_states(nas, json.loads((nas / "jobs/subA/submission.json").read_text()), tasks)
    assert sm.unfinished(states) == [0]
