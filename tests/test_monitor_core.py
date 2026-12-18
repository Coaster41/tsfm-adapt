"""Monitor on a synthetic NAS tree (E5 unit part): killed job, stale heartbeat, fake spend threshold, ..."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

from tsfm_adapt.contracts import status as st
from tsfm_adapt.contracts.runspec import CellSpec
from tsfm_adapt.monitor.core import Monitor

T0 = dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc)


def _iso(t):
    return t.isoformat(timespec="seconds")


def _sub(nas: Path, name="denali-a", cluster="denali", n=3):
    d = nas / "jobs" / name
    (d / "followups").mkdir(parents=True)
    tasks = [{"task": i, "cells": [CellSpec("kairos-23m", f"d{i}", "full", 4096).to_dict()], "models": ["kairos-23m"],
              "datasets": [f"d{i}"], "worst_s": 3600.0, "expected_s": 1800.0} for i in range(n)]
    sub = {"submission": name, "cluster": cluster, "release": "a" * 40, "image": "tsfm-x.sif", "image_sha256": "b" * 64,
           "time_limit_s": 82800, "throttle": 8, "usd_per_gpu_h": 1.0}
    (d / "tasks.json").write_text(json.dumps(tasks))
    (d / "submission.json").write_text(json.dumps(sub))
    return sub, tasks


def _ev(nas, cluster, key, event, t, task, sub="denali-a", restart=0, **kw):
    e = {"schema_version": 1, "event": event, "utc": _iso(t), "cluster": cluster, "host": "h", "job_key": key,
         "slurm_job_id": key.split("_")[0], "array_job_id": key.split("_")[0], "array_task_id": key.split("_")[1],
         "restart_count": restart, "submission": sub, "bundle": task, "gpu_name": "g", "n_gpus": 1,
         "time_limit_s": 82800, **kw}
    if event == "end":
        e.setdefault("exit_reason", "completed"), e.setdefault("elapsed_s", 0), e.setdefault("gpu_seconds", 0)
        e.setdefault("runs", {})
    st.write_job_event(nas / "status", e)


def _hb(nas, cluster, key, seq, t):
    hb = {f: None for f in st.HEARTBEAT_FIELDS}
    hb.update(schema_version=1, seq=seq, utc=_iso(t), cluster=cluster, job_key=key, phase="train", run_id="r",
              elapsed_s=100.0, restart_count=0)
    st.write_heartbeat(nas / "status", hb)


def _mon(nas, now, **kw):
    return Monitor(nas, usd_per_gpu_h=kw.pop("usd", 1.0), now=now, **kw)


def _kinds(alerts):
    return sorted({a.kind for a in alerts})


def test_killed_job_gives_resubmit_line(tmp_path):
    nas = tmp_path
    _sub(nas)
    rid = CellSpec("kairos-23m", "d0", "full", 4096).sweep_runs()[0].run_id
    _ev(nas, "denali", "100_0", "start", T0, 0)
    _ev(nas, "denali", "100_0", "sigterm", T0 + dt.timedelta(minutes=5), 0, signal="SIGTERM")
    _ev(nas, "denali", "100_0", "end", T0 + dt.timedelta(minutes=5), 0, exit_reason="sigterm", gpu_seconds=300,
        runs={rid: "not_started"})
    _ev(nas, "denali", "100_1", "start", T0, 1)
    _ev(nas, "denali", "100_1", "end", T0, 1, runs={rid.replace("d0", "d1"): "done"})
    m = _mon(nas, T0 + dt.timedelta(minutes=10))
    al = m.poll()
    resub = [a for a in al if a.key.startswith("resubmit:")]
    assert len(resub) == 1
    assert "--array=0,2%8" in resub[0].fix and " sbatch --parsable " in resub[0].fix and "--export" not in resub[0].fix
    assert any(a.kind == "ended_unfinished" and "100_0" in a.message for a in al)


def test_stale_heartbeat_by_seq_across_polls(tmp_path):
    nas = tmp_path
    _sub(nas, cluster="markov2", name="m-a")
    _ev(nas, "markov2", "200_0", "start", T0, 0, sub="m-a")
    _hb(nas, "markov2", "200_0", 5, T0)
    state = tmp_path / "state.json"
    # poll 1: fresh heartbeat
    m = _mon(nas, T0 + dt.timedelta(seconds=30), state_path=state)
    assert "stale" not in _kinds(m.poll())
    m.save()
    # poll 2, 5 min later, same seq, writer's utc pretends to be recent (clock skew): not yet stale
    _hb(nas, "markov2", "200_0", 5, T0 + dt.timedelta(minutes=5))
    m = _mon(nas, T0 + dt.timedelta(minutes=5), state_path=state)
    assert "stale" not in _kinds(m.poll())
    m.save()
    # poll 3, 11 min after seq last changed: stale even though utc looks fresh
    m = _mon(nas, T0 + dt.timedelta(minutes=11), state_path=state)
    al = m.poll()
    assert "stale" in _kinds(al) and any(a.fix.startswith("scancel 200_0") for a in al)


def test_missing_heartbeat_is_not_dead_within_lag(tmp_path):
    nas = tmp_path
    _sub(nas, cluster="markov2", name="m-b")
    _ev(nas, "markov2", "300_0", "start", T0, 0, sub="m-b")
    assert "stale" not in _kinds(_mon(nas, T0 + dt.timedelta(seconds=90)).poll())
    assert "stale" in _kinds(_mon(nas, T0 + dt.timedelta(seconds=st.STALE_AFTER_S + 5)).poll())


def test_fake_spend_threshold_and_dedup(tmp_path):
    nas = tmp_path
    _sub(nas)
    _ev(nas, "denali", "400_0", "start", T0, 0)
    _ev(nas, "denali", "400_0", "end", T0, 0, gpu_seconds=3600 * 160, runs={})
    state = tmp_path / "s.json"
    m = _mon(nas, T0, usd=10.0, budget_usd=2000.0, state_path=state)  # 160 GPU-h x $10 = $1600 = 80 %
    al = m.poll()
    sp = sorted(a.key for a in al if a.kind == "spend")
    assert sp == ["spend:0.5", "spend:0.75"]
    first = m.new_alerts(al)
    assert {a.key for a in first} >= {"spend:0.5", "spend:0.75"}
    m.save()
    m2 = _mon(nas, T0 + dt.timedelta(minutes=15), usd=10.0, budget_usd=2000.0, state_path=state)
    assert not [a for a in m2.new_alerts(m2.poll()) if a.kind == "spend"]  # pushed once


def test_running_job_counts_toward_spend(tmp_path):
    nas = tmp_path
    _sub(nas)
    _ev(nas, "denali", "500_0", "start", T0, 0)
    _hb(nas, "denali", "500_0", 1, T0)
    assert _mon(nas, T0).spend(_mon(nas, T0).events())["gpu_hours"] == 100.0 / 3600


def test_run_level_alerts(tmp_path):
    nas = tmp_path
    _sub(nas)
    runs = {f"kairos-23m__d0__full__b4096__m{x}__s0__bf16": o for x, o in
            (("1", "diverged"), ("4", "fp32_fallback"), ("0.25", "failed"))}
    runs["kairos-23m__d1__full__b4096__m1__s0__bf16"] = "attempts_exhausted"
    _ev(nas, "denali", "600_0", "start", T0, 0)
    _ev(nas, "denali", "600_0", "end", T0, 0, runs=runs,
        run_errors={"kairos-23m__d0__full__b4096__m0.25__s0__bf16": "OutOfMemoryError: CUDA out of memory"})
    (nas / "jobs" / "denali-a" / "followups" / "x.json").write_text("{}")
    att = nas / "status" / "attempts" / "kairos-23m__d0__full__b4096__m0.25__s0__bf16"
    att.mkdir(parents=True)
    (att / "attempt-3.json").write_text("{}")
    dup = nas / "results" / "runs" / "kairos-23m" / "d0" / "r.dup-denali-1-a2"
    dup.mkdir(parents=True)
    k = _kinds(_mon(nas, T0).poll())
    for kind in ("diverged", "fp32_fallback", "oom", "attempts", "followup", "duplicate", "ended_unfinished"):
        assert kind in k, kind


def test_cap_hit_and_lr_edge(tmp_path):
    nas = tmp_path
    _sub(nas)
    runs = {}
    for i in range(6):
        for s in (0, 1, 2):
            rid = f"kairos-23m__d{i}__full__b4096__m4__s{s}__bf16"
            runs[rid] = "done"
            d = nas / "results" / "runs" / "kairos-23m" / f"d{i}" / rid
            d.mkdir(parents=True)
            (d / "record.json").write_text(json.dumps({"run_id": rid, "status": "ok", "cap_hit": i < 2,
                                                       "selected_lr": "m4", "test_mase": 0.5}))
    _ev(nas, "denali", "700_0", "start", T0, 0)
    _ev(nas, "denali", "700_0", "end", T0, 0, runs=runs)
    m = _mon(nas, T0)
    k = _kinds(m.poll())
    assert "cap_hit" in k and "lr_edge" in k
    assert all("test_mase" not in r for r in m.state["records"].values())  # whitelisted cache only


def test_nas_free_alert(tmp_path):
    m = _mon(tmp_path, T0, storage_remaining_bytes=1e18)
    assert "nas_free" in _kinds(m.check_disk())


def test_not_started_after_hours(tmp_path):
    nas = tmp_path
    _sub(nas)
    jf = nas / "jobs" / "denali-a" / "jobids.txt"
    jf.write_text("123\n")
    old = (T0 - dt.timedelta(hours=7)).timestamp()
    os.utime(jf, (old, old))
    al = _mon(nas, T0).poll()
    assert any(a.kind == "not_started" and "squeue" in a.fix for a in al)


def test_gates_results_alert_by_part_name_and_no_runner_resubmit(tmp_path):
    """12-18: gates tasks failed (exit 1) and the monitor only offered a runner resubmit line (grid script) and an
    unattributed Grafana FAILED. Now: one alert per failed gate (part names only), a done notice, no resubmit."""
    nas = tmp_path
    _sub(nas, name="dn-gates-x", n=3)
    d = nas / "jobs" / "dn-gates-x"
    (d / "gates.tsv").write_text("0\tenv\t-\tt00-env\n1\tmodel\tm\tt01-model-m\n2\tmodel\tn\tt02-model-n\n")
    (d / "logs").mkdir()
    for t in (1, 2):
        (d / "logs" / f"500_{t}.out").write_text("x")
    rid = CellSpec("kairos-23m", "d1", "full", 4096).sweep_runs()[0].run_id
    _ev(nas, "denali", "500_1", "start", T0, 1, sub="dn-gates-x")
    _ev(nas, "denali", "500_1", "end", T0, 1, sub="dn-gates-x", runs={rid: "failed"})
    g = nas / "status" / "denali_gates"
    g.mkdir(parents=True)
    base = {"schema": "denali_gates/1", "submission": "dn-gates-x", "array_job_id": "500", "host": "denali-2.x",
            "utc": _iso(T0), "restart_count": 0}
    (g / "500_t01-model-m.json").write_text(json.dumps({**base, "task": 1, "name": "t01-model-m", "pass": False,
        "parts": {"gates": {"pass": False, "parts": {"parity": {"pass": False, "rows": [{"val_cpu": 0.123}]},
                                                     "timing": {"pass": True}}}, "mini_cell": {"pass": True}}}))
    m = _mon(nas, T0 + dt.timedelta(minutes=10))
    al = m.poll()
    gf = [a for a in al if a.kind == "gate_failed"]
    assert len(gf) == 1 and "t01-model-m" in gf[0].message and "gates[parity]" in gf[0].message
    assert "0.123" not in gf[0].message and "denali-2" in gf[0].message
    assert not [a for a in al if a.key.startswith("resubmit:")]
    assert not [a for a in al if a.kind == "gates_done"]  # task 2 has not reported yet
    (g / "500_t02-model-n.json").write_text(json.dumps({**base, "task": 2, "name": "t02-model-n", "pass": True, "parts": {}}))
    done = [a for a in _mon(nas, T0 + dt.timedelta(minutes=20)).poll() if a.kind == "gates_done"]
    assert len(done) == 1 and "1 PASS, 1 FAIL" in done[0].message
    from tsfm_adapt.monitor import grafana
    cs = grafana.candidates(m, (T0 + dt.timedelta(minutes=1)).timestamp(), {})
    assert any(c["key"] == "500_1" and "gate t01-model-m failed" in c["why"] for c in cs)
    _ev(nas, "denali", "501_0", "start", T0, 0, sub="dn-gates-x")  # a live job that only matches by time
    t1 = (T0 + dt.timedelta(minutes=1)).timestamp()
    assert len(grafana.candidates(m, t1, {})) == 2
    msg, fix = grafana._attribution(m, t1, {}, 1)
    assert "500_1" in msg and "501_0" not in msg and fix.startswith("sacct -j 500_1 ")
    assert "501_0" in grafana._attribution(m, t1, {}, 2)[0]  # 2 failed, 1 gate: keep every candidate


def test_default_budget_alarm_below_denali_credits():
    """Coen 12-18: $1,000 Denali credits until ~12-28; the monitor's default alarm must fire before they run out."""
    from tsfm_adapt.monitor.core import BUDGET_USD
    assert BUDGET_USD == 850.0 and BUDGET_USD < 1000.0


def test_not_started_skips_gates_submissions(tmp_path):
    """Gates submissions run chosen tasks only (e.g. one task of nine); the rest never start by design."""
    nas = tmp_path
    _sub(nas)
    (nas / "jobs" / "denali-a" / "gates.tsv").write_text("0\tenv\t-\n")
    jf = nas / "jobs" / "denali-a" / "jobids.txt"
    jf.write_text("123\n")
    old = (T0 - dt.timedelta(hours=7)).timestamp()
    os.utime(jf, (old, old))
    al = _mon(nas, T0).poll()
    assert not any(a.kind == "not_started" for a in al)


def test_superseded_submissions_skip_unfinished_notstarted_and_resubmit(tmp_path):
    """jobs/SUPERSEDED.json (lead 12-18): cancelled/replaced submissions (e.g. the toto2-313m k=2 chains, whose
    resubmit line must never run) give no ended/resubmit/not-started alerts; spend still counts their GPU time."""
    nas = tmp_path
    _sub(nas)
    rid = CellSpec("kairos-23m", "d0", "full", 4096).sweep_runs()[0].run_id
    _ev(nas, "denali", "100_0", "start", T0, 0)
    _ev(nas, "denali", "100_0", "end", T0 + dt.timedelta(minutes=5), 0, exit_reason="sigterm", gpu_seconds=300,
        runs={rid: "not_started"})
    jf = nas / "jobs" / "denali-a" / "jobids.txt"
    jf.write_text("100\n")
    old = (T0 - dt.timedelta(hours=7)).timestamp()
    os.utime(jf, (old, old))
    (nas / "jobs" / "SUPERSEDED.json").write_text(json.dumps({"denali-a": "k=2 chain, superseded by denali-b"}))
    m = _mon(nas, T0 + dt.timedelta(minutes=10))
    al = m.poll()
    assert not any(a.kind in ("ended_unfinished", "not_started") or a.key.startswith("resubmit:") for a in al)
    assert m.spend(m.events())["gpu_hours"] > 0  # accounting unchanged
    (nas / "jobs" / "SUPERSEDED.json").write_text("{not json")  # unreadable file: nothing is skipped
    m2 = _mon(nas, T0 + dt.timedelta(minutes=10))
    assert any(a.key.startswith("resubmit:") for a in m2.poll())


def test_throughput_remaining_skips_superseded(tmp_path):
    """The projected finish counts only work that will run: superseded submissions (e.g. the toto2-313m k=2 chains)
    are left out of remaining GPU-h."""
    nas = tmp_path
    _sub(nas, name="denali-a", n=3)          # 3 x 1800 s = 1.5 GPU-h unfinished
    _sub(nas, name="old-k2", n=4)            # 4 x 1800 s = 2.0 GPU-h, superseded
    (nas / "jobs" / "SUPERSEDED.json").write_text(json.dumps({"old-k2": "k=2 chain, superseded"}))
    m = _mon(nas, T0)
    m.poll()
    assert m.state["throughput"]["remaining_gpu_h"] == 1.5


def test_not_started_respects_throttle(tmp_path):
    """dn-585c3b7-grid (%16): 304 of 405 tasks queued behind the throttle are normal; the alert needs fewer started
    tasks than the throttle allows."""
    def case(nas, n_started):
        _sub(nas, n=3)
        sub = json.loads((nas / "jobs" / "denali-a" / "submission.json").read_text())
        sub["throttle"] = 2
        (nas / "jobs" / "denali-a" / "submission.json").write_text(json.dumps(sub))
        jf = nas / "jobs" / "denali-a" / "jobids.txt"
        jf.write_text("100\n")
        old = (T0 - dt.timedelta(hours=7)).timestamp()
        os.utime(jf, (old, old))
        for t in range(n_started):
            _ev(nas, "denali", f"100_{t}", "start", T0 - dt.timedelta(hours=6), t)
        return any(a.kind == "not_started" for a in _mon(nas, T0).poll())
    assert case(tmp_path / "a", 1)        # 1 started < throttle 2
    assert not case(tmp_path / "b", 2)    # 2 started = throttle; task 2 is queued behind it


def test_nas_free_threshold_with_current_estimate(tmp_path, monkeypatch):
    """12-18: 1.1 TB free is enough for the ~80 GB Denali still writes (alarm at 1.5 x 0.15 TB = 225 GB);
    the stale 0.8 TB default gave a false alarm."""
    from tsfm_adapt.monitor import core
    import shutil
    usage = shutil.disk_usage(tmp_path)
    m = _mon(tmp_path, T0, storage_remaining_bytes=core.STORAGE_REMAINING_TB * 1e12)
    monkeypatch.setattr(core.shutil, "disk_usage", lambda p: usage._replace(free=int(1.1e12)))
    assert "nas_free" not in _kinds(m.check_disk())
    monkeypatch.setattr(core.shutil, "disk_usage", lambda p: usage._replace(free=int(0.2e12)))
    assert "nas_free" in _kinds(m.check_disk())
