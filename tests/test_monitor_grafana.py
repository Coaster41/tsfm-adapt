"""Grafana (Denali queue) check of the monitor, offline: a fake Prometheus replays exporter behaviour measured on
the live service (docs/DENALI_GRAFANA_MONITOR.md): 60 s samples, terminal gauges visible ~5 min, series absent
when the user has no jobs."""

from __future__ import annotations

import pytest
import datetime as dt
import json
import re

from tsfm_adapt.monitor import grafana as g
from tsfm_adapt.monitor.core import Monitor
from test_monitor_core import _ev, _hb, _sub

T0 = dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc)
S0 = int(T0.timestamp())


class FakeProm:
    """Timeline: {t: {state: value}} for my series (missing t or empty dict = absent); up_down: set of t with up=0."""

    def __init__(self, timeline: dict[int, dict[str, float]], up_down=(), instant=None):
        self.timeline, self.up_down, self.instant = timeline, set(up_down), instant or {}
        self.calls = []
        self.force = False

    def query_range(self, q, start, end, step=60):
        self.calls.append(("range", q, start, end))
        if q.startswith("sum("):  # denali_load history
            return [{"metric": {}, "values": [[t, "5"] for t in range(start, end + 1, step)]}]
        ser: dict[str, list] = {}
        up = []
        for t in range(start, end + 1, step):
            up.append([t, "0" if t in self.up_down else "1"])
            for s, v in (self.timeline.get(t) or {}).items():
                ser.setdefault(s, []).append([t, str(v)])
        out = [{"metric": {"__name__": "up", "job": "slurm_jua"}, "values": up}]
        out += [{"metric": {"__name__": f"slurm_user_jobs_{s}", "username": "ctadler"}, "values": v} for s, v in ser.items()]
        return out

    def query(self, q):
        self.calls.append(("query", q))
        for pat, res in self.instant.items():
            if re.search(pat, q):
                return res
        return []


def _mon(nas, minutes):
    return Monitor(nas, usd_per_gpu_h=1.0, now=T0 + dt.timedelta(minutes=minutes))


def _submitted(nas, n=3):
    sub, tasks = _sub(nas, n=n)
    (nas / "jobs" / "denali-a" / "jobids.txt").write_text("100\n")
    (nas / "jobs" / "denali-a" / "logs").mkdir()
    return sub, tasks


def _tl(spec):
    """spec: list of (minute_from, minute_to_excl, {state: v}) -> timeline at 60 s."""
    tl = {}
    for a, b, d in spec:
        for m in range(a, b):
            tl[S0 + 60 * m] = dict(d)
    return tl


def test_hostlist_regex():
    assert g.hostlist_regex("denali-[11-16]") == "denali\\-(11|12|13|14|15|16)"
    r = g.hostlist_regex("a-[1,3-4],b")
    assert re.fullmatch(r, "a-3") and re.fullmatch(r, "b") and not re.fullmatch(r, "a-2")


def test_detect_blip_then_empty():
    tl = _tl([(0, 10, {"running": 1}), (10, 15, {"failed": 1}), (15, 40, {})])
    res = FakeProm(tl).query_range("x", S0, S0 + 40 * 60)
    ev, st = g.detect(res, {"present": True, "vals": {"running": 1}}, S0, S0 + 40 * 60)
    kinds = [(e["type"], e.get("state")) for e in ev]
    assert kinds == [("terminal", "failed"), ("empty", None)]
    assert ev[0]["t"] == S0 + 600 and ev[0]["n"] == 1 and ev[1]["t"] == S0 + 14 * 60
    assert st["present"] is False and st["last_end"] == S0 + 40 * 60


def test_detect_counts_increments_and_holds_on_exporter_down():
    tl = _tl([(0, 5, {"running": 3}), (5, 8, {"running": 2, "timeout": 1}), (8, 12, {"running": 0, "timeout": 2})])
    down = {S0 + 60 * m for m in range(10, 13)}
    res = FakeProm(tl, up_down=down).query_range("x", S0, S0 + 12 * 60)
    ev, st = g.detect(res, {"present": True}, S0, S0 + 12 * 60)
    assert [(e["state"], e["n"]) for e in ev if e["type"] == "terminal"] == [("timeout", 1), ("timeout", 1)]
    assert st["last_end"] == S0 + 9 * 60  # holds at the last up==1 sample


def test_window_first_poll_and_cap():
    s, e, capped = g.window({}, S0 + 30)
    assert e == S0 and s == S0 - g.FIRST_LOOKBACK_S and not capped
    s, e, capped = g.window({"last_end": S0 - 3 * 86400}, S0)
    assert capped and s == S0 - g.MAX_LOOKBACK_S


def test_no_query_without_denali_submission(tmp_path):
    p = FakeProm({})
    assert g.check(_mon(tmp_path, 30), p) == [] and p.calls == []


def test_oom_attributed_to_silent_job_with_log_tail(tmp_path):
    nas = tmp_path
    _submitted(nas)
    _ev(nas, "denali", "100_0", "start", T0, 0)
    _hb(nas, "denali", "100_0", 3, T0 + dt.timedelta(minutes=8))        # last write before the blip at 10 min
    _ev(nas, "denali", "100_1", "start", T0, 1)
    _hb(nas, "denali", "100_1", 9, T0 + dt.timedelta(minutes=29))       # still alive
    (nas / "jobs" / "denali-a" / "logs" / "100_0.out").write_text("line\n" * 30 + "CUDA out of memory\n")
    tl = _tl([(0, 10, {"running": 2}), (10, 15, {"running": 1, "outofmemory": 1}), (15, 31, {"running": 1})])
    m = _mon(nas, 30)
    m.state["grafana"] = {"last_end": S0 - 60, "present": True, "vals": {"running": 2}}
    al = g.check(m, FakeProm(tl))
    oom = [a for a in al if a.key.startswith("grafana:outofmemory")]
    assert len(oom) == 1 and oom[0].severity == "alert"
    assert "100_0" in oom[0].message and "100_1" not in oom[0].message
    assert "CUDA out of memory" in oom[0].message and oom[0].fix.startswith("sacct -j 100_0 ")
    assert m.state["grafana"]["last_end"] == S0 + 30 * 60
    # the next poll does not re-raise it (window starts after last_end)
    m2 = _mon(nas, 35)
    m2.state = m.state
    assert not [a for a in g.check(m2, FakeProm(tl)) if a.kind == "denali_job"]


def test_failure_before_runner_uses_sbatch_marker(tmp_path):
    nas = tmp_path
    _submitted(nas)
    d = nas / "status" / "sbatch" / "denali" / "100_2"
    d.mkdir(parents=True)
    (d / "sbatch-start-r0.json").write_text(json.dumps({"event": "sbatch_start", "utc": (T0 + dt.timedelta(minutes=9)).isoformat(),
                                                        "host": "denali-3", "job_key": "100_2", "restart_count": 0,
                                                        "submission": "denali-a"}))
    tl = _tl([(9, 10, {"running": 1}), (10, 15, {"failed": 1})])
    m = _mon(nas, 20)
    m.state["grafana"] = {"last_end": S0 + 8 * 60, "present": False}
    al = g.check(m, FakeProm(tl))
    f = [a for a in al if a.key.startswith("grafana:failed")]
    assert len(f) == 1 and "100_2" in f[0].message and "denali-3" in f[0].message and "never wrote a start" in f[0].message


def test_unmatched_failure_and_empty_queue_gives_resubmit(tmp_path):
    nas = tmp_path
    _submitted(nas)
    tl = _tl([(0, 5, {"pending": 3}), (5, 8, {"failed": 3})])
    m = _mon(nas, 25)
    m.state["grafana"] = {"last_end": S0 - 60, "present": True, "vals": {"pending": 3}}
    al = g.check(m, FakeProm(tl))
    f = [a for a in al if a.key.startswith("grafana:failed")][0]
    assert f.message.startswith("Denali: 3 job(s)") and "died before its first NAS write" in f.message
    e = [a for a in al if a.kind == "denali_done"][0]
    assert e.severity == "alert" and "denali-a 0-2" in e.message and e.fix.startswith("TSFM_CLUSTER=denali ") and " sbatch --parsable " in e.fix
    assert "--array=0-2%8" in e.fix


def test_unreachable_is_one_warning(tmp_path):
    _submitted(tmp_path)

    class Down(FakeProm):
        def query_range(self, *a, **k):
            raise OSError("no route")
    m = _mon(tmp_path, 5)
    al = g.check(m, Down({}))
    assert [a.kind for a in al] == ["grafana"] and "grafana" not in m.state or m.state["grafana"] == {}


def test_requeue_warning(tmp_path):
    nas = tmp_path
    _submitted(nas)
    for r in range(4):
        _ev(nas, "denali", "100_0", "start", T0 + dt.timedelta(minutes=r), 0, restart=r)
    m = _mon(nas, 10)
    m.state["grafana"] = {"last_end": S0 + 540, "present": True, "vals": {"running": 1}}
    al = g.check(m, FakeProm(_tl([(0, 11, {"running": 1})])))
    assert any(a.key == "requeues:100_0:3" and a.severity == "warn" for a in al)


def test_denali_load_line():
    inst = {r"^sum\(slurm_node_gpus\{.*- ": [{"value": [0, "59"]}],
            r"^sum\(slurm_node_gpus\{": [{"value": [0, "80"]}],
            r"partition_jobs_pending": [{"value": [0, "12"]}],
            r"fairshare": [{"value": [0, "0"]}],
            r"username=": [{"metric": {"__name__": "slurm_user_jobs_running"}, "value": [0, "2"]},
                           {"metric": {"__name__": "slurm_user_jobs_gpus_alloc"}, "value": [0, "2"]}]}
    p = FakeProm({}, instant=inst)
    d = g.denali_load(p, u="ctadler", exclude="denali-[11-16]")
    assert d["idle"] == 59 and d["total"] == 80 and d["my_running"] == 2 and d["my_gpus"] == 2 and d["my_pending"] == 0
    assert d["advice"] == "submit now" and d["idle_24h"][50] == 5
    assert 'node!~"denali\\\\-(11|12|13|14|15|16)"' in p.calls[0][1]
    assert g.load_line(d).startswith("Denali: submit now | idle GPUs we may use 59/80")
    p2 = FakeProm({}, instant={**inst, r"^sum\(slurm_node_gpus\{.*- ": [{"value": [0, "3"]}]})
    assert g.denali_load(p2, u="ctadler", exclude="", history=False)["advice"] == "expect queueing"


def test_repoll_within_the_minute_sends_no_query(tmp_path):
    """12-18: a second poll in the same minute as the last sample made start > end and Prometheus answered 400,
    reported as "Grafana not reachable". Nothing new to read: no request, no alert."""
    nas = tmp_path
    _submitted(nas)
    m = _mon(nas, 30)
    m.state["grafana"] = {"last_end": S0 + 30 * 60, "present": True, "vals": {"running": 1}}
    p = FakeProm({})
    assert g.check(m, p) == [] and p.calls == []


def test_http_error_body_is_reported(monkeypatch):
    import io, urllib.error
    def boom(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(
            b'{"status":"error","errorType":"bad_data","error":"end timestamp must not be before start time"}'))
    monkeypatch.setattr(g.urllib.request, "urlopen", boom)
    with pytest.raises(ValueError, match="HTTP 400: bad_data: end timestamp must not be before start time"):
        g.Prom(gap_s=0).query_range("x", 2, 1)


def test_empty_queue_alert_skips_gates_and_stale_gaps(tmp_path):
    """12-18: the queue was empty for a while, then new gates jobs were submitted in the same window. No alert
    for the refilled gap, and gates submissions (chosen tasks only, on purpose) never get resubmit lines."""
    nas = tmp_path
    _submitted(nas)
    # empty, then back: stale
    tl = _tl([(0, 5, {"running": 1}), (20, 25, {"running": 2})])
    m = _mon(nas, 25)
    m.state["grafana"] = {"last_end": S0 - 60, "present": True, "vals": {"running": 1}}
    assert not [a for a in g.check(m, FakeProm(tl)) if a.kind == "denali_done"]
    # empty to the end, but the only unfinished submission is a gates one: no resubmit
    (nas / "jobs" / "denali-a" / "gates.tsv").write_text("0\tenv\t-\tt00-env\n")
    tl = _tl([(0, 5, {"running": 1})])
    m = _mon(nas, 25)
    m.state["grafana"] = {"last_end": S0 - 60, "present": True, "vals": {"running": 1}}
    e = [a for a in g.check(m, FakeProm(tl)) if a.kind == "denali_done"]
    assert len(e) == 1 and e[0].severity == "info" and not e[0].fix


def test_gates_sbatch_marker_uses_gate_results(tmp_path):
    """214748: gates tasks never write runner start events; one with a gate result is not a candidate, one without
    is reported as 'no gate result yet' (not as a runner that never started)."""
    nas = tmp_path
    _submitted(nas)
    (nas / "jobs" / "denali-a" / "gates.tsv").write_text("0\\tenv\\t-\\n")
    for task in (2, 3):
        d = nas / "status" / "sbatch" / "denali" / f"100_{task}"
        d.mkdir(parents=True)
        (d / "sbatch-start-r0.json").write_text(json.dumps({"event": "sbatch_start", "utc": (T0 + dt.timedelta(minutes=9)).isoformat(),
                                                            "host": "denali-3", "job_key": f"100_{task}", "restart_count": 0,
                                                            "submission": "denali-a"}))
    gd = nas / "status" / "denali_gates"
    gd.mkdir(parents=True)
    (gd / "100_t02-env.json").write_text(json.dumps({"array_job_id": "100", "task": 2, "name": "t02-env", "pass": True,
                                                     "submission": "denali-a", "utc": (T0 + dt.timedelta(minutes=10)).isoformat()}))
    tl = _tl([(9, 10, {"running": 1}), (10, 15, {"failed": 1})])
    m = _mon(nas, 20)
    m.state["grafana"] = {"last_end": S0 + 8 * 60, "present": False}
    al = g.check(m, FakeProm(tl))
    f = [a for a in al if a.key.startswith("grafana:failed")]
    assert len(f) == 1 and "100_2" not in f[0].message and "never wrote a start" not in f[0].message
    assert "100_3" in f[0].message and "no gate result yet" in f[0].message
