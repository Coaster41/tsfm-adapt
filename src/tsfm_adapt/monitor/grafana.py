"""Denali job state from the ICS Grafana -> Prometheus proxy (findings: docs/DENALI_GRAFANA_MONITOR.md).

markov-2 has no Denali login; the Slurm exporter's per-user gauges (scraped every 60 s, ~13 days of history,
anonymous read through Grafana) are the only live view of the Denali queue. They carry no job ids:
``slurm_user_jobs_<state>`` counts *my jobs currently in that state in squeue*; a finished job shows ~5 min
(MinJobAge) and a user with no jobs has no series at all. So:

* each poll reads the 1-min history since the last poll (``query_range``), so a 5-min blip is not missed
  however late the poll runs (as long as it is < MAX_LOOKBACK_S);
* a positive step of a terminal gauge = that many jobs entered the state; ``up{job="slurm_jua"}`` bounds how far
  the window may advance (exporter down -> hold, catch up later);
* the series of the user vanishing for >= ABSENT_AFTER_S = my queue is empty;
* events are attributed to NAS job keys (start/end events, heartbeats, sbatch-start markers) and log tails.

Requests: one ``query_range`` + nothing else per poll (``denali-load``: 6 requests), >= REQUEST_GAP_S apart.
"""

from __future__ import annotations

import datetime as dt
import getpass
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from tsfm_adapt.contracts import status as st

BASE = os.environ.get("TSFM_GRAFANA_PROM",
                      "https://grafana.ics.uci.edu/api/datasources/proxy/uid/deq6o3hzh3vnkb/api/v1")
INSTANCE = "slurm-denali.ics.uci.edu:7002"
CLUSTER = "denali"
ACCOUNT = "denali_datalab.a"
PARTITION = "spot.p"
TERMINAL = {"outofmemory": "alert", "failed": "alert", "node_failed": "alert", "timeout": "alert",
            "cancelled": "info", "preempted": "info"}
STATES = ("running", "pending", "completed", *TERMINAL)
STEP = 60
FIRST_LOOKBACK_S = 1800
MAX_LOOKBACK_S = 24 * 3600
ABSENT_AFTER_S = 600
EXPORTER_STALE_S = 600
MATCH_BEFORE_S = st.STALE_AFTER_S     # an ended/dead job may have last written this long before the blip
MATCH_AFTER_S = 180                   # ... or this long after (NAS / scrape lag)
REQUEST_GAP_S = 1.0
LOG_TAIL = 20
REQUEUE_WARN = 3
MIN_IDLE = 8   # denali-load advice: idle usable GPUs (spot.p pending is shown, not used: on 2026-12-17 96 jobs
               # were pending with 68 usable GPUs idle, i.e. they wait on their own limits, not on GPUs)


def user() -> str:
    return os.environ.get("TSFM_DENALI_USER") or getpass.getuser()


def hostlist_regex(spec: str) -> str:
    """Slurm hostlist (``denali-[11-16]``, ``a-[1,3-4],b``) -> PromQL regex."""
    out = []
    for part in re.findall(r"[^,\[]+(?:\[[^\]]*\])?", spec):
        m = re.fullmatch(r"([^\[]*)\[([^\]]*)\]", part)
        if not m:
            out.append(re.escape(part))
            continue
        names = []
        for r in m.group(2).split(","):
            a, _, b = r.partition("-")
            names += [str(i) for i in range(int(a), int(b or a) + 1)]
        out.append(re.escape(m.group(1)) + "(" + "|".join(names) + ")")
    return "|".join(out)


class Prom:
    """Read-only Prometheus HTTP API through the Grafana datasource proxy, rate-limited."""

    def __init__(self, base: str = BASE, timeout: float = 30.0, gap_s: float = REQUEST_GAP_S):
        self.base, self.timeout, self.gap_s, self._last = base.rstrip("/"), timeout, gap_s, 0.0
        self.requests = 0
        self.force = False  # query even without an active Denali submission (`poll --grafana on`)

    def get(self, path: str, params: dict) -> dict:
        wait = self._last + self.gap_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        url = f"{self.base}/{path}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "tsfm-adapt-monitor"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                d = json.load(r)
        except urllib.error.HTTPError as e:  # Prometheus says why in the body (e.g. a bad time range)
            try:
                body = json.loads(e.read() or b"{}")
            except ValueError:
                body = {}
            raise ValueError(f"prometheus HTTP {e.code}: {body.get('errorType')}: {body.get('error')}") from e
        finally:
            self._last = time.monotonic()
            self.requests += 1
        if d.get("status") != "success":
            raise ValueError(f"prometheus: {d.get('errorType')}: {d.get('error')}")
        return d["data"]

    def query(self, q: str) -> list[dict]:
        return self.get("query", {"query": q})["result"]

    def query_range(self, q: str, start: int, end: int, step: int = STEP) -> list[dict]:
        return self.get("query_range", {"query": q, "start": start, "end": end, "step": step})["result"]


def user_selector(u: str) -> str:
    return (f'{{__name__=~"slurm_user_jobs_({"|".join(STATES)})",instance="{INSTANCE}",username="{u}"}}'
            f' or up{{instance="{INSTANCE}",job="slurm_jua"}}')


# ----------------------------------------------------------------------------------------- detection
def detect(result: list[dict], gs: dict, start: int, end: int) -> tuple[list[dict], dict]:
    """Pure: query_range result + previous state -> (events, new state). Events: {"type": "terminal", "state",
    "t", "n"} | {"type": "empty", "t"} | {"type": "back", "t"} (queue non-empty again)."""
    series: dict[str, dict[int, float]] = {}
    up: dict[int, float] = {}
    for s in result:
        name = s["metric"].get("__name__", "")
        vals = {int(float(t)): float(v) for t, v in s["values"]}
        if name == "up":
            up = vals
        elif name.startswith("slurm_user_jobs_"):
            series[name[len("slurm_user_jobs_"):]] = vals
    ok = sorted(t for t, v in up.items() if v >= 1)
    gs = dict(gs)
    vals = dict(gs.get("vals", {}))
    events: list[dict] = []
    if not ok:
        return events, gs  # exporter down for the whole window: hold last_end
    last_ok = ok[-1]
    last_seen = gs.get("last_seen")
    for t in range(start, last_ok + 1, STEP):
        if t not in up:
            continue
        present = any(t in v for v in series.values())
        if present and not gs.get("present", False):
            gs["present"] = True
            events.append({"type": "back", "t": t})
        if present:
            last_seen = t
        for s in TERMINAL:
            v = series.get(s, {}).get(t, 0.0) if present else 0.0
            if v > vals.get(s, 0.0):
                events.append({"type": "terminal", "state": s, "t": t, "n": int(v - vals.get(s, 0.0))})
            vals[s] = v
        if present:
            for s in ("running", "pending", "completed"):
                vals[s] = series.get(s, {}).get(t, 0.0)
        else:
            for s in ("running", "pending", "completed"):
                vals[s] = 0.0
        if gs.get("present") and not present and last_seen is not None and t - last_seen >= ABSENT_AFTER_S:
            gs["present"] = False
            events.append({"type": "empty", "t": last_seen})
    gs.update(last_end=last_ok, vals=vals, last_seen=last_seen)
    return events, gs


def window(gs: dict, now: float) -> tuple[int, int, bool]:
    end = int(now) // STEP * STEP
    last = gs.get("last_end")
    start = (int(last) + STEP) if last else end - FIRST_LOOKBACK_S
    capped = start < end - MAX_LOOKBACK_S
    return max(start, end - MAX_LOOKBACK_S), end, capped


# ----------------------------------------------------------------------------------------- NAS side
def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _ts(s: str | None) -> float | None:
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def active_submissions(mon) -> dict[str, tuple[dict, list[dict]]]:
    """Denali submissions that were actually submitted (jobids.txt non-empty)."""
    out = {}
    for name, (sub, tasks) in mon.submissions().items():
        jf = mon.nas / "jobs" / name / "jobids.txt"
        if sub.get("cluster") == CLUSTER and jf.exists() and jf.read_text().strip():
            out[name] = (sub, tasks)
    return out


def sbatch_markers(mon) -> dict[str, dict]:
    """status/sbatch/denali/<key>/sbatch-start-r<n>.json (written by the sbatch script before exec): latest per key."""
    out: dict[str, dict] = {}
    root = mon.status / "sbatch" / CLUSTER
    if root.exists():
        for p in root.glob("*/sbatch-start-r*.json"):
            m = st.read_json_tolerant(p)
            if m and int(m.get("restart_count", 0)) >= int(out.get(p.parent.name, {}).get("restart_count", -1)):
                out[p.parent.name] = m
    return out


def log_tail(path: Path, n: int = LOG_TAIL) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 8192))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-n:])


def _log_path(mon, sub: str, key: str) -> Path:
    return mon.nas / "jobs" / sub / "logs" / f"{key.split('.p')[0]}.out"


def candidates(mon, t: float, subs: dict) -> list[dict]:
    """NAS job keys that plausibly entered a terminal state at t: started (latest restart) and silent since
    before t + MATCH_AFTER_S, or ended non-completed near t, or sbatch-started but never reached the runner."""
    by: dict[str, dict] = {}
    for e in mon.events():
        if e.get("cluster") != CLUSTER:
            continue
        k, r = e["job_key"], int(e.get("restart_count", 0))
        cur = by.setdefault(k, {"r": -1})
        if r > cur["r"]:
            by[k] = cur = {"r": r}
        if r == cur["r"]:
            cur[e["event"]] = e
    out = []
    for k, ev in by.items():
        s = ev.get("start") or ev.get("end") or {}
        sub = s.get("submission", "?")
        if "end" in ev:
            te = _ts(ev["end"].get("utc"))
            if (ev["end"].get("exit_reason") != "completed" and te is not None
                    and t - MATCH_BEFORE_S <= te <= t + MATCH_AFTER_S):
                out.append({"key": k, "sub": sub, "why": f"ended '{ev['end'].get('exit_reason')}' at {_iso(te)}"})
        elif "start" in ev:
            hb = mon.heartbeat(CLUSTER, k)
            last = _ts((hb or {}).get("utc")) or _ts(ev["start"].get("utc"))
            if last is not None and last < t + MATCH_AFTER_S:
                what = f"phase {hb.get('phase')}, run {hb.get('run_id')}" if hb else "no heartbeat"
                out.append({"key": k, "sub": sub, "why": f"no NAS write since {_iso(last)} ({what})"})
    for r in mon.gate_results():  # a gates task exits 1 (Slurm FAILED) on a failed gate, after its runner ended
        tg = _ts(r.get("utc"))
        if r.get("pass") is False and tg is not None and t - MATCH_BEFORE_S <= tg <= t + MATCH_AFTER_S:
            k = f"{r.get('array_job_id')}_{r.get('task')}"
            out.append({"key": k, "sub": r.get("submission") or "?",
                        "why": f"gate {r.get('name')} failed at {_iso(tg)}: {'; '.join(mon.gate_failures(r))}"})
    started = set(by)
    # gates tasks (env, model) do not go through the array runner: they report one gate result file per task instead
    gated = {f"{r.get('array_job_id')}_{r.get('task')}" for r in mon.gate_results()}
    for k, m in sbatch_markers(mon).items():
        tm = _ts(m.get("utc"))
        if k not in started and not any(x.startswith(k + ".p") for x in started) and tm is not None and tm <= t + MATCH_AFTER_S:
            sub = m.get("submission") or "?"
            if mon.is_gates(sub):
                if k not in gated:
                    out.append({"key": k, "sub": sub,
                                "why": f"gate task started on {m.get('host')} at {_iso(tm)}, no gate result yet"})
                continue
            out.append({"key": k, "sub": sub,
                        "why": f"sbatch started on {m.get('host')} at {_iso(tm)} but the runner never wrote a start event"})
    return out


def _attribution(mon, t: float, subs: dict, n: int = 0) -> tuple[str, str]:
    cs = candidates(mon, t, subs)
    gates = [c for c in cs if c["why"].startswith("gate ")]
    if gates and len(gates) == n:  # failed gate tasks explain the whole blip: drop live jobs that merely match by time
        cs = gates
    if cs:
        lines = [f"  {c['key']} ({c['sub']}): {c['why']}" for c in cs[:12]]
        if len(cs) > 12:
            lines.append(f"  ... and {len(cs) - 12} more")
        tail = ""
        if len(cs) == 1:
            txt = log_tail(_log_path(mon, cs[0]["sub"], cs[0]["key"]))
            tail = f"\nlog tail ({_log_path(mon, cs[0]['sub'], cs[0]['key'])}):\n{txt}" if txt else ""
        ids = ",".join(c["key"].split(".p")[0] for c in cs[:12])
        return "NAS match:\n" + "\n".join(lines) + tail, \
            f"sacct -j {ids} -o JobID,State,ExitCode,MaxRSS,NodeList,Elapsed"
    # nothing on the NAS: died before its first NAS write -> newest logs written near t
    logs = []
    for name in subs:
        d = mon.nas / "jobs" / name / "logs"
        if d.exists():
            logs += [p for p in d.glob("*.out") if abs(p.stat().st_mtime - t) <= 1800]
    logs.sort(key=lambda p: -p.stat().st_mtime)
    tails = "".join(f"\nlog tail ({p}):\n{log_tail(p, 10)}" for p in logs[:2])
    return ("no Denali job on the NAS matches (died before its first NAS write, or not a tsfm job)" + tails,
            "squeue --me -t all -o '%i %T %r %N' ; sacct -X -S now-1hour -o JobID,JobName%30,State,ExitCode,NodeList")


def requeue_alerts(mon):
    from tsfm_adapt.monitor.core import Alert
    out = []
    seen: dict[str, int] = {}
    for e in mon.events():
        if e.get("cluster") == CLUSTER and e.get("event") == "start":
            seen[e["job_key"]] = max(seen.get(e["job_key"], 0), int(e.get("restart_count", 0)))
    for k, r in sorted(seen.items()):
        if r >= REQUEUE_WARN:
            out.append(Alert(f"requeues:{k}:{r}", "preempted", "warn",
                             f"Denali job {k} has been requeued {r} times (spot.p preemption); progress is kept per "
                             "run, but check it is advancing", f"sacct -j {k.split('.p')[0]} -o JobID,State,Start,End,NodeList"))
    return out


# ----------------------------------------------------------------------------------------- monitor check
def check(mon, prom: Prom, u: str | None = None, force: bool = False) -> list:
    """Alerts from the Grafana view of my Denali jobs; state in mon.state["grafana"]. Queries only while a Denali
    submission exists (or my series were present last time, or force)."""
    from tsfm_adapt.monitor.core import Alert
    u = u or user()
    gs = mon.state.setdefault("grafana", {})
    subs = active_submissions(mon)
    if not (subs or gs.get("present") or force or getattr(prom, "force", False)):
        return []
    now = mon.now.timestamp()
    start, end, capped = window(gs, now)
    if start > end:  # polled again within the minute after the last sample: nothing new (Prometheus 400s on it)
        return []
    day = mon.now.strftime("%Y-%m-%d")
    out = []
    try:
        res = prom.query_range(user_selector(u), start, end)
    except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
        return [Alert(f"grafana_unreachable:{day}", "grafana", "warn",
                      f"ICS Grafana not reachable ({type(e).__name__}: {e}); Denali queue state unknown, NAS checks still run")]
    if capped:
        out.append(Alert(f"grafana_gap:{gs.get('last_end')}", "grafana", "warn",
                         f"monitor was not polled for > {MAX_LOOKBACK_S // 3600} h; Denali job states before "
                         f"{_iso(start)} were not checked"))
    events, new = detect(res, gs, start, end)
    if new.get("last_end") is None or now - float(new["last_end"]) > EXPORTER_STALE_S:
        out.append(Alert(f"grafana_down:{day}", "grafana", "info",
                         f"Denali Slurm exporter has no samples since "
                         f"{_iso(float(new['last_end'])) if new.get('last_end') else 'before ' + _iso(start)}; "
                         "will catch up when it returns"))
    mon.state["grafana"] = new
    # an empty queue that filled again later in this window is stale news (12-18: new jobs submitted after a gap)
    back_after = [i for i, ev in enumerate(events) if ev["type"] == "back"]
    for i, ev in enumerate(events):
        t = ev["t"]
        if ev["type"] == "terminal":
            sev = TERMINAL[ev["state"]]
            if sev == "info":
                out.append(Alert(f"grafana:{ev['state']}:{t}", "denali_job", "info",
                                 f"Denali: {ev['n']} job(s) of {u} {ev['state']} at {_iso(t)} "
                                 + ("(spot.p preemption; --requeue restarts it)" if ev["state"] == "preempted" else "")))
                continue
            msg, fix = _attribution(mon, t, subs, ev["n"])
            out.append(Alert(f"grafana:{ev['state']}:{t}", "denali_job", sev,
                             f"Denali: {ev['n']} job(s) of {u} entered {ev['state'].upper()} at {_iso(t)}\n{msg}", fix))
        elif ev["type"] == "empty" and not any(j > i for j in back_after):
            out.append(_empty_alert(mon, t, subs, u))
    out += requeue_alerts(mon)
    return out


def _empty_alert(mon, t: float, subs: dict, u: str):
    from tsfm_adapt.monitor.core import Alert
    from tsfm_adapt.runner import submit as sm
    from tsfm_adapt.settings import load_settings
    todo = []
    for name, (sub, tasks) in sorted(subs.items()):
        if mon.is_gates(name):  # gates run chosen tasks on purpose; their results are checked by check_gates
            continue
        idx = sm.unfinished(sm.task_states(mon.nas, sub, tasks))
        if idx:
            todo.append((name, sub, idx))
    if not todo:
        return Alert(f"grafana:empty:{t}", "denali_done", "info",
                     f"Denali: no jobs of {u} in the queue since {_iso(t)}; every task of "
                     f"{', '.join(sorted(subs)) or 'the active submissions'} has finished")
    vals = load_settings(CLUSTER).values
    lines = [sm.sbatch_line(sub, mon.nas, vals, idx) for name, sub, idx in todo]
    return Alert(f"grafana:empty:{t}", "denali_done", "alert",
                 f"Denali: no jobs of {u} in the queue since {_iso(t)}, but tasks are unfinished: "
                 + "; ".join(f"{n} {sm.array_spec(i, 0)}" for n, _, i in todo), "\n".join(lines))


# ----------------------------------------------------------------------------------------- should I submit?
def denali_load(prom: Prom, u: str | None = None, exclude: str | None = None, history: bool = True) -> dict:
    u = u or user()
    if exclude is None:
        from tsfm_adapt.settings import load_settings
        exclude = load_settings(CLUSTER).values.get("TSFM_SLURM_EXCLUDE", "")
    I = f'instance="{INSTANCE}"'
    rx = hostlist_regex(exclude).replace("\\", "\\\\")  # PromQL string literal: escape the backslashes
    nx = f',node!~"{rx}"' if exclude else ""
    idle_q = f"sum(slurm_node_gpus{{{I}{nx}}} - slurm_node_gpus_alloc{{{I}{nx}}})"

    def one(q):
        r = prom.query(q)
        return float(r[0]["value"][1]) if r else None

    d = {"user": u, "exclude": exclude, "idle": one(idle_q), "total": one(f"sum(slurm_node_gpus{{{I}{nx}}})"),
         "spot_pending": one(f'slurm_partition_jobs_pending{{{I},partition="{PARTITION}"}}'),
         "fairshare": one(f'last_over_time(slurm_account_fairshare{{account="{ACCOUNT}"}}[1h])')}
    mine = {r["metric"]["__name__"].rsplit("_", 1)[-1] if "gpus" not in r["metric"]["__name__"] else "gpus":
            float(r["value"][1]) for r in prom.query(
                f'{{__name__=~"slurm_user_jobs_(running|pending|gpus_alloc)",{I},username="{u}"}}')}
    d.update(my_running=mine.get("running", 0.0), my_pending=mine.get("pending", 0.0), my_gpus=mine.get("gpus", 0.0))
    if history:
        now = int(time.time()) // 300 * 300
        r = prom.query_range(idle_q, now - 86400, now, 300)
        xs = sorted(float(v) for _, v in (r[0]["values"] if r else []))
        if xs:
            d["idle_24h"] = {p: xs[min(len(xs) - 1, int(p / 100 * len(xs)))] for p in (10, 50, 90)}
    d["advice"] = "submit now" if (d["idle"] or 0) >= MIN_IDLE else "expect queueing"
    return d


def load_line(d: dict) -> str:
    f = lambda x: "?" if x is None else f"{x:.0f}"  # noqa: E731
    s = (f"Denali: {d['advice']} | idle GPUs we may use {f(d['idle'])}/{f(d['total'])} (excl. {d['exclude'] or '-'})"
         f" | spot.p pending {f(d['spot_pending'])} | mine running {f(d['my_running'])} pending {f(d['my_pending'])}"
         f" GPUs {f(d['my_gpus'])} | fairshare {d['fairshare'] if d['fairshare'] is not None else '?'}")
    if "idle_24h" in d:
        h = d["idle_24h"]
        s += f" | idle 24h p10/p50/p90 {f(h[10])}/{f(h[50])}/{f(h[90])}"
    return s + f"  (advice: idle >= {MIN_IDLE}; drained nodes count as idle)"
