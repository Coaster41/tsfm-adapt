"""Monitor (E1-E5): reads NAS files only, raises alerts with a copy-paste fix. Runs in the lead session on
markov-2 every 10-15 min (``python -m tsfm_adapt.monitor poll``); the session pushes each new alert.

Inputs: jobs/<submission>/{submission,tasks}.json + jobids.txt, status/jobs/<cluster>/<job_key>/*.json
(start / end / sigterm), status/heartbeats/<cluster>/<job_key>.json, status/attempts/<run>/attempt-3.json
(only for runs seen failing), run records through ``status.whitelisted`` only, results/runs/*/*/*.dup-*.

Alerts (brief "Execution" + E2):
  stale           started job, no end event, heartbeat stale (CONTRACTS §5: seq unchanged > 600 s or own utc old)
  ended_unfinished end event not 'completed', or a run failed / not started  -> the resubmit line
  not_started     jobids.txt has a submission but no start event after NOT_STARTED_H -> squeue paste
  diverged / fp32_fallback / oom / attempts   per run, from end events (+ attempt-3 markers)
  followup        fp32 follow-up cells waiting (§4.3) -> the follow-up submission line
  throughput      projected finish later than DEADLINE (01-08)
  spend           Denali spend from end events (+ running elapsed) crosses 50/75/90/100% of $2k
  nas_free        NAS free < max(1.5 x remaining storage estimate, NAS_MIN_FREE); local disks < 5 %
  cap_hit / lr_edge  at budgets >= 4096 per model: cap-hit > 10 % of runs, LR-edge > 50 % of cells (§13.6)
  duplicate       non-identical duplicate completion (.dup-* directory)
  gate_failed / gates_done   Denali gates results (status/denali_gates/*.json): a failed task (part names only),
                  and a submission whose submitted tasks have all reported (gates submissions get no runner
                  resubmit line: a failed gate needs a fix, not a blind rerun)
  denali_job / denali_done / preempted / grafana   Denali queue view from ICS Grafana (monitor/grafana.py; poll only)
Missing files mean "pending or failed", never "dead" (NFS lag); staleness is judged by seq across polls.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from tsfm_adapt.contracts import status as st

BUDGET_USD = 850.0  # Denali credits: $1,000 loaded until ~12-28 (Coen 12-18); alarm well before they run out
SPEND_THRESHOLDS = (0.5, 0.75, 0.9, 1.0)
DEADLINE = dt.datetime(2027, 1, 8, tzinfo=dt.timezone.utc)
NAS_MIN_FREE = 200e9
# Outputs still to be written, for the NAS free-space alarm (need = max(1.5 x this, NAS_MIN_FREE)). 12-18: markov-2
# grid done, Denali 294/405; the rest of Denali writes ~80 GB (deltaw ~0.56 GB per M params), so 0.15 TB (Coen OK).
# The pre-grid A7 estimate (0.8 TB) was never lowered and gave a false alarm at 1.1 TB free.
STORAGE_REMAINING_TB = 0.15
LOCAL_MIN_FREE_FRAC = 0.05
NOT_STARTED_H = 6.0
MIN_TP_GPU_H = 2.0  # no finish projection before this much work finished in the last 24 h
CAP_HIT_MAX, LR_EDGE_MAX, MIN_GROUP = 0.10, 0.50, 5
EDGE_LRS = {4096: ("m0.25", "m4"), 32768: ("m0.25", "m4")}
BAD_OUTCOMES = ("failed", "not_started")


@dataclass
class Alert:
    key: str          # de-duplication key: an alert is pushed once
    kind: str
    severity: str     # alert | warn | info
    message: str
    fix: str = ""     # copy-paste command (Denali login: sbatch/scancel/squeue only)

    def line(self) -> str:
        return f"[{self.severity}] {self.message}" + (f"\nFIX: {self.fix}" if self.fix else "")


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _t(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def parse_run_id(run_id: str) -> dict | None:
    p = run_id.split("__")
    if len(p) < 7 or not p[3].startswith("b"):
        return None
    return {"model": p[0], "dataset": p[1], "method": p[2], "budget": int(p[3][1:]), "lr_mult": p[4],
            "seed": int(p[5][1:]), "precision": p[6]}


class Monitor:
    def __init__(self, nas_root: Path, *, usd_per_gpu_h: float | None = None, budget_usd: float = BUDGET_USD,
                 local_disks: tuple[Path, ...] = (), storage_remaining_bytes: float = 0.0,
                 state_path: Path | None = None, now: dt.datetime | None = None,
                 spend_clusters: tuple[str, ...] = ("denali",)):
        self.nas = Path(nas_root)
        self.status = self.nas / "status"
        self.usd = usd_per_gpu_h
        self.budget_usd = budget_usd
        self.local_disks = local_disks
        self.storage_remaining = storage_remaining_bytes
        self.state_path = state_path or (self.status / "monitor" / "state.json")
        self.now = now or _now()
        self.spend_clusters = spend_clusters  # billed clusters (Denali spot.p bills GPUs only); tests may add markov2
        self.prom = None  # monitor.grafana.Prom: set by `poll` to add the Denali queue view (network; off in tests)
        self.state = st.read_json_tolerant(self.state_path) or {}
        for k in ("hb", "sent", "records", "retry"):
            self.state.setdefault(k, {})

    # ---------------------------------------------------------------- inputs
    def submissions(self) -> dict[str, tuple[dict, list[dict]]]:
        out = {}
        jobs = self.nas / "jobs"
        if jobs.exists():
            for d in sorted(jobs.iterdir()):
                if not d.is_dir():  # e.g. jobs/SUPERSEDED.json
                    continue
                s = st.read_json_tolerant(d / "submission.json")
                t = st.read_json_tolerant(d / "tasks.json")
                if s and t is not None:
                    out[s["submission"]] = (s, t)
        return out

    def events(self) -> list[dict]:
        evs = []
        root = self.status / "jobs"
        if root.exists():
            for c in root.iterdir():
                for jd in c.iterdir():
                    for p in jd.glob("*.json"):
                        e = st.read_json_tolerant(p)
                        if e:
                            evs.append(e)
        return evs

    def heartbeat(self, cluster: str, key: str) -> dict | None:
        return st.read_json_tolerant(st.heartbeat_path(self.status, cluster, key))

    def record(self, run_id: str) -> dict | None:
        """Whitelisted fields of a run record (§9.4); cached in the state file."""
        if run_id in self.state["records"]:
            return self.state["records"][run_id]
        r = parse_run_id(run_id)
        if r is None:
            return None
        rec = st.read_json_tolerant(self.nas / "results" / "runs" / r["model"] / r["dataset"] / run_id / "record.json")
        if rec is None:
            return None
        w = st.whitelisted(rec)
        self.state["records"][run_id] = w
        return w

    # ---------------------------------------------------------------- checks
    def poll(self) -> list[Alert]:
        subs = self.submissions()
        evs = self.events()
        alerts: list[Alert] = []
        alerts += self.check_jobs(subs, evs)
        alerts += self.check_runs(evs)
        alerts += self.check_followups(subs)
        alerts += self.check_spend(evs)
        alerts += self.check_throughput(subs, evs)
        alerts += self.check_disk()
        alerts += self.check_selection(evs)
        alerts += self.check_duplicates()
        alerts += self.check_gates(subs)
        if self.prom is not None:
            from tsfm_adapt.monitor import grafana
            alerts += grafana.check(self, self.prom)
        return alerts

    def check_jobs(self, subs, evs) -> list[Alert]:
        from tsfm_adapt.runner import submit as sm
        out = []
        by_job: dict[tuple, dict] = {}
        for e in evs:
            by_job.setdefault((e["cluster"], e["job_key"], e["restart_count"]), {})[e["event"]] = e
        hb_state = self.state["hb"]
        superseded = self.superseded()
        resub_needed = set()
        for (cluster, key, r), ev in by_job.items():
            sub = ev.get("start", ev.get("end", {})).get("submission", "?")
            if "start" in ev and "end" not in ev:
                cur = self.heartbeat(cluster, key)
                prev = hb_state.get(key)
                if cur is not None:
                    if prev is None or prev.get("seq") != cur.get("seq"):
                        hb_state[key] = {"seq": cur.get("seq"), "changed": self.now.isoformat()}
                        prev_for_check, since = None, 0.0
                    else:
                        prev_for_check = prev
                        since = (self.now - _t(prev["changed"])).total_seconds()
                    if st.is_stale(prev_for_check, cur, since, self.now):
                        jid = f"{ev['start'].get('array_job_id') or ev['start'].get('slurm_job_id')}_{ev['start'].get('array_task_id')}"
                        out.append(Alert(f"stale:{cluster}:{key}:r{r}", "stale", "alert",
                                         f"{cluster} job {key} (submission {sub}, task {ev['start'].get('bundle')}) heartbeat "
                                         f"stale since {cur.get('utc')} (phase {cur.get('phase')}, run {cur.get('run_id')})",
                                         f"scancel {jid}   # then resubmit when it has ended"
                                         + (f" (stops all {ev['start'].get('pack')} packed slots of this element; "
                                            "finished runs are kept)" if int(ev['start'].get('pack') or 1) > 1 else "")))
                else:
                    t0 = _t(ev["start"]["utc"])
                    if (self.now - t0).total_seconds() > st.STALE_AFTER_S:
                        out.append(Alert(f"nohb:{cluster}:{key}:r{r}", "stale", "warn",
                                         f"{cluster} job {key} started {ev['start']['utc']} but has no heartbeat file"))
            if "end" in ev and sub not in superseded:
                e = ev["end"]
                bad = [k for k, v in (e.get("runs") or {}).items() if v in BAD_OUTCOMES]
                if e.get("exit_reason") != "completed" or bad:
                    resub_needed.add(sub)
                    out.append(Alert(f"ended:{cluster}:{key}:r{r}", "ended_unfinished", "alert",
                                     f"{cluster} job {key} (submission {sub}, task {e.get('bundle')}) ended "
                                     f"'{e.get('exit_reason')}'; {len(bad)} runs failed or not started"))
        # one resubmit line per submission that has unfinished tasks and nothing running for them
        for name in sorted(resub_needed):
            if name not in subs or self.is_gates(name):
                continue
            sub, tasks = subs[name]
            states = sm.task_states(self.nas, sub, tasks)
            idx = sm.unfinished(states)
            if idx:
                from tsfm_adapt.settings import load_settings
                line = sm.sbatch_line(sub, self.nas, load_settings(sub["cluster"]).values, idx)
                out.append(Alert(f"resubmit:{name}:{','.join(map(str, idx))}", "ended_unfinished", "alert",
                                 f"{name}: {len(idx)} unfinished array tasks ({sm.array_spec(idx, 0)})"
                                 + (f" = array elements {sm.array_spec(sm.elements(sub, idx), 0)} (packed {sub['pack']} per GPU)"
                                    if int(sub.get("pack", 1)) > 1 else ""), line))
        # submitted but never started
        for name, (sub, tasks) in subs.items():
            jf = self.nas / "jobs" / name / "jobids.txt"
            if not jf.exists() or self.is_gates(name) or name in superseded:  # gates: chosen tasks; check_gates covers them
                continue
            age_h = (self.now.timestamp() - jf.stat().st_mtime) / 3600
            started = {e.get("bundle") for e in evs if e.get("submission") == name and e["event"] == "start"}
            # tasks queued behind the array's %N throttle are not news: alert only if fewer have started than it allows
            need = min(len(tasks), int(sub.get("throttle") or len(tasks)))
            if age_h > NOT_STARTED_H and len(started) < need:
                out.append(Alert(f"notstarted:{name}:{int(age_h // NOT_STARTED_H)}", "not_started", "info",
                                 f"{name}: {len(tasks) - len(started)} of {len(tasks)} tasks have no start event "
                                 f"{age_h:.0f} h after submission (pending or failed)",
                                 f"squeue --me -o '%i %T %M %R' > {self.status}/squeue.txt"))
        return out

    def check_runs(self, evs) -> list[Alert]:
        out = []
        for e in evs:
            if e["event"] != "end":
                continue
            errs = e.get("run_errors") or {}
            for run_id, o in (e.get("runs") or {}).items():
                err = errs.get(run_id, "")
                if o == "diverged":
                    out.append(Alert(f"div:{run_id}", "diverged", "warn", f"run diverged: {run_id}"))
                elif o == "fp32_fallback":
                    out.append(Alert(f"fp32:{run_id}", "fp32_fallback", "warn", f"fp32 fallback: {run_id}"))
                elif o == "attempts_exhausted":
                    out.append(Alert(f"exh:{run_id}", "attempts", "alert",
                                     f"run flagged after {st.MAX_ATTEMPTS} attempts: {run_id}"))
                elif o == "failed":
                    self.state["retry"][run_id] = 1
                    if "OutOfMemory" in err or "out of memory" in err.lower():
                        out.append(Alert(f"oom:{run_id}", "oom", "alert",
                                         f"OOM (fixed micro-batch; never adapted): {run_id}",
                                         "fix the micro-batch table (train) and make a follow-up release"))
        for run_id in list(self.state["retry"]):
            if (self.status / "attempts" / run_id / f"attempt-{st.MAX_ATTEMPTS}.json").exists():
                out.append(Alert(f"att3:{run_id}", "attempts", "warn", f"run at its third attempt: {run_id}"))
                del self.state["retry"][run_id]
        return out

    def check_followups(self, subs) -> list[Alert]:
        out = []
        for name in subs:
            fu = sorted((self.nas / "jobs" / name / "followups").glob("*.json"))
            if fu:
                out.append(Alert(f"followup:{name}:{len(fu)}", "followup", "warn",
                                 f"{name}: {len(fu)} fp32 follow-up cells waiting (§4.3)",
                                 f"PYTHONPATH=src python -m tsfm_adapt.runner.submit followup {name}   # on markov-2; prints the sbatch line"))
        return out

    def spend(self, evs) -> dict:
        """Denali GPU-hours and $ from end events (+ elapsed of running jobs from their heartbeats)."""
        ended, running = 0.0, 0.0
        ends = {(e["job_key"], e["restart_count"]) for e in evs if e["event"] == "end" and e["cluster"] in self.spend_clusters}
        for e in evs:
            if e["cluster"] not in self.spend_clusters:
                continue
            if e["event"] == "end":
                ended += float(e.get("gpu_seconds") or 0)
            elif e["event"] == "start" and (e["job_key"], e["restart_count"]) not in ends:
                hb = self.heartbeat(e["cluster"], e["job_key"])
                el = float(hb["elapsed_s"]) if hb else (self.now - _t(e["utc"])).total_seconds()
                running += el * float(e.get("n_gpus") or 1)
        h = (ended + running) / 3600
        return {"gpu_hours": h, "gpu_hours_ended": ended / 3600, "usd": None if self.usd is None else h * self.usd}

    def check_spend(self, evs) -> list[Alert]:
        s = self.spend(evs)
        if self.usd is None:
            return [Alert("spend:norate", "spend", "warn",
                          f"Denali spend unknown in $: {s['gpu_hours']:.1f} GPU-h so far; set the $/GPU-h rate")]
        out = []
        for th in SPEND_THRESHOLDS:
            if s["usd"] >= th * self.budget_usd:
                out.append(Alert(f"spend:{th}", "spend", "alert" if th >= 0.9 else "warn",
                                 f"spend ({'+'.join(self.spend_clusters)}) ${s['usd']:,.2f} ({s['gpu_hours']:.1f} GPU-h) "
                                 f">= {th:.0%} of ${self.budget_usd:,.2f}", "squeue --me   # decide with the advisor before more submissions"))
        return out

    def check_throughput(self, subs, evs) -> list[Alert]:
        from tsfm_adapt.runner import submit as sm
        remaining, done_recent = 0.0, 0.0
        superseded = self.superseded()  # replaced on purpose: their unfinished tasks will never run
        for name, (sub, tasks) in subs.items():
            if name in superseded:
                continue
            states = sm.task_states(self.nas, sub, tasks)
            exp = {t["task"]: t["expected_s"] for t in tasks}
            for t, s in states.items():
                if s["state"] != "finished":
                    remaining += exp.get(t, 0.0)
        cutoff = self.now - dt.timedelta(hours=24)
        for e in evs:
            if e["event"] == "end" and e.get("exit_reason") == "completed" and _t(e["utc"]) > cutoff:
                done_recent += float(e.get("gpu_seconds") or 0)
        self.state["throughput"] = {"remaining_gpu_h": remaining / 3600, "done_24h_gpu_h": done_recent / 3600}
        if remaining <= 0 or done_recent < MIN_TP_GPU_H * 3600:
            return []
        eta = self.now + dt.timedelta(hours=24 * remaining / done_recent)
        self.state["throughput"]["eta"] = eta.isoformat(timespec="minutes")
        if eta > DEADLINE:
            return [Alert(f"throughput:{eta.date()}", "throughput", "warn",
                          f"projected finish {eta:%Y-%m-%d} (remaining {remaining / 3600:,.0f} GPU-h at "
                          f"{done_recent / 3600:,.0f} GPU-h/day) is after {DEADLINE:%m-%d}")]
        return []

    def check_disk(self) -> list[Alert]:
        out = []
        try:
            free = shutil.disk_usage(self.nas).free
        except OSError:
            return []
        self.state["nas_free_bytes"] = free
        need = max(1.5 * self.storage_remaining, NAS_MIN_FREE)
        if free < need:
            out.append(Alert(f"nas:{int(free // 50e9)}", "nas_free", "alert",
                             f"NAS free {free / 1e12:.2f} TB < {need / 1e12:.2f} TB needed "
                             f"(1.5 x remaining estimate {self.storage_remaining / 1e12:.2f} TB)",
                             "drop D14 checkpoints first (storage table); free lab space"))
        for d in self.local_disks:
            try:
                u = shutil.disk_usage(d)
            except OSError:
                continue
            if u.free / u.total < LOCAL_MIN_FREE_FRAC:
                out.append(Alert(f"local:{d}:{int(100 * u.free / u.total)}", "local_free", "warn",
                                 f"{d} on markov-2 has {u.free / 1e9:.0f} GB free ({100 * u.free / u.total:.1f} %)"))
        return out

    def check_selection(self, evs) -> list[Alert]:
        groups: dict[tuple, dict] = {}
        for e in evs:
            if e["event"] != "end":
                continue
            for run_id, o in (e.get("runs") or {}).items():
                if o not in ("done", "skipped_done", "fp32_fallback"):
                    continue
                p = parse_run_id(run_id)
                if not p or p["budget"] < 4096:
                    continue
                rec = self.record(run_id)
                if rec is None:
                    continue
                g = groups.setdefault((p["model"], p["budget"]), {"runs": 0, "cap": 0, "cells": {}})
                g["runs"] += 1
                g["cap"] += bool(rec.get("cap_hit"))
                if p["seed"] in (1, 2) and rec.get("selected_lr"):
                    g["cells"][run_id.rsplit("__s", 1)[0]] = rec["selected_lr"]
        out = []
        for (m, b), g in sorted(groups.items()):
            if g["runs"] >= MIN_GROUP and g["cap"] / g["runs"] > CAP_HIT_MAX:
                out.append(Alert(f"cap:{m}:{b}:{int(10 * g['cap'] / g['runs'])}", "cap_hit", "warn",
                                 f"{m} @ {b}: {g['cap']}/{g['runs']} runs hit the step cap (> {CAP_HIT_MAX:.0%}, §13.6)"))
            cells = g["cells"]
            if len(cells) >= MIN_GROUP:
                edge = sum(v in EDGE_LRS[b] for v in cells.values())
                if edge / len(cells) > LR_EDGE_MAX:
                    out.append(Alert(f"lredge:{m}:{b}:{int(10 * edge / len(cells))}", "lr_edge", "warn",
                                     f"{m} @ {b}: selected LR at the grid edge in {edge}/{len(cells)} cells (> {LR_EDGE_MAX:.0%})"))
        return out

    def check_duplicates(self) -> list[Alert]:
        runs = self.nas / "results" / "runs"
        if not runs.exists():
            return []
        return [Alert(f"dup:{p.name}", "duplicate", "alert", f"non-identical duplicate completion kept as {p}",
                      "compare the two DONE.json files; determinism check (§13.1)")
                for p in runs.glob("*/*/*.dup-*")]

    def is_gates(self, name: str) -> bool:
        return (self.nas / "jobs" / name / "gates.tsv").exists()

    def superseded(self) -> dict[str, str]:
        """$NAS_ROOT/jobs/SUPERSEDED.json: {submission: reason} for submissions cancelled or replaced on purpose.
        The not-started and unfinished checks and their resubmit lines skip them; spend/GPU-h accounting does not."""
        try:
            d = json.loads((self.nas / "jobs" / "SUPERSEDED.json").read_text())
        except (OSError, ValueError):
            return {}
        return {str(k): str(v) for k, v in d.items()} if isinstance(d, dict) else {}

    def gate_results(self) -> list[dict]:
        d = self.status / "denali_gates"
        return [r for p in sorted(d.glob("*.json")) if (r := st.read_json_tolerant(p))] if d.exists() else []

    @staticmethod
    def gate_failures(r: dict) -> list[str]:
        """Names of the failed parts (and sub-parts of a model's gates), never their values."""
        out = []
        for k, v in (r.get("parts") or {}).items():
            if isinstance(v, dict) and v.get("pass") is False:
                sub = [n for n, x in (v.get("parts") or {}).items() if isinstance(x, dict) and x.get("pass") is False]
                out.append(f"{k}[{','.join(sub)}]" if sub else k)
        return out + [f"shell: {e}" for e in (r.get("shell_errors") or [])][:3]

    def check_gates(self, subs) -> list[Alert]:
        out = []
        res = self.gate_results()
        for r in res:
            if r.get("pass") is False:
                key = f"{r.get('array_job_id')}_{r.get('task')}"
                out.append(Alert(f"gate:{key}:r{r.get('restart_count', 0)}", "gate_failed", "alert",
                                 f"Denali gate {r.get('name')} ({r.get('submission')}, job {key}, "
                                 f"{str(r.get('host', '?')).split('.')[0]}) FAILED: {'; '.join(self.gate_failures(r)) or '?'}"))
        for name in subs:
            if not self.is_gates(name):
                continue
            logs = self.nas / "jobs" / name / "logs"
            submitted = {p.stem for p in logs.glob("*_*.out")} if logs.exists() else set()
            if not submitted:
                continue
            mine = [r for r in res if r.get("submission") == name and f"{r.get('array_job_id')}_{r.get('task')}" in submitted]
            if len({f"{r.get('array_job_id')}_{r.get('task')}" for r in mine}) == len(submitted):
                n_ok = sum(r.get("pass") is True for r in mine)
                out.append(Alert(f"gates_done:{name}:{len(submitted)}", "gates_done", "info",
                                 f"{name}: all {len(submitted)} submitted gate tasks reported: {n_ok} PASS, "
                                 f"{len(submitted) - n_ok} FAIL"))
        return out

    # ---------------------------------------------------------------- state
    def new_alerts(self, alerts: list[Alert]) -> list[Alert]:
        fresh = [a for a in alerts if a.key not in self.state["sent"]]
        for a in fresh:
            self.state["sent"][a.key] = self.now.isoformat(timespec="seconds")
        return fresh

    def save(self) -> None:
        self.state["last_poll"] = self.now.isoformat(timespec="seconds")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(f".{self.state_path.name}.{os.getpid()}")
        tmp.write_text(json.dumps(self.state, indent=1, default=str))
        os.replace(tmp, self.state_path)

    def write_outbox(self, alerts: list[Alert]) -> None:
        d = self.status / "monitor" / "alerts"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{self.now:%Y-%m-%d}.jsonl", "a") as f:
            for a in alerts:
                f.write(json.dumps({"utc": self.now.isoformat(timespec="seconds"), **asdict(a)}) + "\n")
