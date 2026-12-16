"""Daily status-only report (E4, §9.4). Also the monitor's dead-man's switch: no report = monitor down.

It sees run records only through ``contracts.status.whitelisted`` (status, divergence flag, steps, wall time,
validation loss, cap-hit flag, selected LR ...), and job events only through the status fields named in
``EVENT_FIELDS``. tests/test_monitor_report.py checks that no test-metric key or value can reach the text.
"""

from __future__ import annotations

from collections import Counter

from tsfm_adapt.contracts import status as st

EVENT_FIELDS = ("event", "cluster", "job_key", "submission", "bundle", "exit_reason", "utc", "gpu_seconds",
                "runs", "restart_count")


def _event_view(e: dict) -> dict:
    v = {k: e[k] for k in EVENT_FIELDS if k in e}
    if "runs" in v:  # outcome labels only
        v["runs"] = {k: o for k, o in v["runs"].items() if o in st.RUN_OUTCOMES}
    return v


def build_report(mon, subs: dict, events: list[dict], open_alerts: list) -> str:
    from tsfm_adapt.runner import submit as sm
    evs = [_event_view(e) for e in events]
    lines = [f"# tsfm-adapt status {mon.now:%Y-%m-%d %H:%M} UTC (status fields only, §9.4)", ""]
    sp = mon.spend(evs)
    usd = "rate not set" if sp["usd"] is None else f"${sp['usd']:,.0f} of ${mon.budget_usd:,.0f}"
    lines.append(f"- Denali spend: {sp['gpu_hours']:.1f} GPU-h ({usd})")
    tp = mon.state.get("throughput", {})
    if tp:
        lines.append(f"- Remaining (expected): {tp.get('remaining_gpu_h', 0):,.0f} GPU-h; last 24 h: "
                     f"{tp.get('done_24h_gpu_h', 0):,.1f} GPU-h; projected finish {tp.get('eta', 'n/a')}")
    if "nas_free_bytes" in mon.state:
        lines.append(f"- NAS free: {mon.state['nas_free_bytes'] / 1e12:.2f} TB")
    lines += ["", "| submission | cluster | tasks | finished | running | ended unfinished | not started |", "|---|---|---|---|---|---|---|"]
    for name, (sub, tasks) in sorted(subs.items()):
        c = Counter(s["state"] for s in sm.task_states(mon.nas, sub, tasks).values())
        lines.append(f"| {name} | {sub['cluster']} | {len(tasks)} | {c['finished']} | {c['running']} | "
                     f"{c['ended_unfinished']} | {c['not_started']} |")
    outcomes = Counter()
    for e in evs:
        if e["event"] == "end":
            outcomes.update(e.get("runs", {}).values())
    lines += ["", "Run outcomes (latest end events): " + (", ".join(f"{k} {v}" for k, v in sorted(outcomes.items())) or "none")]
    recs = [st.whitelisted(r) for r in mon.state.get("records", {}).values()]
    if recs:
        cap = sum(bool(r.get("cap_hit")) for r in recs)
        div = sum(r.get("status") == "diverged" for r in recs)
        wall = sum(float(r.get("wall_s") or 0) for r in recs) / 3600
        lines.append(f"Records read (budgets >= 4096): {len(recs)}; cap-hit {cap}; diverged {div}; wall {wall:,.1f} h")
    lines += ["", f"Open alerts ({len(open_alerts)}):"] + [f"- {a.kind}: {a.message}" for a in open_alerts[:50]]
    return "\n".join(lines) + "\n"
