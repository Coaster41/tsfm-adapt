"""Daily report: §9.4 whitelist. No test-metric key or value can reach the report text."""

from __future__ import annotations

import ast
import datetime as dt
import json
from pathlib import Path

from tsfm_adapt.contracts import status as st
from tsfm_adapt.contracts.outputs import FORBIDDEN_KEY
from tsfm_adapt.monitor.core import Monitor
from tsfm_adapt.monitor.report import EVENT_FIELDS, build_report

T0 = dt.datetime(2026, 12, 21, tzinfo=dt.timezone.utc)
POISON = 987654.321  # a value that must never appear


def test_report_has_no_test_metrics(tmp_path):
    nas = tmp_path
    d = nas / "jobs" / "s1"
    d.mkdir(parents=True)
    (d / "submission.json").write_text(json.dumps({"submission": "s1", "cluster": "denali", "release": "r",
                                                   "image": "i", "image_sha256": "x", "time_limit_s": 1, "throttle": 1}))
    (d / "tasks.json").write_text(json.dumps([{"task": 0, "cells": [], "worst_s": 1, "expected_s": 1}]))
    rid = "kairos-23m__d0__full__b4096__m1__s1__bf16"
    ev = {"schema_version": 1, "event": "end", "utc": T0.isoformat(), "cluster": "denali", "host": "h",
          "job_key": "1_0", "slurm_job_id": "1", "array_job_id": "1", "array_task_id": "0", "restart_count": 0,
          "submission": "s1", "bundle": 0, "gpu_name": "g", "n_gpus": 1, "time_limit_s": 1, "exit_reason": "completed",
          "elapsed_s": 1, "gpu_seconds": 1, "runs": {rid: "done"}, "test_wql": POISON, "unseen_mase": POISON}
    st.write_job_event(nas / "status", ev)
    rd = nas / "results" / "runs" / "kairos-23m" / "d0" / rid
    rd.mkdir(parents=True)
    rec = {"run_id": rid, "status": "ok", "steps_run": 100, "cap_hit": False, "selected_lr": "m1", "wall_s": 10,
           "ft_effect_val_loss": 0.3, "test_mase": POISON, "test_wql": POISON, "holdout_crps": POISON,
           "metrics": {"test_pce": POISON}}
    (rd / "record.json").write_text(json.dumps(rec))
    m = Monitor(nas, usd_per_gpu_h=1.0, now=T0)
    alerts = m.poll()
    text = build_report(m, m.submissions(), m.events(), alerts)
    assert str(POISON) not in text and "987654" not in text
    for word in ("test_mase", "test_wql", "unseen_mase", "holdout_crps", "test_pce"):
        assert word not in text
    for r in m.state["records"].values():
        assert set(r) <= set(st.STATUS_WHITELIST)


def test_whitelists_contain_no_metric_keys():
    for k in st.STATUS_WHITELIST + EVENT_FIELDS:
        assert not FORBIDDEN_KEY.search(k), k


def test_report_module_reads_records_only_via_whitelisted():
    """Static check: report.py never subscripts or .get()s a key outside the two whitelists."""
    src = Path(__file__).resolve().parents[1] / "src" / "tsfm_adapt" / "monitor" / "report.py"
    allowed = set(st.STATUS_WHITELIST) | set(EVENT_FIELDS) | {
        "state", "records", "throughput", "remaining_gpu_h", "done_24h_gpu_h", "eta", "nas_free_bytes",
        "gpu_hours", "usd", "cluster", "submission", "finished", "running", "ended_unfinished", "not_started"}
    for node in ast.walk(ast.parse(src.read_text())):
        keys = []
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            keys.append(node.slice.value)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            keys.append(node.args[0].value)
        for k in keys:
            assert k in allowed, f"report.py reads key {k!r} outside the whitelist"
