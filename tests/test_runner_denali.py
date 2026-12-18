"""Denali STEP 1-3 tooling (CPU, no GPU, no Slurm): measured cost tables, grid order, makespan, gates plan,
finalize of results, bridge compare on a toy root."""

from __future__ import annotations

import json
import os
import re
import math
from pathlib import Path

import pytest

from tsfm_adapt.contracts.runspec import CellSpec
from tsfm_adapt.runner import bridge as br
from tsfm_adapt.runner import costmodel as cm
from tsfm_adapt.runner import denali_gates as dg
from tsfm_adapt.runner import denali_report as dr
from tsfm_adapt.runner.hfcache import PART2


def _ds():
    return {
        "dev_big": cm.DatasetInfo("dev_big", "development", 48, 2048, 512, 10000, 10**7, (64, 512, 4096, 32768)),
        "dev_small": cm.DatasetInfo("dev_small", "development", 12, 512, 100, 200, 3000, (64, 512, 4096)),
        "hold": cm.DatasetInfo("hold", "holdout", 30, 512, 512, 800, 300000, (4096,)),
    }


@pytest.fixture
def tables(tmp_path, monkeypatch):
    (tmp_path / "step_denali.json").write_text(json.dumps({"moirai2-11m": {"full|2048|bf16": 0.01, "head|512|bf16": 0.002}}))
    (tmp_path / "inference_denali.jsonl").write_text(
        "".join(json.dumps({"model": "moirai2-11m", "C": c, "H": h, "s_per_window": 1e-5}) + "\n" for c in (512, 2048) for h in (12, 60)))
    monkeypatch.setenv("TSFM_COST_TABLES", str(tmp_path))
    cm._step_table.cache_clear()
    yield tmp_path
    cm._step_table.cache_clear()


def test_measured_tables_override_a5000(tables):
    assert cm.step_s("moirai2-11m", "full", 2048, "bf16", "denali") == 0.01
    assert cm.step_s("moirai2-11m", "full", 2048, "fp32", "denali") == pytest.approx(0.01 * cm.FP32_FACTOR)
    assert cm.step_s("moirai2-11m", "full", 2048, "bf16") != 0.01           # markov-2 / no cluster: A5000 numbers
    assert cm.measured_step_s("tirex2-83m", "full", 2048, "bf16", "denali") is None
    ds = _ds()["dev_big"]
    fast = cm.run_seconds("moirai2-11m", "full", 4096, ds, worst=True, cluster="denali")
    slow = cm.run_seconds("moirai2-11m", "full", 4096, ds, worst=True, cluster="markov2")
    assert fast < slow
    assert fast == pytest.approx(2000 * 0.01 + (1 + 80) * 512 * 1e-5 + 2 * 10000 * 1e-5 + cm.RUN_OVERHEAD_S)


def test_grid_order_model_major_budget_order_part2_full_first(tables):
    ds = _ds()
    cells = dr.denali_cells(ds, models=("moirai2-11m", "tirex2-83m", "chronos3-25m"))
    tasks = dr.pack_grid(cells, ds, 23 * 3600)
    assert all(len({c.model for c in t.cells}) == 1 for t in tasks)  # a task never mixes models
    seq = [(c.model, c.budget, c.method) for t in tasks for c in t.cells]
    models = [m for m, _, _ in seq]
    assert [m for i, m in enumerate(models) if i == 0 or models[i - 1] != m] == ["tirex2-83m", "moirai2-11m", "chronos3-25m"]
    for m in ("tirex2-83m", "moirai2-11m", "chronos3-25m"):
        sub = [(b, meth) for mm, b, meth in seq if mm == m]
        order = [dr.GRID_ORDER.index(b) for b, _ in sub]
        assert order == sorted(order)
        if m in PART2:
            b4096 = [meth for b, meth in sub if b == 4096]
            k = max(i for i, x in enumerate(b4096) if x == "full")
            assert all(x == "full" for x in b4096[:k + 1])
    assert [t.task for t in tasks] == list(range(len(tasks)))
    assert sorted(c.cell_id for t in tasks for c in t.cells) == sorted(c.cell_id for c in cells)


def test_makespan_and_mc():
    assert dr.makespan([1, 1, 1, 1], 2) == 2
    assert dr.makespan([3, 1, 1, 1], 2) == 3
    ds = _ds()
    cells = [CellSpec("moirai2-11m", "dev_big", "full", 4096), CellSpec("moirai2-11m", "dev_small", "head", 64)]
    mc = dr.mc_total(cells, ds, draws=50)
    assert mc["p90_s"] > 0 and 0.5 < mc["mc_mean_s"] / mc["expected_s"] < 1.5


def test_parity_rel_err():
    import numpy as np
    ref = np.ones((4, 3, 2))
    x = ref.copy()
    x[0, 0, 0] = 1.5
    assert dg._rel_err(x, ref) == pytest.approx(0.5)
    assert dg._rel_err(x, ref, 0.5) == 0.0


def test_gates_plan_and_finalize(tmp_path, monkeypatch, capsys):
    nas = tmp_path / "nas"
    for d in ("jobs", "status", "envs", "releases/REL/data"):
        (nas / d).mkdir(parents=True)
    (nas / "envs" / "CURRENT").write_text("img.sif\n")
    (nas / "envs" / "img.json").write_text(json.dumps({"sha256": "ab" * 32}))
    csv = Path(dr.__file__).resolve().parents[3] / "data" / "datasets.csv"
    monkeypatch.setenv("NAS_ROOT", str(nas))
    monkeypatch.setenv("TSFM_CLUSTER", "markov2")
    from tsfm_adapt import settings
    settings.get_settings.cache_clear()
    request_cleanup = settings.get_settings.cache_clear
    assert dg.main(["plan", "g1", "--release", "REL", "--allow-missing-release", "--datasets-csv", str(csv)]) == 0
    gj = json.loads((nas / "jobs" / "g1" / "gates.json").read_text())
    kinds = [g["kind"] for g in gj["tasks"]]
    assert kinds[0] == "env" and kinds.count("model") == 13 and kinds[-1] == "preempt" and "data" in kinds
    tasks = json.loads((nas / "jobs" / "g1" / "tasks.json").read_text())
    data_ds = {c["dataset"] for t, g in zip(tasks, gj["tasks"]) if g["kind"] == "data" for c in t["cells"]}
    assert len(data_ds) == 33
    assert all(g["est_s_a5000"] <= dg.TASK_CAP_S for g in gj["tasks"] if g["kind"] == "data")
    line = (nas / "jobs" / "g1" / "submit.txt").read_text()
    assert "--array=0-" in line and "%8" in line and "--requeue" in line and "--chdir=/tmp" in line and "denali_gates.sbatch" in line
    assert "spot.p" in line and "--exclude=denali-[11-16]" in line and "--time=02:00:00" in line and "tee -a" in line
    tsv = (nas / "jobs" / "g1" / "gates.tsv").read_text().splitlines()
    assert len(tsv) == len(gj["tasks"]) and tsv[1].split("\t")[1] == "model"
    # resubmit lines (monitor, submit) run the gates script, not the grid script (12-18: rerun of one gates task)
    from tsfm_adapt.runner import submit as sm
    sub = json.loads((nas / "jobs" / "g1" / "submission.json").read_text())
    rl = sm.sbatch_line(sub, nas, settings.load_settings("denali").values, [8], throttle=1)
    assert "--array=8%1" in rl and rl.split(" | tee")[0].endswith("scripts/slurm/denali_gates.sbatch")
    rl = sm.sbatch_line(sub, nas, settings.load_settings("denali").values, [1], throttle=1,
                        extra_env=("CUDA_LAUNCH_BLOCKING=1", "TSFM_GATES_PARTS=timing"))
    assert rl.index("CUDA_LAUNCH_BLOCKING=1 TSFM_GATES_PARTS=timing sbatch ") >= 0 and "--export" not in rl
    # ... and the gates script passes them through --cleanenv into the container
    sh = (Path(dg.__file__).resolve().parents[3] / "scripts" / "slurm" / "denali_gates.sh").read_text()
    allow = re.search(r"env \| grep -E '([^']+)'", sh).group(1)
    for v in ("CUDA_LAUNCH_BLOCKING=1", "PYTORCH_NO_CUDA_MEMORY_CACHING=1", "CUBLAS_WORKSPACE_CONFIG=:32768:2", "TSFM_GATES_TIMING_STEPS=5", "TSFM_GATES_L1_DATASETS=boom", "TSFM_GATES_L1_N=8192", "TORCH_SHOW_CPP_STACKTRACES=1", "SLURM_JOB_ID=1"):
        assert re.match(allow, v), v
    assert not re.match(allow, "HOME=/x")
    # a gates submission planned before the "template" field (dn-gates-80425e1): recognised by gates.tsv
    old = {k: v for k, v in sub.items() if k != "template"}
    assert sm.sbatch_line(old, nas, settings.load_settings("denali").values, [0]).split(" | tee")[0].endswith("denali_gates.sbatch")
    (nas / "jobs" / "g1" / "gates.tsv").rename(nas / "jobs" / "g1" / "gates.tsv.x")
    assert sm.sbatch_line(old, nas, settings.load_settings("denali").values, [0]).split(" | tee")[0].endswith("grid_denali.sbatch")
    # finalize: a failed part makes the task fail loudly (exit 1, pass false)
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps({"pass": True}))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"pass": False, "issues": ["x"]}))
    out = tmp_path / "res.json"
    assert dg.main(["finalize", "--task", "1", "--name", "n", "--kind", "model", "--part", f"a={ok}", "--out", str(out)]) == 0
    assert dg.main(["finalize", "--task", "1", "--name", "n", "--kind", "model", "--part", f"a={ok}", "--part", f"b={bad}",
                    "--out", str(out)]) == 1
    assert json.loads(out.read_text())["failed_parts"] == ["b"]
    assert dg.main(["finalize", "--task", "1", "--name", "n", "--kind", "model", "--part", f"a={tmp_path / 'missing.json'}",
                    "--out", str(out)]) == 1
    assert dg.main(["finalize", "--task", "1", "--name", "n", "--kind", "model", "--part", f"a={ok}", "--shell-error", "boom",
                    "--out", str(out)]) == 1
    # COMMANDS.md before any result: STEP 1 line present, STEP 3 pending
    md = dr.write_commands(dr._nas(), gates="g1", gj=gj, repo_copy=tmp_path / "DENALI_COMMANDS.md")
    assert "denali_gates.sbatch" in md and "(generated by STEP 2 finalize)" in md
    request_cleanup()


def test_bridge_compare_toy(tmp_path):
    from tsfm_adapt.contracts import outputs as out

    def write(root: Path, cell, lr, g):
        for r in [x for x in cell.sweep_runs()] + cell.seed_runs(lr):
            d = out.run_dir(root, r)
            d.mkdir(parents=True)
            (d / "DONE.json").write_text("{}")
            (d / "record.json").write_text(json.dumps({"status": "ok", "val_loss_step0": 1.0,
                                                       "ft_effect_val_loss": math.exp(-g), "run_id": r.run_id}))
    for c in br.cells():
        write(tmp_path / "bridge" / "markov2" / "results", c, "m1", 0.03)
        write(tmp_path / "bridge" / "denali" / "results", c, "m1", 0.033)
    res = br.compare(tmp_path)
    assert res["complete"] and res["mean_signed_delta"] == pytest.approx(0.003, abs=1e-9)
    assert all(abs(r["delta_g_val"] - 0.003) < 1e-9 for r in res["cells"])
    assert not res["pass"]  # mean signed 0.003 > 0.002
    assert "FAIL" in br.compare_md(res)


def test_command_line_denali_has_no_export(tmp_path):
    """Denali holds every task with an explicit --export=ALL,VAR=... (12-17, 214266): env goes before sbatch."""
    import pytest
    from tsfm_adapt.runner.submit import command_line
    args = ["sbatch", "--parsable", "--array=0-1%8", "/r/x.sbatch"]
    d = command_line("denali", args, ["TSFM_CLUSTER=denali", "TSFM_RELEASE_DIR=/r"], tmp_path / "j.txt")
    assert d.startswith("TSFM_CLUSTER=denali TSFM_RELEASE_DIR=/r sbatch --parsable ") and "--export" not in d
    assert d.endswith(f" /r/x.sbatch | tee -a {tmp_path / 'j.txt'}")
    m = command_line("markov2", args, ["TSFM_CLUSTER=markov2"], tmp_path / "j.txt")
    assert m.startswith("sbatch ") and "--export=ALL,TSFM_CLUSTER=markov2 /r/x.sbatch" in m
    with pytest.raises(ValueError):
        command_line("denali", args, ["TSFM_X=a b"], tmp_path / "j.txt")


def test_gate_timing_keeps_first_error_when_cuda_context_dies(monkeypatch):
    """214270_1-3 (chronos3 on the RTX PRO 6000): a sticky CUDA error surfaced in empty_cache() outside the try,
    so the timing part lost its rows and the original error. Now the row with the first error is kept."""
    import torch

    def boom(*a, **k):
        raise RuntimeError("first error")

    def sticky():
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(dg, "_fd", lambda ds: object())
    monkeypatch.setattr(dg, "_load", boom)
    monkeypatch.setattr(torch.cuda, "empty_cache", sticky)
    monkeypatch.setattr("tsfm_adapt.finetune.runloop.setup_determinism", lambda: None)
    r = dg.gate_timing("chronos3-25m", "cuda", 1024)
    assert r["pass"] is False and "aborted" in r and len(r["train"]) == 1
    assert r["train"][0]["error"] == "RuntimeError: first error" and r["train"][0]["method"] == "head"
    assert "first error" in r["train"][0]["traceback"] and "boom" in r["train"][0]["traceback"]
    assert dg._empty_cache().startswith("empty_cache: RuntimeError: CUDA error")


def test_gate_variants_runs_each_variant_in_its_own_process(monkeypatch, capsys, tmp_path):
    """Diagnostic for the chronos3 cuBLAS fault (214360/214366): a crashed variant (sticky CUDA error, no JSON)
    is recorded as failed and the next variant still runs."""
    import subprocess
    import types

    def fake_run(cmd, **kw):
        v = cmd[cmd.index("--variant") + 1]
        if v == "base":
            return types.SimpleNamespace(returncode=-6, stdout="", stderr="[timing-row] start head@512\n"
                                         "terminate called after throwing CUBLAS_STATUS_INTERNAL_ERROR\n" + "frame\n" * 900)
        return types.SimpleNamespace(returncode=0, stdout=json.dumps({"variant": v, "pass": True}) + "\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    r = dg.gate_variants("chronos3-25m", "cuda", tmp_path)
    assert [x["variant"] for x in r["rows"]] == list(dg.VARIANTS)
    assert "base" not in r["variants_ok"] and "fp32" in r["variants_ok"]
    assert "terminate called" in r["rows"][0]["stderr_head"] and r["rows"][0]["progress"] == ["[timing-row] start head@512"]
    assert "terminate called" in (tmp_path / "variant-base.stderr").read_text()
    monkeypatch.setattr(dg, "variant_run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert dg.main(["variant", "--model", "m", "--variant", "fp32", "--device", "cpu"]) == 1
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["error"] == "RuntimeError: boom"


def test_cublas_workspace_is_denali_only():
    """214366: 32 MiB cuBLAS workspaces fix tirex2 on the RTX PRO 6000; markov2 keeps run.py's ':4096:8'."""
    from tsfm_adapt import settings
    assert settings.load_settings("denali").values["CUBLAS_WORKSPACE_CONFIG"] == ":32768:2"
    assert "CUBLAS_WORKSPACE_CONFIG" not in settings.load_settings("markov2").values
    root = Path(dg.__file__).resolve().parents[3] / "scripts" / "slurm"
    for f in ("grid_job.sh", "denali_gates.sh"):
        allow = re.search(r"env \| grep -E '([^']+)'", (root / f).read_text()).group(1)
        assert re.match(allow, "CUBLAS_WORKSPACE_CONFIG=:32768:2"), f
    # markov2 (grid_job.sh via grid_markov2.sbatch, --export=ALL): a value from the submitting shell must not pass
    import subprocess
    job = (root / "grid_job.sh").read_text()
    guard = next(ln for ln in job.splitlines() if "unset CUBLAS_WORKSPACE_CONFIG" in ln)
    for cl, want in (("markov2", ""), ("denali", ":32768:2")):
        out = subprocess.run(["bash", "-c", f'{guard}; printf %s "${{CUBLAS_WORKSPACE_CONFIG:-}}"'], capture_output=True,
                             text=True, env={"PATH": "/usr/bin:/bin", "TSFM_CLUSTER": cl,
                                             "CUBLAS_WORKSPACE_CONFIG": ":32768:2"}).stdout
        assert out == want, cl
    assert job.index(guard) < job.index("env | grep -E")
    src = (root.parents[1] / "src" / "tsfm_adapt" / "finetune" / "run.py").read_text()
    assert 'os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")' in src


def test_seq_variants_replay_timing_with_empty_cache_modes(monkeypatch):
    """214390: every variant passed in a fresh process, so the chronos3 fault needs the timing sequence; the seq
    variants replay it with empty_cache on / off / after a synchronize."""
    import torch
    seen = {}

    def fake_timing(model, device, eb):
        seen["mode"] = os.environ["TSFM_GATES_EMPTY_CACHE"]
        return {"pass": False, "train": [{"method": "head", "C_nominal": 2048, "error": "CUBLAS"}], "inference": [],
                "aborted": "x"}

    monkeypatch.setattr(dg, "gate_timing", fake_timing)
    monkeypatch.delenv("TSFM_GATES_EMPTY_CACHE", raising=False)
    monkeypatch.delenv("TSFM_GATES_TIMING_C", raising=False)
    blas = []
    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", lambda b=None: blas.append(b))
    rr0 = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    r = dg.variant_run("chronos3-25m", "t2048_lt", "cuda")
    assert os.environ["TSFM_GATES_TIMING_C"] == "2048" and blas == ["cublaslt"]
    monkeypatch.delenv("TSFM_GATES_TIMING_C")
    dg.variant_run("chronos3-25m", "seq_norr", "cuda")
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = rr0
    for v, mode in dg.SEQ_MODES.items():
        r = dg.variant_run("chronos3-25m", v, "cuda")
        assert seen["mode"] == mode and r["error"] == "CUBLAS" and r["rows"] == ["head@2048"] and r["pass"] is False
        assert r["failed_row"] == "head@2048"
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("e"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("s"))
    for mode, want in (("off", []), ("on", ["e"]), ("sync", ["s", "e"])):
        calls.clear()
        monkeypatch.setenv("TSFM_GATES_EMPTY_CACHE", mode)
        assert dg._empty_cache() == "" and calls == want


def test_timing_sequence_filter_orders_rows(monkeypatch):
    """Bisect knob (214414): TSFM_GATES_TIMING_SEQ runs exactly these method@C rows in this order, no inference;
    default plan unchanged (C 512 head/lora/full, then C 2048)."""
    monkeypatch.setattr(dg, "_fd", lambda ds: object())
    monkeypatch.setattr(dg, "_load", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr("tsfm_adapt.finetune.runloop.setup_determinism", lambda: None)
    monkeypatch.delenv("TSFM_GATES_TIMING_C", raising=False)
    monkeypatch.setenv("TSFM_GATES_TIMING_SEQ", "full@512,head@2048")
    r = dg.gate_timing("chronos3-25m", "cpu", 32)
    assert [(x["method"], x["C_nominal"]) for x in r["train"]] == [("full", 512), ("head", 2048)] and r["inference"] == []
    monkeypatch.delenv("TSFM_GATES_TIMING_SEQ")
    r = dg.gate_timing("chronos3-25m", "cpu", 32)
    assert [(x["method"], x["C_nominal"]) for x in r["train"]] == [(m, c) for c in (512, 2048) for m in dg.METHODS]


def test_image_split_denali_pointer(tmp_path, monkeypatch):
    """12-18 (Coen, lead): Denali takes envs/CURRENT.denali; markov-2 stays on envs/CURRENT byte for byte; the
    sha256 comes from the named image's sidecar; written submissions keep their recorded image."""
    import io, contextlib, shutil
    from tsfm_adapt.runner import bundles as bd
    from tsfm_adapt.runner import submit as sm
    from tsfm_adapt import settings
    repo = Path(dg.__file__).resolve().parents[3]
    nas = tmp_path / "nas"
    for d in ("jobs", "status", "envs", "releases/REL/data", "releases/REL/configs"):
        (nas / d).mkdir(parents=True)
    (nas / "releases/REL/RELEASE.json").write_text("{}")
    shutil.copy(repo / "data/datasets.csv", nas / "releases/REL/data/datasets.csv")
    shutil.copy(repo / "configs/protocol_microbatch.yaml", nas / "releases/REL/configs/protocol_microbatch.yaml")
    envs = nas / "envs"
    (envs / "CURRENT").write_text("img.sif\n")
    (envs / "img.json").write_text(json.dumps({"sha256": "ab" * 32}))
    monkeypatch.setenv("NAS_ROOT", str(nas))
    monkeypatch.setenv("TSFM_CLUSTER", "markov2")
    settings.get_settings.cache_clear()

    def make(name, cluster):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sm.main(["make", name, "--cluster", cluster, "--models", "chronos2-28m", "--datasets", "ilinet", "--release", "REL"])
        return json.loads((nas / "jobs" / name / "submission.json").read_text()), (nas / "jobs" / name / "submit.txt").read_text()

    # no CURRENT.denali: both clusters on CURRENT
    assert bd.current_image(envs, "denali") == bd.current_image(envs, "markov2") == ("img.sif", "ab" * 32)
    m_before, txt_before = make("m-a", "markov2")
    d_before, _ = make("d-a", "denali")
    assert (d_before["image"], d_before["image_sha256"]) == ("img.sif", "ab" * 32)
    # CURRENT.denali: Denali moves; its sha256 is the named image's, never CURRENT's
    (envs / "CURRENT.denali").write_text("den.sif\n")
    with pytest.raises(FileNotFoundError):
        bd.current_image(envs, "denali")  # no sidecar for den.sif: refuse rather than borrow CURRENT's sha
    (envs / "den.json").write_text(json.dumps({"sha256": "cd" * 32}))
    assert bd.current_image(envs, "denali") == ("den.sif", "cd" * 32)
    assert bd.current_image(envs, "markov2") == ("img.sif", "ab" * 32)
    m_after, txt_after = make("m-b", "markov2")
    assert (m_after["image"], m_after["image_sha256"]) == (m_before["image"], m_before["image_sha256"])
    assert txt_after == txt_before.replace("m-a", "m-b")  # markov-2 lines byte-identical
    d_after, txt = make("d-b", "denali")
    assert (d_after["image"], d_after["image_sha256"]) == ("den.sif", "cd" * 32) and "TSFM_IMAGE=den.sif" in txt
    assert dg.main(["plan", "g", "--release", "REL", "--models", "chronos3-25m"]) == 0
    g = json.loads((nas / "jobs" / "g" / "submission.json").read_text())
    assert (g["image"], g["image_sha256"]) == ("den.sif", "cd" * 32)
    # a submission written before the switch keeps its recorded image on resubmit
    rl = sm.sbatch_line(d_before, nas, settings.load_settings("denali").values, [0])
    assert f"TSFM_IMAGE=img.sif TSFM_IMAGE_SHA256={'ab' * 32}" in rl and "den.sif" not in rl
    settings.get_settings.cache_clear()


def test_parity_rounding_diagnostic(monkeypatch):
    """12-18: beside the unchanged parity criterion, count misses that are whole-unit rounding flips and measure
    the p99 before rounding (adapters with ``integer_rounding``); the flag is restored afterwards."""
    import numpy as np
    n, H = 10, 4
    ctx = np.tile(np.arange(8, dtype=np.float32), (n, 1))
    q_cpu = np.full((n, H, 3), 4.0, np.float32)
    qrun = q_cpu.copy()
    qrun[0, 0, 0] = 5.0      # a 1-unit flip: rel 0.25
    qrun[1, 0, 0] = 6.0      # a 2-unit miss
    calls = []

    class A:
        integer_rounding = True

    def fake_predict(a, c, h, bf16, b):
        calls.append(a.integer_rounding)
        return q_cpu + (0.01 if a is gpu else 0.0)
    monkeypatch.setattr("tsfm_adapt.finetune.runloop.predict", fake_predict)
    gpu, cpu = A(), A()
    d = dg._rounding_diag("chronos3-25m", gpu, cpu, ctx, H, True, q_cpu, qrun)
    assert d["integer_windows"] == n and d["windows_over_tol"] == 2 and d["windows_over_tol_one_unit_flip"] == 1
    assert calls == [False, False] and gpu.integer_rounding and cpu.integer_rounding
    assert d["run_forecast_rel_p99_prerounding"] == pytest.approx(0.01 / 4, rel=1e-3)
    d = dg._rounding_diag("moirai2-11m", object(), object(), ctx, H, True, q_cpu, qrun)  # no flag: counts only
    assert "run_forecast_rel_p99_prerounding" not in d and d["windows_over_tol"] == 2


def test_chronos3_integer_rounding_flag_default_on():
    from tsfm_adapt.models.chronos import Chronos3Adapter, Chronos2Adapter
    assert Chronos3Adapter.integer_rounding is True and not hasattr(Chronos2Adapter, "integer_rounding")


def test_host_memory_settings_are_denali_only():
    """214705: numpy huge-page advice + glibc fresh mmaps made Denali page faults stall in failing compaction;
    Denali sets NUMPY_MADVISE_HUGEPAGE=0 and glibc heap reuse, markov2 none of them (and never inherits them)."""
    import subprocess
    from tsfm_adapt import settings
    want = {"NUMPY_MADVISE_HUGEPAGE": "0", "MALLOC_MMAP_THRESHOLD_": "1073741824", "MALLOC_TRIM_THRESHOLD_": "1073741824"}
    den, m2 = settings.load_settings("denali").values, settings.load_settings("markov2").values
    assert all(den[k] == v for k, v in want.items()) and not any(k in m2 for k in want)
    root = Path(dg.__file__).resolve().parents[3] / "scripts" / "slurm"
    for f in ("grid_job.sh", "denali_gates.sh"):
        allow = re.search(r"env \| grep -E '([^']+)'", (root / f).read_text()).group(1)
        assert all(re.match(allow, f"{k}={v}") for k, v in want.items()), f
    job = (root / "grid_job.sh").read_text()
    guard = next(ln for ln in job.splitlines() if "unset CUBLAS_WORKSPACE_CONFIG" in ln)
    for cl, keep in (("markov2", False), ("denali", True)):
        out = subprocess.run(["bash", "-c", guard + '; for k in ' + " ".join(want) + '; do printf "%s=%s;" $k "${!k:-}"; done'],
                             capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "TSFM_CLUSTER": cl, **want}).stdout
        assert (out == "".join(f"{k}={v};" for k, v in want.items())) == keep and (keep or out == "".join(f"{k}=;" for k in want)), cl
