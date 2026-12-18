"""Denali STEP 1 gates (one array job; docs/DENALI_COMMANDS.md). Fails loudly: every task ends with
``$NAS_ROOT/status/denali_gates/<array_job>_<task>.json`` holding ``pass`` and the reasons, and exits
non-zero when anything failed (Slurm state FAILED, mail on FAIL).

Tasks (``jobs/<name>/gates.json``; array index = task index = runner task index of submission <name>):
  env            scripts/slurm/check_env.py (nvidia-smi, driver, sm_120, image sha, matmul, ZS vs A5000 refs)
  model:<m>      G-parity, G-determinism, eval-batch OOM probe, timing (this module, ``model``), then one
                 mini cell set through grid_job.sh -> runner.array -> train's executor (smoke schedule),
                 then ``verify`` (DONE, forecasts incl. sealed, ΔW for Part 2, adapters, heartbeat, events)
  data:<k>       data staging smoke: datasets through the node cache, ZS + 50 steps of DATA_MODEL full FT at
                 every budget the dataset runs (runner part + ``verify``)
  preempt        SIGTERM mid-cell (scontrol requeue of itself; simulated restart if requeue is refused),
                 finish after the requeue, compare with an uninterrupted run (``preempt-ref``, ``preempt-compare``)

Subcommands (all but ``plan`` run inside the image on the Denali node; ``plan`` runs on markov-2):
  plan            write jobs/<name>/{gates.json, submission.json, tasks.json, submit.txt}
  model           per-model gates -> part JSON
  verify          runner-part checks for one task -> part JSON
  preempt-ref     uninterrupted reference run of the preemption cell
  preempt-compare bit-identity of the interrupted and the uninterrupted roots -> part JSON
  finalize        merge part JSONs -> the task's result JSON, exit 1 unless every part passed

No test metric is computed or read anywhere: parity compares forecasts and validation losses; determinism
compares DONE output hashes and validation histories.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
import time
import traceback
from pathlib import Path

DENALI_MODELS = ("chronos3-25m", "chronos3-46m", "chronos3-156m", "timestral-5m", "timestral-28m",
                 "timestral-123m", "timestral-209m", "flowstate-r1.1", "moirai2-11m", "kairos-23m",
                 "tirex2-83m", "timesfm25-200m", "timesfm3-331m")
METHODS = ("head", "lora", "full")
GATE_DATASET = "ilinet"            # small, unseen entities (sealed forecasts), every budget, C 512
TIMING_DATASETS = {512: "m4_monthly", 2048: "electricity_h"}
PARITY_DATASETS = ("ilinet", "electricity_h")
PARITY_N = 256
DATA_MODEL = "moirai2-11m"         # Part 2 (ΔW at 4096/32768), fastest Denali model
PREEMPT_CELL = {"model": "moirai2-11m", "dataset": GATE_DATASET, "method": "full", "budget": 4096}
PREEMPT_STEPS = 600
SMOKE_STEPS = 50
DET_STEPS = 100
TIMING_STEPS, TIMING_WARMUP = 100, 5
PROBE_C, PROBE_H = 2048, 60        # worst shapes any dataset gives (largest C, largest H = 60, M6)
# Proposed thresholds (recorded in every result; the report shows the measured values next to them).
# fp32 GPU vs CPU: strict max over windows. Run precision (bf16) vs CPU fp32: 99th percentile over windows
# (bf16 rounding of a near-flat window makes the max fragile; the max is reported) and the validation loss.
PARITY_TOL = {"fp32_forecast_rel": 2e-3, "fp32_val_rel": 1e-3, "run_forecast_rel_p99": 5e-2, "run_val_rel": 2e-2}
# Per-run overhead in smoke runs: phase B measured 9.3-10.7 s of task time per run (smoke-c28*, k = 4, real
# runner); the cost model's RUN_OVERHEAD_S = 45 s is the grid's conservative value. Estimates here use 12 s.
SMOKE_RUN_OVERHEAD_S = 12.0
TIME_LIMIT_S = 2 * 3600
TASK_CAP_S = 0.7 * TIME_LIMIT_S


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps(obj, indent=1, default=str, allow_nan=True))
    os.replace(tmp, p)


# =========================================================================================== plan
def _mini_cells(model: str) -> list:
    from tsfm_adapt.contracts.runspec import CellSpec
    from tsfm_adapt.finetune import protocol as P
    from tsfm_adapt.runner.hfcache import PART2
    cells = [CellSpec(model, GATE_DATASET, "lora", 4096, P.cell_precision(model, "lora"))]
    if model in PART2:  # ΔW (full FT, Part 2, 4096) is staged and moved to results/deltaw
        cells.append(CellSpec(model, GATE_DATASET, "full", 4096, P.cell_precision(model, "full")))
    else:  # head-only adapter as well
        cells.append(CellSpec(model, GATE_DATASET, "head", 4096, P.cell_precision(model, "head")))
    return cells


def _smoke_cost(cells, ds, steps: int) -> float:
    """A5000 worst-case seconds of these cells at a ``steps`` cap (Pro 6000 is faster; conservative)."""
    from tsfm_adapt.contracts.runspec import PROTOCOL_ROWS
    from tsfm_adapt.runner import costmodel as cm
    t, seen = cm.TASK_OVERHEAD_S, set()
    for c in cells:
        d = ds[c.dataset]
        n = PROTOCOL_ROWS[c.budget]["runs_per_cell"]
        t += n * (cm.run_seconds(c.model, c.method, c.budget, d, worst=True, precision=c.precision, steps=steps)
                  - cm.RUN_OVERHEAD_S + SMOKE_RUN_OVERHEAD_S)
        if (c.model, c.dataset) not in seen:
            seen.add((c.model, c.dataset))
            t += cm.zs_seconds(c.model, d) - 2 * (cm.RUN_OVERHEAD_S - SMOKE_RUN_OVERHEAD_S)
    return t


def _gates_seconds(model: str) -> float:
    """A5000 estimate of the ``model`` subcommand: determinism 9 runs + timing 6 x 105 steps + probe + parity."""
    from tsfm_adapt.runner import costmodel as cm
    det = sum(3 * (DET_STEPS * cm.step_s(model, m, 512) + 30) for m in METHODS)
    tim = sum(TIMING_STEPS * 1.1 * cm.step_s(model, m, c) + 30 for m in METHODS for c in (512, 2048))
    return det + tim + 600 + 300  # probe, parity (CPU forward included), loads


def plan(a) -> int:
    from tsfm_adapt.contracts.runspec import CellSpec
    from tsfm_adapt.finetune import protocol as P
    from tsfm_adapt.runner import bundles as bd
    from tsfm_adapt.runner import costmodel as cm
    from tsfm_adapt.runner.submit import SBATCH_FLAGS, array_spec, command_line, hms
    from tsfm_adapt.settings import get_settings, load_settings
    s = get_settings()
    nas = s.nas
    rel_dir = nas.release(a.release)
    if not (rel_dir / "RELEASE.json").exists() and not a.allow_missing_release:
        raise SystemExit(f"no release {rel_dir} (scripts/slurm/release.sh)")
    image, sha = (a.image, bd.image_sha256(nas.envs, a.image)) if a.image else bd.current_image(nas.envs, "denali")
    dcsv = Path(a.datasets_csv) if a.datasets_csv else (rel_dir / "data" / "datasets.csv")
    ds = cm.load_datasets(dcsv)
    if a.datasets:  # tests only: restrict the data smoke
        ds = {d: ds[d] for d in set(a.datasets.split(",")) | {GATE_DATASET}}
    models = a.models.split(",") if a.models else list(DENALI_MODELS)

    gates, tasks = [], []

    def add(kind, arg, cells, est):
        i = len(gates)
        t = bd.Task(i, cells=list(cells))
        t.worst_s = t.expected_s = est
        tasks.append(t)
        gates.append({"task": i, "kind": kind, "arg": arg, "name": f"t{i:02d}-{kind}" + (f"-{arg}" if arg else ""),
                      "est_s_a5000": round(est)})

    add("env", "", [], 900.0)
    for m in models:
        cells = _mini_cells(m)
        add("model", m, cells, _gates_seconds(m) + _smoke_cost(cells, ds, SMOKE_STEPS))
    # data smoke: every dataset (dev + hold-out + synthetic/exploratory), full FT, every budget it runs
    order = sorted(ds, key=lambda d: -_smoke_cost(
        [CellSpec(DATA_MODEL, d, "full", b, P.cell_precision(DATA_MODEL, "full")) for b in ds[d].budgets], ds, SMOKE_STEPS))
    groups: list[list[str]] = []
    cost: list[float] = []
    for d in order:  # first-fit decreasing into <= TASK_CAP_S
        cd = _smoke_cost([CellSpec(DATA_MODEL, d, "full", b) for b in ds[d].budgets], ds, SMOKE_STEPS) - cm.TASK_OVERHEAD_S
        for gi, g in enumerate(groups):
            if cost[gi] + cd <= TASK_CAP_S:
                g.append(d)
                cost[gi] += cd
                break
        else:
            groups.append([d])
            cost.append(cm.TASK_OVERHEAD_S + cd)
    for gi, g in enumerate(groups):
        cells = [CellSpec(DATA_MODEL, d, "full", b, P.cell_precision(DATA_MODEL, "full")) for d in sorted(g)
                 for b in sorted(ds[d].budgets, key=lambda b: bd.BUDGET_PRIORITY[b])]
        add("data", str(gi), cells, cost[gi])
    pc = CellSpec(PREEMPT_CELL["model"], PREEMPT_CELL["dataset"], PREEMPT_CELL["method"], PREEMPT_CELL["budget"],
                  P.cell_precision(PREEMPT_CELL["model"], PREEMPT_CELL["method"]))
    add("preempt", "", [pc], 2.2 * _smoke_cost([pc], ds, PREEMPT_STEPS))
    over = [g for g in gates if g["est_s_a5000"] > TASK_CAP_S]
    if over:
        print(f"# WARNING: A5000 estimate above 0.7 x 2 h for {[g['name'] for g in over]} "
              "(the Pro 6000 should be faster; check the report)", file=sys.stderr)

    name = a.name
    usd = float(load_settings("denali").values.get("TSFM_USD_PER_GPU_H") or 0.62)
    d = bd.write_submission(nas.jobs, name, cluster="denali", tasks=tasks, release=a.release, image=image,
                            image_sha256=sha, time_limit_s=TIME_LIMIT_S, throttle=a.throttle, usd_per_gpu_h=usd,
                            note="Denali STEP 1 gates (runner part of each gates task)",
                            template="denali_gates.sbatch")
    _write(d / "gates.json", {"submission": name, "release": a.release, "image": image, "image_sha256": sha,
                              "created_utc": _now(), "tasks": gates, "gate_dataset": GATE_DATASET,
                              "data_model": DATA_MODEL, "preempt_cell": pc.to_dict(), "preempt_steps": PREEMPT_STEPS,
                              "smoke_steps": SMOKE_STEPS, "det_steps": DET_STEPS, "timing_steps": TIMING_STEPS,
                              "parity_tol": PARITY_TOL, "probe": {"C": PROBE_C, "H": PROBE_H}})
    # bash-readable copy for the dispatcher (no Python on the host): "<task> <kind> <arg> <name>"
    (d / "gates.tsv").write_text("".join(f"{g['task']}\t{g['kind']}\t{g['arg'] or '-'}\t{g['name']}\n" for g in gates))
    v = load_settings("denali").values
    env = ["TSFM_CLUSTER=denali", f"TSFM_SUBMISSION={name}", f"TSFM_RELEASE={a.release}",
           f"TSFM_RELEASE_DIR={rel_dir}", f"TSFM_IMAGE={image}", f"TSFM_IMAGE_SHA256={sha}", "TSFM_PACK=1"]
    args = ["sbatch", "--parsable", f"--job-name=tsfm-{name}", *SBATCH_FLAGS["denali"](v), f"--time={hms(TIME_LIMIT_S)}",
            f"--array={array_spec([g['task'] for g in gates], a.throttle)}", f"--output={d}/logs/%A_%a.out",
            "--open-mode=append", str(rel_dir / "scripts" / "slurm" / "denali_gates.sbatch")]
    line = command_line("denali", args, env, d / "jobids.txt")
    tot_h = sum(g["est_s_a5000"] for g in gates) / 3600
    worst_h = len(gates) * TIME_LIMIT_S / 3600
    text = (f"# {name}: {len(gates)} gate tasks (%{a.throttle} at once), release {a.release[:10]}, image {image};\n"
            f"# A5000-based estimate {tot_h:.1f} GPU-h (~${tot_h * usd:.0f}); hard ceiling {worst_h:.0f} GPU-h "
            f"(~${worst_h * usd:.0f}) if every task ran into its 2 h limit.\n{line}\n")
    (d / "submit.txt").write_text(text)
    print(text, end="")
    for g in gates:
        print(f"#   {g['name']:<28} est {g['est_s_a5000'] / 60:6.1f} min (A5000)")
    return 0


# ========================================================================================= model gates
def _settings():
    from tsfm_adapt.settings import get_settings
    return get_settings()


def _fd(ds: str, nas_root=None):
    from tsfm_adapt.contracts.tables import FrozenDataset
    return FrozenDataset.open(ds, nas_root=nas_root, verify=False)


def _load(model: str, device: str, fd):
    from tsfm_adapt.finetune.run import load, max_context
    a = load(model, device, fd, fd.C)
    return a, min(fd.C, max_context(a) or fd.C)


def _rel_errs(x, ref):
    """Per-window max|x - ref| / s_w (see ``_rel_err``)."""
    import numpy as np
    n = len(ref)
    d = np.abs(x - ref).reshape(n, -1)
    s = np.abs(ref).reshape(n, -1).max(1)
    s[~np.isfinite(s) | (s == 0)] = 1.0
    return d.max(1) / s


def _rounding_diag(model: str, gpu, cpu, ctx, H: int, bf16: bool, q_cpu, qrun) -> dict:
    """Parity diagnostic for adapters that round all-integer series (Chronos-3), reported beside the unchanged
    criterion (12-18, lead: no criterion swap): the run-precision p99 before rounding, and how many windows over
    the p99 tolerance miss only by whole-unit rounding flips (both forecasts integer, max |diff| == 1)."""
    import numpy as np
    from tsfm_adapt.finetune.runloop import predict
    tol = PARITY_TOL["run_forecast_rel_p99"]
    e = _rel_errs(qrun, q_cpu)
    miss = e > tol
    d = np.abs(qrun - q_cpu).reshape(len(e), -1)
    whole = (np.abs(qrun - np.round(qrun)) < 1e-4).reshape(len(e), -1).all(1) & \
            (np.abs(q_cpu - np.round(q_cpu)) < 1e-4).reshape(len(e), -1).all(1)
    flip = miss & whole & (np.abs(d.max(1) - 1.0) < 1e-4)
    c = np.nan_to_num(ctx)  # the adapter's rule: every observed context value is a whole number
    out = {"integer_windows": int((c == np.round(c)).all(1).sum()),
           "windows_over_tol": int(miss.sum()), "windows_over_tol_one_unit_flip": int(flip.sum())}
    if hasattr(gpu, "integer_rounding"):
        gpu.integer_rounding = cpu.integer_rounding = False
        try:
            pc, pr = predict(cpu, ctx, H, False, 16), predict(gpu, ctx, H, bf16, 16)
        finally:
            gpu.integer_rounding = cpu.integer_rounding = True
        out["run_forecast_rel_p99_prerounding"] = _rel_err(pr, pc, 0.99)
        out["run_forecast_rel_max_prerounding"] = _rel_err(pr, pc)
    return out


def _rel_err(x, ref, q: float | None = None) -> float:
    """Per window max|x - ref| / s_w, s_w = max|ref| of the window (the M10 forecast scale); max over windows
    (q None) or its q-quantile."""
    import numpy as np
    n = len(ref)
    d = np.abs(x - ref).reshape(n, -1)
    s = np.abs(ref).reshape(n, -1).max(1)
    s[~np.isfinite(s) | (s == 0)] = 1.0
    e = d.max(1) / s
    return float(np.nanmax(e) if q is None else np.nanquantile(e, q))


def gate_parity(model: str, device: str) -> dict:
    """G-parity on this GPU, v6 path: the executor's own loader + ``runloop.predict`` / ``val_loss`` on real
    validation windows, GPU vs the node's CPU (fp32). The CPU path equals the library path (C4, max diff 0),
    so GPU ~ CPU closes the chain library -> adapter -> Pro 6000. Validation only."""
    import numpy as np
    import torch
    from tsfm_adapt.finetune import protocol as P
    from tsfm_adapt.finetune.frozen_windows import WindowSource
    from tsfm_adapt.finetune.runloop import predict, setup_determinism, val_loss
    setup_determinism()
    rows, ok = [], True
    run_bf16 = P.cell_precision(model, "zs") == "bf16"
    for ds in PARITY_DATASETS:
        fd = _fd(ds)
        cpu, C = _load(model, "cpu", fd)
        gpu, _ = _load(model, device, fd)
        vdf = fd.val_windows("valsub").iloc[:PARITY_N]
        ctx, y = WindowSource(fd, C).frame(vdf)
        with torch.no_grad():
            q_cpu = predict(cpu, ctx, fd.H, False, 16)
            q32 = predict(gpu, ctx, fd.H, False, 16)
            qrun = predict(gpu, ctx, fd.H, run_bf16, 16)
            v_cpu = val_loss(cpu, ctx, y, False, 16)
            v32 = val_loss(gpu, ctx, y, False, 16)
            vrun = val_loss(gpu, ctx, y, run_bf16, 16)
        r = {"dataset": ds, "C": C, "H": fd.H, "n": len(ctx), "run_precision": "bf16" if run_bf16 else "fp32",
             "finite": bool(np.isfinite(q32).all() and np.isfinite(qrun).all()),
             "fp32_forecast_rel": _rel_err(q32, q_cpu), "run_forecast_rel_max": _rel_err(qrun, q_cpu),
             "run_forecast_rel_p99": _rel_err(qrun, q_cpu, 0.99),
             "fp32_val_rel": abs(v32 - v_cpu) / max(abs(v_cpu), 1e-12),
             "run_val_rel": abs(vrun - v_cpu) / max(abs(v_cpu), 1e-12), "val_cpu": v_cpu, "val_gpu_run": vrun}
        r["pass"] = r["finite"] and all(r[k] <= PARITY_TOL[k] for k in PARITY_TOL)
        r["diagnostic"] = _rounding_diag(model, gpu, cpu, ctx, fd.H, run_bf16, q_cpu, qrun)  # beside, not in, pass
        ok &= r["pass"]
        rows.append(r)
        del cpu, gpu
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return {"pass": ok, "rows": rows, "tolerance": PARITY_TOL}


def gate_determinism(model: str, device: str, work: Path, steps: int = DET_STEPS) -> dict:
    """G-determinism, v6 path (protocol/gates_v6.determinism): seed-0 run twice + seed-1, budget 512."""
    from tsfm_adapt.protocol.gates_v6 import determinism
    s = _settings()
    base = {"device": device, "nas_root": s.nas.root, "datasets_csv": s.repo / "data" / "datasets.csv",
            "cluster": s.cluster}
    rows = []
    for m in METHODS:
        try:
            rows.append(determinism(model, m, GATE_DATASET, base, work / "det", steps))
        except Exception as e:  # noqa: BLE001
            rows.append({"model": model, "method": m, "pass": False, "error": f"{type(e).__name__}: {e}"[:500]})
    return {"pass": all(r.get("pass") for r in rows), "rows": rows,
            "known_exception": "Chronos-2 full/LoRA (not on Denali)"}


def gate_probe(model: str) -> dict:
    """Eval-batch OOM probe at the worst shapes (C 2048 or the model's max, H 60), bf16 and fp32, one
    process per GPU (k = 1), full-FT training state resident (scripts/slurm/eval_batch_probe.py)."""
    s = _settings()
    sys.path.insert(0, str(s.repo / "scripts" / "slurm"))
    import eval_batch_probe as ebp
    import torch
    ebp.C, ebp.H = PROBE_C, PROBE_H
    rows = []
    for fp32 in (False, True):
        t0 = time.time()
        try:
            r = ebp.probe_model(model, fp32, 1.0)
        except Exception as e:  # noqa: BLE001
            r = {"model": model, "precision": "fp32" if fp32 else "bf16", "error": repr(e)[:500]}
        r["wall_s"] = round(time.time() - t0, 1)
        rows.append(r)
        torch.cuda.empty_cache()
    maxok = [r.get("max_ok") for r in rows]
    proposed = 32 if model == "flowstate-r1.1" else (ebp.freeze(min(maxok)) if all(maxok) else None)
    ok = all(r.get("train_ok") for r in rows) and proposed is not None
    return {"pass": ok, "rows": rows, "C": PROBE_C, "H": PROBE_H, "proposed_eval_batch": proposed,
            "rule": "half the largest passing power of two at fp32/bf16 (min), in [32, 1024]; FlowState 32",
            "gpu": torch.cuda.get_device_name(0), "gpu_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9}


def _windows(fd, C, n: int, seed: int = 0):
    from tsfm_adapt.finetune.frozen_windows import WindowSource
    import numpy as np
    ids = fd.train_ids(0, max(b for b in fd.budgets))
    ids = np.random.default_rng(seed).choice(ids, size=n, replace=len(ids) < n)
    s, t = fd.pool_windows(np.sort(ids))
    return WindowSource(fd, C).batch(s, t)


def _empty_cache() -> str:
    """torch.cuda.empty_cache(); '' or the error it raised (a sticky CUDA error from an earlier kernel surfaces
    here: 214270_1-3 lost the timing rows and the first error this way). TSFM_GATES_EMPTY_CACHE (diagnostic):
    'off' = gc.collect() only, 'sync' = synchronize first; default 'on'."""
    import gc
    import torch
    mode = os.environ.get("TSFM_GATES_EMPTY_CACHE", "on")
    try:
        gc.collect()
        if mode == "sync":
            torch.cuda.synchronize()
        if mode != "off":
            torch.cuda.empty_cache()
        return ""
    except Exception as e:  # noqa: BLE001
        return f"empty_cache: {type(e).__name__}: {e}"[:500]


def gate_timing(model: str, device: str, eval_batch: int | None) -> dict:
    """~100 real training steps per method at C 512 and C 2048 (real windows, batch 32, the method's
    precision, AdamW, clip 1.0): s/step (median, p90), peak memory. Plus inference s/window at
    C {512, 2048} x H {12, 60} with the proposed eval batch (rows in the format of inference_a5000.jsonl)."""
    import numpy as np
    import torch
    from tsfm_adapt.contracts.runspec import BATCH_SIZE
    from tsfm_adapt.finetune import protocol as P
    from tsfm_adapt.finetune.loop import scaled_pinball
    from tsfm_adapt.finetune.methods import apply_method
    from tsfm_adapt.finetune.runloop import setup_determinism
    setup_determinism()
    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    steps = int(os.environ.get("TSFM_GATES_TIMING_STEPS", TIMING_STEPS))
    rows, inf, ok = [], [], True
    n = (steps + TIMING_WARMUP) * BATCH_SIZE
    only_c = {int(c) for c in os.environ.get("TSFM_GATES_TIMING_C", "").split(",") if c}  # diagnostic filter
    seq = [(m, int(c)) for m, c in (x.split("@") for x in os.environ.get("TSFM_GATES_TIMING_SEQ", "").split(",") if x)]
    plan = seq or [(m, C) for C in TIMING_DATASETS for m in METHODS if not only_c or C in only_c]
    for meth, C in plan:
        ds = TIMING_DATASETS[C]
        fd = _fd(ds)
        if True:
            prec = P.cell_precision(model, meth)
            r = {"model": model, "method": meth, "C_nominal": C, "dataset": ds, "precision": prec}
            print(f"[timing-row] start {meth}@{C}", file=sys.stderr, flush=True)
            try:
                torch.manual_seed(0)
                ad, Cu = _load(model, device, fd)
                apply_method(ad, meth, P.LORA_RANK)
                ad.module.train()
                params = [p for p in ad.module.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(params, lr=P.lr_for(model, meth, "m1"), weight_decay=P.WEIGHT_DECAY)
                levels = torch.tensor(ad.quantile_levels, device=device)
                ctx, y = _windows(fd, Cu, n)
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                times = []
                for i in range(steps + TIMING_WARMUP):
                    c = torch.from_numpy(ctx[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]).to(device)
                    t = torch.from_numpy(y[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]).to(device)
                    sync()
                    t0 = time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device, torch.bfloat16, enabled=prec == "bf16" and cuda):
                        q = ad.forward_train(c, t, fd.H)
                    loss = scaled_pinball(q, t, c, levels)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, P.GRAD_CLIP)
                    opt.step()
                    sync()
                    if i >= TIMING_WARMUP:
                        times.append(time.perf_counter() - t0)
                r.update(C_used=Cu, H=fd.H, steps=len(times), s_step_median=float(np.median(times)),
                         s_step_p90=float(np.quantile(times, 0.9)), s_step_mean=float(np.mean(times)),
                         peak_gb=torch.cuda.max_memory_allocated() / 1e9 if cuda else None, last_loss=float(loss))
                if not math.isfinite(r["last_loss"]):
                    r["warning"] = "non-finite loss in timing (not a gate failure by itself)"
                del ad, opt, params
            except Exception as e:  # noqa: BLE001
                import traceback
                r["error"] = f"{type(e).__name__}: {e}"[:500]
                r["traceback"] = traceback.format_exc()[-3000:]
                ok = False
            rows.append(r)
            if cuda and (err := _empty_cache()):  # a sticky CUDA error poisons the process: keep the rows so far
                r.setdefault("error", err)
                return {"pass": False, "train": rows, "inference": inf, "steps": steps, "warmup": TIMING_WARMUP,
                        "aborted": f"CUDA context unusable after {model} {meth} C{C} (first error kept in its row)"}
    eb = eval_batch or P.eval_batch(model, 2048)
    for C in (512, 2048):
        if (only_c and C not in only_c) or seq:
            continue
        fd = _fd(TIMING_DATASETS[C])
        try:
            ad, Cu = _load(model, device, fd)
            ad.module.eval()
            bf16 = P.cell_precision(model, "zs") == "bf16"
            nwin = 2048 if cuda else 2 * eb
            for H in (12, 60):
                print(f"[timing-row] start inf@{C} H{H}", file=sys.stderr, flush=True)
                x = torch.randn(nwin, Cu).cumsum(1)
                with torch.no_grad(), torch.autocast(device, torch.bfloat16, enabled=bf16 and cuda):
                    ad.forward(x[:eb].to(device), H).float().cpu()  # warm-up
                    sync()
                    t0 = time.perf_counter()
                    for i in range(0, len(x), eb):
                        ad.forward(x[i:i + eb].to(device), H).float().cpu()
                    sync()
                inf.append({"model": model, "as": model, "C": C, "H": H, "batch": eb, "bf16": bf16,
                            "gpu": torch.cuda.get_device_name(0) if cuda else "cpu", "n": len(x),
                            "s_per_window": (time.perf_counter() - t0) / len(x),
                            "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None})
            del ad
        except Exception as e:  # noqa: BLE001
            inf.append({"model": model, "C": C, "error": f"{type(e).__name__}: {e}"[:500],
                        "traceback": traceback.format_exc()[-3000:]})
            ok = False
        if cuda and (err := _empty_cache()):
            inf.append({"model": model, "C": C, "error": err})
            return {"pass": False, "train": rows, "inference": inf, "steps": steps, "warmup": TIMING_WARMUP,
                    "aborted": f"CUDA context unusable after inference C{C}"}
    return {"pass": ok, "train": rows, "inference": inf, "steps": steps, "warmup": TIMING_WARMUP}


VARIANTS = ("base", "fp32", "plain_only", "ups_only", "ups_dup", "efficient_attn", "eval_nograd",
            "seq_empty", "seq_noempty", "seq_sync_empty", "t2048_only", "seq_lt", "seq_norr", "t2048_lt",
            "b_head", "b_lora", "b_full", "b_head2")
SEQ_MODES = {"seq_empty": "on", "seq_noempty": "off", "seq_sync_empty": "sync", "t2048_only": "on",
             "seq_lt": "on", "seq_norr": "on", "t2048_lt": "on", "b_head": "on", "b_lora": "on", "b_full": "on",
             "b_head2": "on"}
# replay settings per variant: timing C values, BLAS backend, bf16 reduced-precision reduction
SEQ_OPTS = {"t2048_only": {"C": "2048"}, "seq_lt": {"blas": "cublaslt"}, "seq_norr": {"bf16_rr": False},
            "t2048_lt": {"C": "2048", "blas": "cublaslt"},
            # bisect (214414: C 2048 alone passes, after the C 512 rows it faults): which earlier row leaves the state
            "b_head": {"seq": "head@512,head@2048"}, "b_lora": {"seq": "lora@512,head@2048"},
            "b_full": {"seq": "full@512,head@2048"}, "b_head2": {"seq": "head@2048,head@2048"}}


def variant_run(model: str, variant: str, device: str, steps: int = 3) -> dict:
    """One training-step pattern of the timing gate's failing case (head, C 2048, electricity_h, batch 32, bf16)
    with one thing changed; run in its own process (a sticky CUDA error ends the process, not the experiment).
    Batches are split into rows that the model upsamples (stripped length <= 1024) and plain rows, as the
    Chronos-3 adapter does."""
    if variant in SEQ_MODES:  # the timing gate's own sequence (C 512 head/LoRA/full, then C 2048) in this process
        import torch
        o = SEQ_OPTS.get(variant, {})
        os.environ["TSFM_GATES_EMPTY_CACHE"] = SEQ_MODES[variant]
        os.environ.setdefault("TSFM_GATES_TIMING_STEPS", "5")
        if "C" in o:
            os.environ["TSFM_GATES_TIMING_C"] = o["C"]
        if "seq" in o:
            os.environ["TSFM_GATES_TIMING_SEQ"] = o["seq"]
        if "blas" in o:
            torch.backends.cuda.preferred_blas_library(o["blas"])
        if "bf16_rr" in o:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = o["bf16_rr"]
        r = gate_timing(model, device, None)
        bad = next((x for x in r["train"] + r["inference"] if x.get("error")), {})
        return {"variant": variant, "pass": r["pass"], "error": bad.get("error"), "aborted": r.get("aborted"),
                "failed_row": f"{bad.get('method', 'inf')}@{bad.get('C_nominal', bad.get('C'))}" if bad else None,
                "traceback": bad.get("traceback"),
                "rows": [f"{x.get('method', 'inf')}@{x.get('C_nominal', x.get('C'))}" for x in r["train"] + r["inference"]]}
    import torch
    from tsfm_adapt.contracts.runspec import BATCH_SIZE
    from tsfm_adapt.finetune import protocol as P
    from tsfm_adapt.finetune.loop import scaled_pinball
    from tsfm_adapt.finetune.methods import apply_method
    from tsfm_adapt.finetune.runloop import setup_determinism
    setup_determinism()
    fd = _fd(TIMING_DATASETS[2048])
    ad, Cu = _load(model, device, fd)
    apply_method(ad, "head", P.LORA_RANK)
    ad.module.train(variant != "eval_nograd")
    if variant == "efficient_attn" and hasattr(ad, "_forward"):
        ad.forward = ad._forward  # skip the adapter's sdpa_kernel([MATH]) in train mode
    ctx, y = _windows(fd, Cu, steps * BATCH_SIZE)
    c_all, y_all = torch.from_numpy(ctx), torch.from_numpy(y)
    obs = torch.isfinite(c_all)
    length = torch.where(obs.any(-1), c_all.shape[-1] - obs.int().argmax(-1), 0)
    params = [p for p in ad.module.parameters() if p.requires_grad]
    levels = torch.tensor(ad.quantile_levels, device=device)
    out = {"variant": variant, "steps": 0, "rows": []}
    for i in range(steps):
        b = slice(i * BATCH_SIZE, (i + 1) * BATCH_SIZE)
        c, t, ups = c_all[b], y_all[b], length[b] <= 1024
        if variant == "plain_only":
            c, t = c[~ups], t[~ups]
        elif variant in ("ups_only", "ups_dup"):
            c, t = c[ups], t[ups]
            if variant == "ups_dup":
                c, t = c.repeat(2, 1), t.repeat(2, 1)
        out["rows"].append(len(c))
        if not len(c):
            continue
        c, t = c.to(device), t.to(device)
        with torch.autocast(device, torch.bfloat16, enabled=variant != "fp32" and device == "cuda"), \
                torch.set_grad_enabled(variant != "eval_nograd"):
            q = ad.forward_train(c, t, fd.H) if variant != "eval_nograd" else ad.forward(c, fd.H)
            loss = scaled_pinball(q.float(), t, c, levels)
        if variant != "eval_nograd":
            loss.backward()
            for p_ in params:
                p_.grad = None
        if device == "cuda":
            torch.cuda.synchronize()
        out["steps"] += 1
    out["pass"] = True
    return out


def gate_variants(model: str, device: str, work: Path) -> dict:
    """Diagnostic (opt-in part ``variants``): which change makes the failing case run. Not a gate: pass = ran."""
    import subprocess
    rows = []
    sel = [v for v in os.environ.get("TSFM_GATES_VARIANTS", "").split(",") if v] or list(VARIANTS)
    for v in sel:
        t0 = time.time()
        p = subprocess.run([sys.executable, "-m", "tsfm_adapt.runner.denali_gates", "variant", "--model", model,
                            "--variant", v, "--device", device], capture_output=True, text=True, timeout=1800)
        last = (p.stdout.strip().splitlines() or [""])[-1]
        log = Path(work) / f"variant-{v}.stderr"
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(p.stderr or "")
        except OSError:
            log = None
        try:
            r = json.loads(last)
        except ValueError:  # crashed (e.g. SIGABRT): keep the start of stderr too, where the reason is
            err = p.stderr or p.stdout or ""
            r = {"variant": v, "pass": False, "error": err[-1500:], "stderr_head": err[:6000],
                 "progress": [ln for ln in err.splitlines() if ln.startswith("[timing-row]")][-12:]}
            print(f"[variant {v}] crashed rc={p.returncode}; stderr head:\n{err[:6000]}", file=sys.stderr, flush=True)
        r["stderr_file"] = str(log) if log else None
        r.update(rc=p.returncode, wall_s=round(time.time() - t0, 1))
        rows.append(r)
        print(json.dumps({"variant": v, "pass": r.get("pass"), "rc": p.returncode}), flush=True)
    return {"pass": True, "rows": rows, "variants_ok": [r["variant"] for r in rows if r.get("pass")]}


def variant_cmd(a) -> int:
    try:
        r = variant_run(a.model, a.variant, a.device)
    except Exception as e:  # noqa: BLE001
        r = {"variant": a.variant, "pass": False, "error": f"{type(e).__name__}: {e}"[:800],
             "traceback": traceback.format_exc()[-2500:]}
    print(json.dumps(r), flush=True)
    return 0 if r["pass"] else 1


def _gpu_util_sampler(stop, out: list, period: float = 0.5) -> None:
    """nvidia-smi utilization.gpu (%) of this job's GPU every ``period`` s until ``stop`` is set."""
    import subprocess
    while not stop.wait(period):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5)
            out.append(r.stdout.strip().splitlines()[0])
        except Exception:  # noqa: BLE001
            return


def _devices(ad) -> dict:
    """Where the adapter's tensors live: parameters, buffers, and plain tensor attributes of submodules (which
    .to(device) does not move)."""
    import torch
    stray = {}
    for name, mod in ad.module.named_modules():
        for k, v in vars(mod).items():
            if isinstance(v, torch.Tensor) and not k.startswith("_"):
                stray[f"{name}.{k}" if name else k] = str(v.device)
    return {"adapter_device": str(ad.device),
            "param_devices": sorted({str(p.device) for p in ad.module.parameters()}),
            "buffer_devices": sorted({str(b.device) for b in ad.module.buffers()}),
            "stray_tensor_attrs": stray}


def _sysinfo() -> dict:
    """Node load, CPUs this process may use, and the job cgroup's memory use/limit and major faults."""
    import torch
    out = {"loadavg": os.getloadavg(), "cpus": len(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads(),
           "torch_interop_threads": torch.get_num_interop_threads(), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
           "SLURM_CPUS_PER_TASK": os.environ.get("SLURM_CPUS_PER_TASK"), "threads_in_process": len(os.listdir("/proc/self/task"))}
    cg = Path("/sys/fs/cgroup")
    try:
        rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
        d = cg / rel
        for f in ("memory.current", "memory.max", "memory.swap.current", "cpu.max", "cpuset.cpus.effective"):
            if (d / f).exists():
                out[f] = (d / f).read_text().strip()
        if (d / "memory.stat").exists():
            st = dict(l.split() for l in (d / "memory.stat").read_text().splitlines())
            out.update({k: st.get(k) for k in ("anon", "file", "pgmajfault", "workingset_refault_file")})
        if (d / "cpu.stat").exists():  # CFS throttling (lead 12-18: quota vs threads)
            cs = dict(l.split() for l in (d / "cpu.stat").read_text().splitlines())
            out.update({f"cpu_{k}": cs.get(k) for k in ("usage_usec", "nr_periods", "nr_throttled", "throttled_usec")})
    except Exception as e:  # noqa: BLE001
        out["cgroup_error"] = repr(e)
    return out


def _alloc_timing(reps: int = 10) -> dict:
    """ms and minor page faults per np.full of 31 / 32 / 64 MiB (fresh kernel pages above glibc's threshold)."""
    import resource
    import numpy as np
    out = {}
    for mib in (31, 32, 64):
        n = mib * (1 << 20) // 4
        f0, t0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt, time.perf_counter()
        for _ in range(reps):
            a = np.full(n, np.nan, np.float32)
            del a
        out[f"{mib}MiB"] = {"ms": round((time.perf_counter() - t0) / reps * 1e3, 2),
                            "minflt": (resource.getrusage(resource.RUSAGE_SELF).ru_minflt - f0) // reps}
    return out


def _thp_info() -> dict:
    out = {}
    for f in ("enabled", "defrag", "khugepaged/defrag"):
        try:
            out[f] = Path(f"/sys/kernel/mm/transparent_hugepage/{f}").read_text().strip()
        except OSError as e:
            out[f] = repr(e)
    try:
        out["buddyinfo"] = Path("/proc/buddyinfo").read_text().strip().splitlines()[:8]
    except OSError:
        pass
    return out


def _vmstat() -> dict:
    keep = ("compact_stall", "compact_fail", "compact_success", "thp_fault_alloc", "thp_fault_fallback",
            "pgmajfault", "pgfault", "allocstall_normal", "allocstall_movable", "numa_hint_faults")
    try:
        return {k: int(v) for k, v in (l.split() for l in Path("/proc/vmstat").read_text().splitlines()) if k in keep}
    except OSError:
        return {}


def _pool_child(ds: str, root: Path, C: int, env: dict, n: int = 16384) -> dict:
    """Window assembly (in-RAM values, first n zs_l1 ids) in a fresh interpreter with extra env (glibc malloc
    settings are read at process start)."""
    import subprocess
    code = (
        "import json,resource,sys,time\n"
        "import numpy as np\n"
        "from pathlib import Path\n"
        "from tsfm_adapt.contracts.tables import FrozenDataset\n"
        "from tsfm_adapt.finetune.frozen_windows import WindowSource\n"
        f"fd=FrozenDataset.open({ds!r}, nas_root=Path({str(root)!r}), verify=False)\n"
        f"src=WindowSource(fd,{int(C)}); src.values=np.load(fd.processed/'values.npy')\n"
        f"ids=fd.zs_l1_ids()[:{int(n)}]\n"
        "f0=resource.getrusage(resource.RUSAGE_SELF).ru_minflt; t0=time.perf_counter()\n"
        "for i in range(0,len(ids),4096): src.pool(ids[i:i+4096])\n"
        "r={'ms_per_win': round((time.perf_counter()-t0)/len(ids)*1e3,4),"
        " 'minflt_per_win': round((resource.getrusage(resource.RUSAGE_SELF).ru_minflt-f0)/len(ids),2)}\n"
        "t0=time.perf_counter()\n"
        "for _ in range(5): a=np.full(8<<20,np.nan,np.float32); del a\n"
        "r['alloc32MiB_ms']=round((time.perf_counter()-t0)/5*1e3,2)\n"
        "print(json.dumps(r))\n")
    try:
        p = subprocess.run([sys.executable, "-c", code], env={**os.environ, **env}, capture_output=True, text=True,
                           timeout=1200)
        return json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {"rc": p.returncode,
                                                                                         "stderr": p.stderr[-800:]}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def _fstype(p: Path) -> str:
    import subprocess
    try:
        return subprocess.run(["stat", "-f", "-c", "%T", str(p)], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"? {e}"


def gate_l1probe(model: str, device: str, work: Path) -> dict:
    """Diagnostic (12-18: moirai2-11m zs_l1 took 12-19 ms/window on Denali vs ~0.4 ms in the cost model): the
    zs_l1 path of run.py phase by phase on the first TSFM_GATES_L1_N (8192) ids of zs_l1_ids, for the datasets in
    TSFM_GATES_L1_DATASETS (boom): window assembly from a node-local copy (as the runner reads) and from the NAS,
    predict (H2D, forward, D2H) with GPU utilization sampled, a profiler table of one batch, tensor devices.
    Timings only: no forecasts or metrics are kept."""
    import shutil
    import threading
    import numpy as np
    import torch
    from tsfm_adapt.finetune import protocol as P
    from tsfm_adapt.finetune.frozen_windows import WindowSource
    from tsfm_adapt.finetune.run import load, max_context
    from tsfm_adapt.finetune.runloop import predict
    n = int(os.environ.get("TSFM_GATES_L1_N", "8192"))
    out = {"pass": True, "datasets": {}}
    for ds in os.environ.get("TSFM_GATES_L1_DATASETS", "boom").split(","):
        r = out["datasets"][ds] = {}
        nas = _settings().nas.root
        local = work / "l1data"
        for area in ("processed", "frozen"):
            t0 = time.perf_counter()
            shutil.copytree(nas / "data" / area / ds, local / "data" / area / ds, dirs_exist_ok=True)
            r[f"copy_{area}_s"] = round(time.perf_counter() - t0, 2)
        fd_nas, fd = _fd(ds), _fd(ds, nas_root=local)
        t0 = time.perf_counter()
        a = load(model, device, fd, fd.C)
        sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
        sync()
        r["load_s"] = round(time.perf_counter() - t0, 2)
        r.update(_devices(a))
        C = min(fd.C, max_context(a) or fd.C)
        eb = P.eval_batch(model, C)
        bf16 = P.cell_precision(model, "zs") == "bf16"
        ids = fd.zs_l1_ids()
        r.update(C=C, H=fd.H, eval_batch=eb, bf16=bf16, n_l1_total=int(len(ids)), n=min(n, len(ids)))
        ids = ids[:n]
        # 214593: pool 5-6 ms/window on Denali vs 0.01 on markov-2. Cold vs warm page cache vs RAM, and where
        # the files live (fs type), separate I/O from CPU.
        r["sys_start"] = _sysinfo()
        r["fs"] = {k: _fstype(v) for k, v in (("work", work), ("nas", nas),
                                              ("cache_root", Path(os.environ.get("CACHE_ROOT", "/nonexistent"))),
                                              ("local_scratch", Path(os.environ.get("LOCAL_SCRATCH", "/nonexistent"))))}
        r["nvidia_smi"] = shutil.which("nvidia-smi")
        for tag, f in (("local", fd), ("local_warm", fd), ("nas", fd_nas), ("nas_warm", fd_nas)):
            src = WindowSource(f, C)
            t0 = time.perf_counter()
            for i in range(0, len(ids), 4096):
                c, _ = src.pool(ids[i: i + 4096])
            r[f"pool_{tag}_ms_per_win"] = round((time.perf_counter() - t0) / len(ids) * 1e3, 4)
        src = WindowSource(fd, C)
        t0 = time.perf_counter()
        src.values = np.array(src.values)  # whole series values in RAM
        r["values_to_ram_s"] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        for i in range(0, len(ids), 4096):
            c, _ = src.pool(ids[i: i + 4096])
        r["pool_ram_ms_per_win"] = round((time.perf_counter() - t0) / len(ids) * 1e3, 4)
        t0 = time.perf_counter()
        s_idx, t_idx = fd.pool_windows(ids)
        r["pool_windows_ids_ms_per_win"] = round((time.perf_counter() - t0) / len(ids) * 1e3, 4)
        # 214605: np.array(memmap) on ZFS took 63-69 s for 0.4-0.5 GB, and boom pool stayed ~1 ms/window from RAM.
        # The proposed fix reads the file sequentially (np.load, no mmap); time it, then the full zs_l1 id set
        # from that array twice (noise), with the job's memory pressure and node load around it.
        r["sys_before"] = _sysinfo()
        for tag, root in (("local", local), ("nas", nas)):
            t0 = time.perf_counter()
            v = np.load(root / "data" / "processed" / ds / "values.npy")
            r[f"np_load_{tag}_s"] = round(time.perf_counter() - t0, 2)
        r["values_gb"] = round(v.nbytes / 1e9, 3)
        src = WindowSource(fd, C)
        src.values = v
        all_ids = fd.zs_l1_ids()
        for rep in (1, 2):
            t0 = time.perf_counter()
            for i in range(0, len(all_ids), 4096):
                c, _ = src.pool(all_ids[i: i + 4096])
            r[f"pool_npload_full_rep{rep}_ms_per_win"] = round((time.perf_counter() - t0) / len(all_ids) * 1e3, 4)
        r["sys_after"] = _sysinfo()
        del v, src
        # 214613: np.load is fast (0.65 s) yet boom pool stays ~1 ms/window from RAM while freshretailnet (C 512)
        # is 0.0015. A 4096 x 2048 float32 chunk is exactly 32 MiB, glibc's largest mmap threshold: every chunk
        # gets fresh pages from the kernel. Time page-faulting allocations below/above it, and pool in a child
        # process with glibc told to keep reusing heap memory.
        r["alloc"] = _alloc_timing()
        # 214693: 32 MiB np.full = 4.9 s (8196 faults, ~0.6 ms each) on denali-1; heap reuse only halved pool time.
        # numpy madvise(MADV_HUGEPAGE)s large arrays; with THP defrag on madvise a fault on a fragmented node can
        # stall in direct compaction. Variants per child process, with THP settings and compaction counters.
        r["thp"] = _thp_info()
        keep = {"MALLOC_MMAP_THRESHOLD_": str(1 << 30), "MALLOC_TRIM_THRESHOLD_": str(1 << 30)}
        nohuge = {"NUMPY_MADVISE_HUGEPAGE": "0"}
        r["pool_child"] = {}
        for k, env in (("default", {}), ("numpy_nohuge", nohuge), ("malloc_keep", keep),
                       ("nohuge_keep", {**nohuge, **keep})):
            v0 = _vmstat()
            r["pool_child"][k] = _pool_child(ds, local, C, env)
            v1 = _vmstat()
            r["pool_child"][k]["vmstat_delta"] = {x: v1.get(x, 0) - v0.get(x, 0) for x in v1}
        src = WindowSource(fd, C)
        c, _ = src.pool(ids[:4096])
        predict(a, c[:eb], fd.H, bf16, eb)  # warm-up
        sync()
        util, stop = [], threading.Event()
        th = threading.Thread(target=_gpu_util_sampler, args=(stop, util), daemon=True)
        th.start()
        t0 = time.perf_counter()
        predict(a, c, fd.H, bf16, eb)
        sync()
        r["predict_ms_per_win"] = round((time.perf_counter() - t0) / len(c) * 1e3, 4)
        stop.set()
        th.join(2)
        r["gpu_util_samples"] = util[:60]
        # forward only on device-resident input (no H2D/D2H), and the per-op split of one batch
        x = torch.from_numpy(c[:eb]).to(a.device)
        a.module.eval()
        with torch.no_grad(), torch.autocast(a.device.type, torch.bfloat16, enabled=bf16):
            sync()
            t0 = time.perf_counter()
            for _ in range(5):
                a.forward(x, fd.H)
            sync()
            r["forward_only_ms_per_win"] = round((time.perf_counter() - t0) / (5 * len(x)) * 1e3, 4)
            acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if device == "cuda" else [])
            with torch.profiler.profile(activities=acts) as prof:
                a.forward(x, fd.H)
                sync()
        ka = prof.key_averages()
        r["profile_self_cpu_ms"] = round(sum(e.self_cpu_time_total for e in ka) / 1e3, 2)
        r["profile_self_device_ms"] = round(sum(getattr(e, "self_device_time_total", 0) or 0 for e in ka) / 1e3, 2)
        r["profile_top_cpu"] = [(e.key, round(e.self_cpu_time_total / 1e3, 2), e.count)
                                for e in sorted(ka, key=lambda e: -e.self_cpu_time_total)[:12]]
        r["profile_top_device"] = [(e.key, round((getattr(e, "self_device_time_total", 0) or 0) / 1e3, 2), e.count)
                                   for e in sorted(ka, key=lambda e: -(getattr(e, "self_device_time_total", 0) or 0))[:8]]
        r["profile_cpu_ops_on_cpu_device"] = sum(1 for e in ka if "cpu" in str(getattr(e, "device_type", "")).lower()
                                                 and e.key.startswith("aten::") and e.self_cpu_time_total > 1000)
        del a, x
        if device == "cuda":
            torch.cuda.empty_cache()
        shutil.rmtree(local / "data", ignore_errors=True)
    return out


def model_cmd(a) -> int:
    import torch
    res = {"model": a.model, "utc_start": _now(), "host": os.uname().nodename, "parts": {}}
    device = "cuda"
    if not torch.cuda.is_available():
        if not a.allow_cpu:
            res["parts"]["cuda"] = {"pass": False, "error": "CUDA not available"}
            _write(a.out, res)
            return 1
        device = "cpu"
    res["gpu"] = torch.cuda.get_device_name(0) if device == "cuda" else "cpu (test mode)"
    if device == "cpu":
        a.parts = ",".join(p for p in a.parts.split(",") if p != "probe")  # the probe needs a GPU
    work = Path(a.work)
    parts = a.parts.split(",")
    funcs = {"parity": lambda: gate_parity(a.model, device),
             "determinism": lambda: gate_determinism(a.model, device, work, a.det_steps),
             "probe": lambda: gate_probe(a.model),
             "timing": lambda: gate_timing(a.model, device, (res["parts"].get("probe") or {}).get("proposed_eval_batch")),
             "variants": lambda: gate_variants(a.model, device, work),
             "l1probe": lambda: gate_l1probe(a.model, device, work)}
    for p in ("probe", "parity", "determinism", "timing", "variants", "l1probe"):  # probe first: timing uses its batch
        if p not in parts:
            continue
        t0 = time.time()
        try:
            r = funcs[p]()
        except Exception as e:  # noqa: BLE001
            r = {"pass": False, "error": f"{type(e).__name__}: {e}"[:800], "traceback": traceback.format_exc()[-3000:]}
        r["wall_s"] = round(time.time() - t0, 1)
        res["parts"][p] = r
        print(json.dumps({"part": p, "pass": r.get("pass"), "wall_s": r["wall_s"]}), flush=True)
        _write(a.out, res)
    res["utc_end"] = _now()
    res["pass"] = all(v.get("pass") for v in res["parts"].values())
    _write(a.out, res)
    return 0 if res["pass"] else 1


# ============================================================================================ verify
def verify_cmd(a) -> int:
    """Runner part of one gates task: every run of every cell final with a DONE under the smoke root,
    contract check (CONTRACTS §4, §4a, §5) restricted to these runs, sealed forecasts present where the
    dataset has sealed groups, ΔW (Part 2 full 4096/32768 dev) and adapters (head/LoRA) published for the
    selected LR, start + end(completed) events and a heartbeat for this job key."""
    from tsfm_adapt.contracts import outputs as out
    from tsfm_adapt.contracts import sidecar as sc
    from tsfm_adapt.contracts import status as st
    from tsfm_adapt.contracts.runspec import CellSpec
    from tsfm_adapt.finetune.check_outputs import check_root
    from tsfm_adapt.runner.bundles import read_submission
    s = _settings()
    root = Path(a.smoke_root)
    results = root / "results"
    _, tasks = read_submission(s.nas.jobs, a.submission)
    cells = [CellSpec.from_dict(c) for c in tasks[a.task]["cells"]]
    issues, counts = [], {"runs": 0, "ok": 0, "diverged": 0, "sealed_files": 0, "deltaw": 0, "adapters": 0}
    prefixes = set()
    import csv
    with open(s.repo / "data" / "datasets.csv") as f:
        roles = {r["dataset_id"]: r["role"] for r in csv.DictReader(f)}
    from tsfm_adapt.finetune import protocol as P
    from tsfm_adapt.contracts.runspec import zs_run
    for c in cells:
        prefixes.add(f"{c.model}__{c.dataset}__")
        n_sealed0 = counts["sealed_files"]
        specs = [zs_run(c.model, c.dataset, c.precision),
                 zs_run(c.model, c.dataset, P.cell_precision(c.model, "zs"), role="zs_l1")]
        runs = list(c.sweep_runs())
        selected = [lr for lr in c.row["lr_mults"] if out.read_done(out.run_dir(results, c.seed_runs(lr)[0])) is not None]
        if len(selected) != 1:
            issues.append(f"{c.cell_id}: selected LR not identifiable from seed-1 DONEs ({selected})")
        else:
            runs += c.seed_runs(selected[0])
        for r in specs + runs:
            dn = out.read_done(out.run_dir(results, r))
            if dn is None:
                issues.append(f"{r.run_id}: no DONE")
                continue
            counts["runs"] += 1
            if dn["status"] in ("ok", "diverged"):
                counts[dn["status"]] += 1
            counts["sealed_files"] += len(dn.get("sealed_outputs", {}))
            for sp in dn.get("sealed_outputs", {}):
                if not str(sp).startswith(str(results)):
                    issues.append(f"{r.run_id}: sealed output outside the smoke root: {sp}")
            if r.method == "zs" or not selected or r.lr_mult != selected[0]:
                continue
            for area in sc.AREAS:
                want = sc.wants(area, r, roles[c.dataset]) and dn["status"] == "ok"
                has = sc.read_manifest(sc.area_dir(results, area, r)) is not None
                counts[area] += has
                if bool(want) != has:
                    issues.append(f"{r.run_id}: {area} published={has} expected={bool(want)}")
        sealed_expected = roles[c.dataset] == "holdout" or _has_unseen(c.dataset)
        if sealed_expected and counts["sealed_files"] == n_sealed0:
            issues.append(f"{c.cell_id}: dataset has sealed groups but no sealed forecasts were written")
    from tsfm_adapt.runner.train_smoke_executor import smoke_local_root
    chk = check_root(results, smoke_local_root(root), None)
    rel = [i for i in chk["issues"] if any(p in i for p in prefixes)]
    issues += rel
    key = os.environ.get("TSFM_JOB_KEY") or st.job_key(os.environ)
    sroot = s.nas.status
    ev = {e: sorted(p.name for p in (sroot / "jobs" / "denali" / key).glob(f"{e}-r*.json")) for e in ("start", "end", "sigterm")}
    ends = [json.loads(p.read_text()) for p in (sroot / "jobs" / "denali" / key).glob("end-r*.json")]
    if not ev["start"]:
        issues.append(f"no start event for {key}")
    if not any(e.get("exit_reason") == "completed" for e in ends):
        issues.append(f"no completed end event for {key}")
    bad = {r: o for e in ends for r, o in (e.get("runs") or {}).items()
           if o not in ("done", "skipped_done", "diverged", "fp32_fallback")}
    if bad:
        issues.append(f"non-final run outcomes: {dict(list(bad.items())[:10])}")
    hb = st.heartbeat_path(sroot, "denali", key)
    if not hb.exists():
        issues.append(f"no heartbeat {hb}")
    else:
        miss = st.HEARTBEAT_FIELDS - json.loads(hb.read_text()).keys()
        if miss:
            issues.append(f"heartbeat missing {sorted(miss)}")
    res = {"pass": not issues, "counts": counts, "events": ev, "n_contract_issues": len(rel),
           "issues": issues[:200], "smoke_root": str(root), "cells": [c.cell_id for c in cells]}
    _write(a.out, res)
    print(json.dumps({k: v for k, v in res.items() if k != "issues"} | {"issues": issues[:10]}), flush=True)
    return 0 if res["pass"] else 1


def _has_unseen(dataset: str) -> bool:
    try:
        return bool(_fd(dataset).entities["unseen"].any())
    except Exception:  # noqa: BLE001
        return False


# =========================================================================================== preempt
def preempt_ref(a) -> int:
    """Uninterrupted reference: the same cell, same executor and schedule, its own smoke root."""
    os.environ["TSFM_SMOKE_ROOT"] = str(a.smoke_root)
    os.environ["TSFM_SMOKE_STEPS"] = str(a.steps)
    from tsfm_adapt.contracts.runspec import CellSpec
    from tsfm_adapt.finetune.heartbeat import Heartbeat
    from tsfm_adapt.runner import train_smoke_executor as ex
    from tsfm_adapt.runner.bundles import read_submission
    s = _settings()
    _, tasks = read_submission(s.nas.jobs, a.submission)
    (cell,) = [CellSpec.from_dict(c) for c in tasks[a.task]["cells"]]
    ctx = ex.make_context(results_root=s.nas.results, status_root=Path(a.smoke_root) / "status_ref",
                          nas_root=s.nas.root, cluster=s.cluster, code_hash=os.environ.get("TSFM_CODE_HASH", ""),
                          image_hash=os.environ.get("TSFM_IMAGE_SHA256", ""), heartbeat=Heartbeat.null())
    ctx.claim_attempts = False
    ctx.local_root = Path(a.local_root)
    r = ex.execute_cell(cell, ctx)
    print(json.dumps({"cell": cell.cell_id, "status": r.status, "selected_lr": r.selected_lr, "runs": r.runs}), flush=True)
    return 0


def preempt_compare(a) -> int:
    from tsfm_adapt.contracts import status as st
    from tsfm_adapt.finetune.packing import compare_roots
    s = _settings()
    cmp = compare_roots(Path(a.ref) / "results", Path(a.interrupted) / "results")
    key = os.environ.get("TSFM_JOB_KEY") or st.job_key(os.environ)
    jd = s.nas.status / "jobs" / "denali" / key
    sig = sorted(p.name for p in jd.glob("sigterm-r*.json"))
    starts = sorted(p.name for p in jd.glob("start-r*.json"))
    ends = [json.loads(p.read_text()) for p in sorted(jd.glob("end-r*.json"))]
    mode = Path(a.mode_file).read_text().strip() if a.mode_file and Path(a.mode_file).exists() else "unknown"
    identical = bool(cmp) and all(v == "identical" for v in cmp.values())
    interrupted_mid = any(e.get("exit_reason") in ("sigterm", "time_limit") for e in ends)
    final = any(e.get("exit_reason") == "completed" for e in ends)
    res = {"pass": identical and bool(sig) and interrupted_mid and final and len(starts) >= 2,
           "identical": identical, "n_runs": len(cmp), "compare": cmp, "sigterm_events": sig, "start_events": starts,
           "end_reasons": [e.get("exit_reason") for e in ends], "requeue_mode": mode}
    if not res["pass"]:
        res["why"] = [w for w, c in (("outputs differ / missing", not identical), ("no sigterm event", not sig),
                                     ("no interrupted end event", not interrupted_mid),
                                     ("no completed end event", not final), ("fewer than 2 starts", len(starts) < 2)) if c]
    _write(a.out, res)
    print(json.dumps({k: v for k, v in res.items() if k != "compare"}), flush=True)
    return 0 if res["pass"] else 1


# ========================================================================================== finalize
def finalize(a) -> int:
    res = {"schema": "denali_gates/1", "task": a.task, "name": a.name, "kind": a.kind, "arg": a.arg,
           "submission": os.environ.get("TSFM_SUBMISSION", ""), "release": os.environ.get("TSFM_RELEASE", ""),
           "image_sha256": os.environ.get("TSFM_IMAGE_SHA256", ""), "host": os.uname().nodename,
           "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID", ""),
           "restart_count": int(os.environ.get("SLURM_RESTART_COUNT", "0") or 0), "gpu": os.environ.get("TSFM_GPU_NAME", ""),
           "elapsed_s": round(time.time() - float(os.environ.get("TSFM_T0", time.time()))), "utc": _now(), "parts": {},
           "shell_errors": [e for e in (a.shell_error or []) if e]}
    for p in a.parts or []:
        k, _, path = p.partition("=")
        try:
            v = json.loads(Path(path).read_text())
            if k == "env":  # check_env.py's own format
                v = v | {"pass": bool(v.get("ok")) and v.get("capability") == "sm_120" and bool(v.get("arch_supported"))}
                if v.get("capability") != "sm_120":
                    v.setdefault("errors", []).append(f"capability {v.get('capability')} != sm_120")
                if os.environ.get("TSFM_IMAGE_SHA256_STAGED") and os.environ["TSFM_IMAGE_SHA256_STAGED"] != res["image_sha256"]:
                    v["pass"] = False
                    v.setdefault("errors", []).append("staged image sha256 differs from the submission's")
            res["parts"][k] = v
        except Exception as e:  # noqa: BLE001
            res["parts"][k] = {"pass": False, "error": f"part file {path}: {type(e).__name__}: {e}"}
    res["pass"] = bool(res["parts"]) and not res["shell_errors"] and all(v.get("pass") for v in res["parts"].values())
    res["failed_parts"] = sorted(k for k, v in res["parts"].items() if not v.get("pass"))
    _write(a.out, res)
    print(f"[gates] {a.name}: {'PASS' if res['pass'] else 'FAIL'} failed={res['failed_parts']} "
          f"shell_errors={res['shell_errors']} -> {a.out}", flush=True)
    return 0 if res["pass"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("name")
    p.add_argument("--release", required=True)
    p.add_argument("--image", default="")
    p.add_argument("--models", default="")
    p.add_argument("--throttle", type=int, default=8)
    p.add_argument("--datasets-csv", default="")
    p.add_argument("--allow-missing-release", action="store_true", help="tests only")
    p.add_argument("--datasets", default="", help="tests only: data smoke on these datasets")
    p = sp.add_parser("model")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--parts", default="probe,parity,determinism,timing")
    p.add_argument("--det-steps", type=int, default=DET_STEPS)
    p.add_argument("--allow-cpu", action="store_true", help="tests only (no GPU)")
    p = sp.add_parser("variant")
    p.add_argument("--model", required=True)
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--device", default="cuda")
    p = sp.add_parser("verify")
    p.add_argument("--submission", required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--smoke-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sp.add_parser("preempt-ref")
    p.add_argument("--submission", required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--smoke-root", type=Path, required=True)
    p.add_argument("--local-root", type=Path, required=True)
    p.add_argument("--steps", type=int, default=PREEMPT_STEPS)
    p = sp.add_parser("preempt-compare")
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--interrupted", type=Path, required=True)
    p.add_argument("--mode-file", default="")
    p.add_argument("--out", type=Path, required=True)
    p = sp.add_parser("finalize")
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--kind", required=True)
    p.add_argument("--arg", default="")
    p.add_argument("--part", dest="parts", action="append")
    p.add_argument("--shell-error", action="append")
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return {"plan": plan, "model": model_cmd, "variant": variant_cmd, "verify": verify_cmd, "preempt-ref": preempt_ref,
            "preempt-compare": preempt_compare, "finalize": finalize}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
