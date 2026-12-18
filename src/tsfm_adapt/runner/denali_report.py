"""Denali STEP 2 (markov-2, CPU, NAS files only): read the STEP 1 gate results, write the report, the measured
Pro 6000 tables, the proposed evaluation batches, the cost/time estimate, and the STEP 3 commands.

    python -m tsfm_adapt.runner.denali_report report   --gates <gates submission>
        -> $NAS_ROOT/denali/GATES_REPORT.md (+ .json), $NAS_ROOT/denali/tables/{step_denali.json,
           inference_denali.jsonl}, $NAS_ROOT/denali/proposed_eval_batch.json, $NAS_ROOT/denali/COMMANDS.md
    python -m tsfm_adapt.runner.denali_report apply-eval [--yaml configs/protocol_microbatch.yaml]
        -> writes the proposed Denali evaluation batches into the repo config (lead commits, cuts a release)
    python -m tsfm_adapt.runner.denali_report finalize --gates <sub> --release <sha> [--time H] [--throttle 16]
        -> the STEP 3 submissions (bridge + grid) on that release, measured tables installed into the repo's
           runner/tables, COMMANDS.md with the exact lines. Refuses when the release's eval batches differ from
           the proposal (the evaluation batch is part of the frozen config, M10).

Nothing here submits anything, reads a test metric or writes into results/.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from tsfm_adapt.runner.denali_gates import DENALI_MODELS, METHODS

LOOP_FACTOR_DEFAULT = 1.25   # real loop / bare step when the mini cells give no measurement
LOOP_FACTOR_CLAMP = (1.0, 3.0)
STEP_TABLE_STAT = "s_step_p90"
P90_SPEED_SIGMA = 0.15       # Monte Carlo: per-model multiplicative uncertainty of the measured speed
P90_COMMON_SIGMA = 0.15      # ... and a common one (all models: loop overheads, node variation, NAS speed)
P90_STEPS_SIGMA = 0.5        # per-run lognormal spread of steps around the expected (capped at step_cap)
MC_DRAWS = 400
GRID_ORDER = (4096, 32768, 512, 64)
# Denali grid model order (Coen 12-18: 1k credits until ~12-28). Model-major, so that whatever the credits don't cover
# is whole models (one model = one GPU type in results/) that are easy to run on markov-2: first the models that gain
# most from the Pro 6000 (A5000/Denali expected cost ratio: tirex2 3.6, timesfm3 2.7) and FlowState (largest, memory-
# tight on the A5000, cells near its time limit), last the small low-gain ones (kairos 1.5, chronos3-46m 1.5, -25m 1.4).
DENALI_MODEL_PRIORITY = ("tirex2-83m", "timesfm3-331m", "flowstate-r1.1", "timesfm25-200m", "chronos3-156m",
                         "moirai2-11m", "timestral-209m", "timestral-123m", "timestral-5m", "timestral-28m",
                         "kairos-23m", "chronos3-46m", "chronos3-25m")
TIME_MIN_H, TIME_MAX_H = 8, 23



def _is_sbatch(ln: str) -> bool:
    """A submit line: starts with sbatch, or with VAR=value assignments then sbatch (Denali, no --export)."""
    return not ln.startswith("#") and re.match(r"^([A-Za-z_][A-Za-z0-9_]*=\S* )*sbatch ", ln) is not None

def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _nas():
    from tsfm_adapt.settings import get_settings
    return get_settings().nas


# ========================================================================================= gather
def gather(nas, gates: str) -> tuple[dict, dict]:
    """(gates.json, {task name: latest result}) for this gates submission (array jobs in its jobids.txt)."""
    gj = json.loads((nas.jobs / gates / "gates.json").read_text())
    ids = set()
    jf = nas.jobs / gates / "jobids.txt"
    if jf.exists():
        ids = {ln.strip().split(";")[0] for ln in jf.read_text().split() if ln.strip()}
    res = {}
    for p in sorted((nas.status / "denali_gates").glob("*.json")):
        jid, _, name = p.stem.partition("_")
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if r.get("submission") != gates and jid not in ids:
            continue
        r["_file"], r["_array_job"] = str(p), jid
        prev = res.get(name)
        if prev is None or (r.get("utc", ""), r.get("pass", False)) >= (prev.get("utc", ""), prev.get("pass", False)):
            res[name] = r
    return gj, res


# ========================================================================================= tables
def loop_factors(nas, gj: dict, res: dict) -> dict[str, float]:
    """Per model: real-loop s/step of the mini cells (train_compute_s / steps_run, C 512) / bare timing step
    (median, same method, C 512). Clamped to LOOP_FACTOR_CLAMP; default when unmeasured."""
    out = {}
    for g in gj["tasks"]:
        if g["kind"] != "model":
            continue
        m = g["arg"]
        r = res.get(g["name"]) or {}
        tim = ((r.get("parts") or {}).get("gates") or {}).get("parts", {}).get("timing") or {}
        bare = {t["method"]: t["s_step_median"] for t in tim.get("train", []) if t.get("C_nominal") == 512 and "s_step_median" in t}
        root = nas.root / "denali" / "gates" / gj["submission"] / "smoke" / g["name"] / "results" / "runs" / m
        ratios = []
        for rec_p in root.glob("*/*/record.json"):
            try:
                rec = json.loads(rec_p.read_text())
            except json.JSONDecodeError:
                continue
            meth = rec.get("spec", {}).get("method")
            if rec.get("steps_run") and rec.get("train_compute_s") and bare.get(meth):
                ratios.append(rec["train_compute_s"] / rec["steps_run"] / bare[meth])
        f = float(np.median(ratios)) if ratios else LOOP_FACTOR_DEFAULT
        out[m] = float(min(max(f, LOOP_FACTOR_CLAMP[0]), LOOP_FACTOR_CLAMP[1]))
        out[m + "#n"] = len(ratios)
    return out


def build_tables(gj: dict, res: dict, lf: dict) -> tuple[dict, list]:
    """step_denali.json {model: {"method|C|precision": s}} (bare p90 x loop factor) and inference rows."""
    step, inf = {}, []
    for g in gj["tasks"]:
        if g["kind"] != "model":
            continue
        m = g["arg"]
        tim = (((res.get(g["name"]) or {}).get("parts") or {}).get("gates") or {}).get("parts", {}).get("timing") or {}
        for t in tim.get("train", []):
            if STEP_TABLE_STAT in t:
                step.setdefault(m, {})[f"{t['method']}|{t['C_nominal']}|{t['precision']}"] = round(
                    t[STEP_TABLE_STAT] * lf.get(m, LOOP_FACTOR_DEFAULT), 5)
        inf += [r for r in tim.get("inference", []) if "s_per_window" in r]
    return step, inf


def speed_factors(step: dict, inf: list) -> dict:
    """A5000 (cost model: pilot p90 x ctx factor; inference_a5000) / Pro 6000 (measured tables), per model."""
    from tsfm_adapt.runner import costmodel as cm
    a5 = cm.inference_table()
    out = {}
    for m, t in step.items():
        tr = []
        for k, v in t.items():
            meth, C, prec = k.split("|")
            if prec == "bf16" or m == "flowstate-r1.1" or (m, meth) == ("kairos-23m", "full"):
                tr.append(cm.step_s(m, meth, int(C), prec) / v)
        ir = [a5[(r["model"], r["C"], r["H"])] / r["s_per_window"] for r in inf
              if r["model"] == m and (r["model"], r["C"], r["H"]) in a5 and r["s_per_window"] > 0]
        out[m] = {"train": float(np.exp(np.mean(np.log(tr)))) if tr else None,
                  "train_min": float(min(tr)) if tr else None, "train_max": float(max(tr)) if tr else None,
                  "inference": float(np.exp(np.mean(np.log(ir)))) if ir else None}
    return out


def proposed_eval(gj: dict, res: dict) -> dict:
    out = {}
    for g in gj["tasks"]:
        if g["kind"] != "model":
            continue
        pr = (((res.get(g["name"]) or {}).get("parts") or {}).get("gates") or {}).get("parts", {}).get("probe") or {}
        rows = {r.get("precision"): r for r in pr.get("rows", [])}
        out[g["arg"]] = {"proposed": pr.get("proposed_eval_batch"),
                         "max_ok_bf16": (rows.get("bf16") or {}).get("max_ok"),
                         "max_ok_fp32": (rows.get("fp32") or {}).get("max_ok"),
                         "train_peak_gb_bf16": (rows.get("bf16") or {}).get("train_peak_gb"),
                         "train_peak_gb_fp32": (rows.get("fp32") or {}).get("train_peak_gb"),
                         "gpu": pr.get("gpu"), "gpu_total_gb": pr.get("gpu_total_gb")}
    return out


# ========================================================================================= cells/bundles
def denali_cells(ds: dict, models=DENALI_MODELS) -> list:
    from tsfm_adapt.runner import bundles as bd
    sel = {d: i for d, i in ds.items() if i.role in ("development", "holdout", "synthetic_control", "exploratory")}
    return bd.build_cells(list(models), sel, METHODS, GRID_ORDER)


def pack_grid(cells, ds, time_limit_s: float) -> list:
    """Model-major in DENALI_MODEL_PRIORITY (others after, by name); within a model budget order 4096 -> 32768 ->
    512 -> 64, Part 2 full FT first within a budget; array index = order."""
    from tsfm_adapt.runner import bundles as bd
    from tsfm_adapt.runner.hfcache import PART2
    present = {c.model for c in cells}
    models = [m for m in DENALI_MODEL_PRIORITY if m in present] + sorted(present - set(DENALI_MODEL_PRIORITY))
    tasks = []
    for m in models:
        for b in GRID_ORDER:
            cb = [c for c in cells if c.model == m and c.budget == b]
            first = [c for c in cb if c.model in PART2 and c.method == "full"]
            rest = [c for c in cb if not (c.model in PART2 and c.method == "full")]
            for grp in (first, rest):
                if grp:
                    tasks += bd.pack(grp, ds, "denali", time_limit_s)
    for i, t in enumerate(tasks):
        t.task = i
    return tasks


def cell_worst(cells, ds) -> list[tuple[float, str]]:
    from tsfm_adapt.runner import costmodel as cm
    return sorted(((cm.cell_seconds(c, ds[c.dataset], worst=True, cluster="denali") + cm.TASK_OVERHEAD_S, c.cell_id)
                   for c in cells), reverse=True)


def mc_total(cells, ds, draws: int = MC_DRAWS, seed: int = 0) -> dict:
    """Expected and p90 GPU-seconds of all cells. Per run: cost(steps) is linear in steps (training + evals),
    steps ~ min(cap, E x LogNormal(mean 1, sigma P90_STEPS_SIGMA)); per model a common speed multiplier
    LogNormal(mean 1, sigma P90_SPEED_SIGMA). ZS once per (model, dataset)."""
    from tsfm_adapt.contracts.runspec import PROTOCOL_ROWS
    from tsfm_adapt.runner import costmodel as cm
    rng = np.random.default_rng(seed)
    models = sorted({c.model for c in cells})
    mi = {m: i for i, m in enumerate(models)}
    a, b, E, cap, nr, mix = [], [], [], [], [], []
    zs = np.zeros(len(models))
    for m, d in {(c.model, c.dataset) for c in cells}:
        zs[mi[m]] += cm.zs_seconds(m, ds[d], "denali")
    for c in cells:
        row = PROTOCOL_ROWS[c.budget]
        e = cm.EXPECTED_STEPS[c.model][cm.BUDGET_IX[c.budget]][cm.METHOD_IX[c.method]]
        f = lambda s: cm.run_seconds(c.model, c.method, c.budget, ds[c.dataset], worst=False, precision=c.precision,  # noqa: E731
                                     cluster="denali", steps=s)
        y1, y2 = f(row["step_cap"] // 2), f(row["step_cap"])
        slope = (y2 - y1) / (row["step_cap"] - row["step_cap"] // 2)
        a.append(y2 - slope * row["step_cap"])
        b.append(slope)
        E.append(e)
        cap.append(row["step_cap"])
        nr.append(row["runs_per_cell"])
        mix.append(mi[c.model])
    a, b, E, cap, nr, mix = map(np.asarray, (a, b, E, cap, nr, mix))
    expected = float((nr * (a + b * E)).sum() + zs.sum())
    sig = P90_STEPS_SIGMA
    tot = np.empty(draws)
    for k in range(draws):
        sp = rng.lognormal(-P90_SPEED_SIGMA ** 2 / 2, P90_SPEED_SIGMA, len(models)) * rng.lognormal(
            -P90_COMMON_SIGMA ** 2 / 2, P90_COMMON_SIGMA)
        steps = np.minimum(cap, E * rng.lognormal(-sig ** 2 / 2, sig, (int(nr.max()), len(E))))
        mask = np.arange(int(nr.max()))[:, None] < nr[None, :]
        run = (a[None, :] + b[None, :] * steps) * mask
        tot[k] = float((run.sum(0) * sp[mix]).sum() + (zs * sp).sum())
    return {"expected_s": expected, "p90_s": float(np.quantile(tot, 0.9)), "mc_mean_s": float(tot.mean()),
            "draws": draws}


def makespan(durations: list[float], n_gpu: int) -> float:
    """List scheduling in array order on n_gpu identical slots (Slurm %N throttle, index order)."""
    import heapq
    h = [0.0] * n_gpu
    for d in durations:
        t = heapq.heappop(h)
        heapq.heappush(h, t + d)
    return max(h)


# ========================================================================================= report
def _f(v, fmt="{:.3g}"):
    return "–" if v is None else fmt.format(v)


def _yn(v) -> str:
    return "PASS" if v else "**FAIL**"


def report(a) -> int:
    from tsfm_adapt.runner import costmodel as cm
    nas = _nas()
    out_dir = nas.root / "denali"
    out_dir.mkdir(parents=True, exist_ok=True)
    gj, res = gather(nas, a.gates)
    lf = loop_factors(nas, gj, res)
    step, inf = build_tables(gj, res, lf)
    tdir = out_dir / "tables"
    tdir.mkdir(exist_ok=True)
    (tdir / "step_denali.json").write_text(json.dumps(step, indent=1, sort_keys=True))
    (tdir / "inference_denali.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inf))
    sf = speed_factors(step, inf)
    ev = proposed_eval(gj, res)
    (out_dir / "proposed_eval_batch.json").write_text(json.dumps(ev, indent=1))

    # cost/time with the measured tables (models without a measurement fall back to A5000 / CLUSTER_SPEED)
    os.environ["TSFM_COST_TABLES"] = str(tdir)
    cm._step_table.cache_clear()
    rel_dir = nas.release(gj["release"]) if (nas.release(gj["release"]) / "data" / "datasets.csv").exists() else None
    dcsv = (rel_dir / "data" / "datasets.csv") if rel_dir else Path(cm.__file__).resolve().parents[3] / "data" / "datasets.csv"
    ds = cm.load_datasets(dcsv)
    cells = denali_cells(ds)
    worst = cell_worst(cells, ds)
    need_h = worst[0][0] / 0.7 / 3600
    tl_h = int(min(TIME_MAX_H, max(TIME_MIN_H, math.ceil(need_h))))
    try:
        tasks = pack_grid(cells, ds, tl_h * 3600)
        pack_err = None
    except ValueError as e:
        tasks, pack_err = [], str(e)
    mc = mc_total(cells, ds)
    usd = 0.62
    ratio = mc["p90_s"] / mc["expected_s"]
    # expected = the bundles' own sum (ZS once per task and per-task staging included, as the submit line says);
    # p90 = expected x the Monte Carlo p90/expected ratio
    exp_h = (sum(t.expected_s for t in tasks) if tasks else mc["expected_s"]) / 3600
    p90_h = exp_h * ratio
    durs = [t.expected_s for t in tasks]
    spans = {str(n): (makespan(durs, n) / 86400, makespan([d * ratio for d in durs], n) / 86400) if durs else (None, None)
             for n in (8, 16)}
    unmeasured = [m for m in DENALI_MODELS if m not in step]

    # ---- pass/fail table
    rows, all_pass = [], True
    for g in gj["tasks"]:
        r = res.get(g["name"])
        if r is None:
            rows.append((g["name"], "**MISSING**", "no result file"))
            all_pass = False
            continue
        all_pass &= bool(r.get("pass"))
        det = []
        if r.get("shell_errors"):
            det.append("shell: " + "; ".join(r["shell_errors"])[:200])
        for k, v in (r.get("parts") or {}).items():
            if k == "gates":
                for pk, pv in (v.get("parts") or {}).items():
                    det.append(f"{pk} {'ok' if pv.get('pass') else 'FAIL'}" + (f" ({pv.get('error', '')[:120]})" if pv.get("error") else ""))
            else:
                det.append(f"{k} {'ok' if v.get('pass') else 'FAIL'}" + (
                    f" ({'; '.join(map(str, (v.get('errors') or v.get('issues') or v.get('why') or [])))[:200]})" if not v.get("pass") else ""))
        rows.append((g["name"], _yn(r.get("pass")), "; ".join(det) + f" [{r.get('host', '')}, {r.get('elapsed_s', '?')} s]"))

    L = [f"# Denali gates report ({a.gates})", "",
         f"Generated {_now()} on markov-2 from `$NAS_ROOT/status/denali_gates/` (status/validation fields only; "
         f"no test metric read). Release `{gj['release'][:10]}`, image `{gj['image']}`.", "",
         f"## 1. Pass/fail: **{'ALL PASS' if all_pass else 'NOT ALL PASS'}**", "",
         "| task | result | parts |", "|---|---|---|"]
    L += [f"| {n} | {p} | {d} |" for n, p, d in rows]

    # env details
    env = (res.get("t00-env") or {}).get("parts", {}).get("env") or {}
    if env:
        z = env.get("zs") or {}
        L += ["", f"Env: {env.get('gpu')} {env.get('capability')} ({env.get('gpu_mem_gb')} GB), torch {env.get('torch')}, "
              f"CUDA {env.get('cuda')}, arch_list {env.get('arch_list')}; matmul fp32 rel {_f((env.get('matmul_float32') or {}).get('rel_err'))}, "
              f"bf16 {_f((env.get('matmul_bfloat16') or {}).get('rel_err'))}; ZS vs A5000 refs: "
              + ", ".join(f"{m} max rel {_f(v.get('max_rel_vs_a5000'))}" for m, v in z.items()),
              f"nvidia-smi: {((res.get('t00-env') or {}).get('parts', {}).get('nvsmi') or {}).get('nvidia_smi')}"]

    # per-model gate details
    L += ["", "## 2. Per-model gates (Pro 6000)", "",
          "| model | parity fp32 fc / val | parity run-precision p99 / max / val | determinism (head, lora, full) | mini cell (runs ok/div, sealed, ΔW, adapters) |",
          "|---|---|---|---|---|"]
    for g in gj["tasks"]:
        if g["kind"] != "model":
            continue
        r = res.get(g["name"]) or {}
        gp = ((r.get("parts") or {}).get("gates") or {}).get("parts", {})
        par = gp.get("parity") or {}
        pr = par.get("rows") or [{}]
        fc = max((x.get("fp32_forecast_rel") or 0) for x in pr) if pr[0] else None
        fv = max((x.get("fp32_val_rel") or 0) for x in pr) if pr[0] else None
        rp = max((x.get("run_forecast_rel_p99") or 0) for x in pr) if pr[0] else None
        rm = max((x.get("run_forecast_rel_max") or 0) for x in pr) if pr[0] else None
        rv = max((x.get("run_val_rel") or 0) for x in pr) if pr[0] else None
        det = gp.get("determinism") or {}
        dtxt = ", ".join(("ok" if x.get("pass") else "FAIL" + (f": {','.join(x.get('differing_outputs') or [])[:60]}" if x.get("differing_outputs") else f": {x.get('error', '')[:60]}")) for x in det.get("rows", [])) or "–"
        mc_ = ((r.get("parts") or {}).get("mini_cell") or {}).get("counts") or {}
        L.append(f"| {g['arg']} | {_f(fc)} / {_f(fv)} {'' if par.get('pass') else '**FAIL**'} | {_f(rp)} / {_f(rm)} / {_f(rv)} | {dtxt} | "
                 f"{mc_.get('ok', '–')}/{mc_.get('diverged', '–')}, {mc_.get('sealed_files', '–')}, {mc_.get('deltaw', '–')}, {mc_.get('adapters', '–')} |")
    from tsfm_adapt.runner.denali_gates import PARITY_TOL
    L += ["", f"Parity tolerances (proposed): {PARITY_TOL}. GPU vs the node's CPU, fp32, on {256} validation windows of ilinet (C 512) "
          "and electricity_h (C 2048); the CPU path equals the library path (C4)."]

    # eval batch
    L += ["", "## 3. Proposed evaluation batch (OOM probe, C 2048 / H 60, k = 1, full-FT state resident)", "",
          "| model | max ok bf16 | max ok fp32 | train peak bf16 / fp32 GB | proposed | current config |", "|---|---|---|---|---|---|"]
    from tsfm_adapt.finetune import protocol as P
    for m, v in ev.items():
        L.append(f"| {m} | {_f(v['max_ok_bf16'], '{}')} | {_f(v['max_ok_fp32'], '{}')} | {_f(v['train_peak_gb_bf16'], '{:.1f}')} / "
                 f"{_f(v['train_peak_gb_fp32'], '{:.1f}')} | **{_f(v['proposed'], '{}')}** | {P.eval_batch(m, 2048)} |")
    L += ["", "Rule (as markov-2): half the largest passing power of two at the smaller of bf16/fp32, in [32, 1024]; FlowState 32. "
          "Apply with `denali_report apply-eval` (repo config), commit, cut a release, then `finalize` on that release."]

    # speed
    L += ["", "## 4. Measured Pro 6000 speed vs A5000", "",
          "A5000 = cost-model values (pilot/diag4096 p90 s/step × ctx factor; inference_a5000.jsonl). Pro 6000 = bare-step p90 "
          "over 100 real steps × the real-loop factor measured on that model's mini cells (C 512). Factor > 1 = Pro 6000 faster.", "",
          "| model | train factor (geo-mean; min–max over method×C) | inference factor | loop factor (n runs) | step s at C 2048 head / lora / full |",
          "|---|---|---|---|---|"]
    for m in DENALI_MODELS:
        s = sf.get(m) or {}
        t = step.get(m) or {}
        c2 = " / ".join(_f(t.get(f"{x}|2048|{P.cell_precision(m, x)}")) for x in METHODS)
        L.append(f"| {m} | {_f(s.get('train'), '{:.2f}')} ({_f(s.get('train_min'), '{:.2f}')}–{_f(s.get('train_max'), '{:.2f}')}) | "
                 f"{_f(s.get('inference'), '{:.2f}')} | {_f(lf.get(m), '{:.2f}')} ({lf.get(m + '#n', 0)}) | {c2} |")
    if unmeasured:
        L += ["", f"**Unmeasured (A5000 numbers used, CLUSTER_SPEED = {cm.CLUSTER_SPEED['denali']}):** {unmeasured}"]

    # cost
    L += ["", "## 5. Cost and time of the full Denali share", "",
          f"{len(cells)} cells in {len(tasks)} array tasks (13 models × 25 development + 6 hold-out (4096) + nar_pos + dysts × 3 methods × budgets run), ZS included; "
          f"cost model with the measured tables; spot.p ${usd}/GPU-h.", "",
          "| | GPU-h | $ | days @ 8 GPUs | days @ 16 GPUs |", "|---|---|---|---|---|",
          f"| expected | {exp_h:,.0f} | {exp_h * usd:,.0f} | {_f(spans['8'][0], '{:.1f}')} | {_f(spans['16'][0], '{:.1f}')} |",
          f"| p90 | {p90_h:,.0f} | {p90_h * usd:,.0f} | {_f(spans['8'][1], '{:.1f}')} | {_f(spans['16'][1], '{:.1f}')} |", "",
          f"p90: Monte Carlo ({mc['draws']} draws): steps per run lognormal (σ {P90_STEPS_SIGMA}) around the inventory's expected steps, "
          f"capped at the step cap; speed lognormal per model (σ {P90_SPEED_SIGMA}) × common (σ {P90_COMMON_SIGMA}). Days = list schedule of the bundle tasks in array "
          "order on N GPUs (expected task durations; p90 scaled). Not included: fp32 follow-ups (a triple's rerun ≈ 2× its bf16 "
          "cost), spot preemption losses (unfinished runs restart from step 0), queue wait. Budget alarm (monitor): $850 (of $1,000 Denali credits loaded until ~12-28)."]

    # worst case
    L += ["", "## 6. Cell-level worst case vs --time", "",
          f"Largest cell (every run to its cap, all evals, ZS + task overhead): **{worst[0][0] / 3600:.1f} h** ({worst[0][1]}). "
          f"Needs --time ≥ {need_h:.1f} h (0.7 rule, M7) → proposed **--time={tl_h:02d}:00:00** "
          f"(range {TIME_MIN_H}–{TIME_MAX_H} h; shorter tasks lose less to spot preemption).",
          "" if not pack_err else f"**PACKING FAILED:** {pack_err}", "", "Top 8 cells by worst case:", ""]
    L += [f"- {cid}: {s / 3600:.2f} h ({s / (0.7 * tl_h * 3600):.0%} of 0.7 × limit)" for s, cid in worst[:8]]
    if tasks:
        tw = max(t.worst_s for t in tasks)
        L += ["", f"Bundles at {tl_h} h: {len(tasks)} array tasks; largest task worst case {tw / 3600:.1f} h "
              f"= {tw / (tl_h * 3600):.2f} × limit (≤ 0.70 by construction)."]
        if len(tasks) > 1000:
            L += ["**More than 1,000 array tasks**: check Denali's MaxArraySize (`scontrol show config` is not allowed on "
                  "denali-submit; ask the admins) — finalize splits per budget if needed."]

    L += ["", "## 7. Next", "",
          "1. Read this report. If anything failed: the gates resubmit line in COMMANDS.md (only the failed tasks).",
          "2. `python -m tsfm_adapt.runner.denali_report apply-eval`, review the diff, commit, `scripts/slurm/release.sh`.",
          "3. `python -m tsfm_adapt.runner.denali_report finalize --gates " + a.gates + " --release <new sha>` → STEP 3 lines in COMMANDS.md.",
          "4. `python -m tsfm_adapt.runner.bridge relocate --apply` (with your OK) before 3b."]
    md = "\n".join(L) + "\n"
    (out_dir / "GATES_REPORT.md").write_text(md)
    summary = {"gates": a.gates, "utc": _now(), "all_pass": all_pass, "results": {k: v.get("pass") for k, v in res.items()},
               "speed": sf, "loop_factor": lf, "eval": ev, "cost": mc | {"expected_gpu_h": exp_h, "p90_gpu_h": p90_h,
               "usd_expected": exp_h * usd, "usd_p90": p90_h * usd}, "days": spans, "time_limit_h": tl_h,
               "n_cells": len(cells), "n_tasks": len(tasks), "worst_cell": worst[0], "unmeasured": unmeasured}
    (out_dir / "GATES_REPORT.json").write_text(json.dumps(summary, indent=1, default=str))
    write_commands(nas, gates=a.gates, gj=gj, res=res, summary=summary)
    print(md)
    return 0


# ========================================================================================= apply-eval
def apply_eval(a) -> int:
    """Writes eval.<model> (both precisions, as markov-2) and an eval_batch row per Denali model."""
    nas = _nas()
    ev = json.loads((nas.root / "denali" / "proposed_eval_batch.json").read_text())
    p = Path(a.yaml)
    lines = p.read_text().splitlines()
    missing = [m for m, v in ev.items() if not v.get("proposed")]
    if missing:
        raise SystemExit(f"no proposal for {missing}: rerun their gates first")

    def set_in_block(block: str, key: str, value: str, comment: str = "") -> None:
        i = lines.index(f"{block}:")
        j = i + 1
        while j < len(lines) and (lines[j].startswith("  ") or not lines[j].strip()):
            if re.match(rf"\s+{re.escape(key)}:", lines[j]):
                lines[j] = f"  {key}: {value}{comment}"
                return
            j += 1
        while j > i + 1 and not lines[j - 1].strip():
            j -= 1
        lines.insert(j, f"  {key}: {value}{comment}")

    for m, v in sorted(ev.items()):
        set_in_block("eval", m, str(v["proposed"]))
        set_in_block("eval_batch", m, f"{{bf16: {v['proposed']}, fp32: {v['proposed']}, max_pack: 1}}",
                     f"  # Pro 6000 k 1 (Denali gates): max ok bf16 {v['max_ok_bf16']} / fp32 {v['max_ok_fp32']}, "
                     f"train peak {v['train_peak_gb_bf16']:.1f} / {v['train_peak_gb_fp32']:.1f} GB")
    lines = [ln for ln in lines if not ln.startswith("# Other Denali models: probed on the Pro 6000")]
    p.write_text("\n".join(lines) + "\n")
    print(f"updated {p} for {len(ev)} models; review `git diff {p}`")
    return 0


# ========================================================================================= finalize
def finalize(a) -> int:
    from tsfm_adapt.finetune import protocol as P
    from tsfm_adapt.runner import bridge as br
    from tsfm_adapt.runner import bundles as bd
    from tsfm_adapt.runner import costmodel as cm
    from tsfm_adapt.runner.submit import describe, sbatch_lines
    from tsfm_adapt.settings import load_settings
    nas = _nas()
    rel = a.release
    rel_dir = nas.release(rel)
    if not (rel_dir / "RELEASE.json").exists() and not a.allow_missing_release:
        raise SystemExit(f"no release {rel_dir}")
    ev = json.loads((nas.root / "denali" / "proposed_eval_batch.json").read_text())
    import yaml
    cfg = yaml.safe_load((rel_dir / "configs" / "protocol_microbatch.yaml").read_text()) or {}
    e = cfg.get("eval") or {}
    bad = {m: (e.get(m), v["proposed"]) for m, v in ev.items() if e.get(m) != v["proposed"]}
    if bad and not a.accept_eval_mismatch:
        raise SystemExit(f"release {rel[:10]} eval batches differ from the proposal {bad}: apply-eval, commit, release first")
    # measured tables into the repo copy that builds the bundles (and is committed by the lead)
    tsrc = nas.root / "denali" / "tables"
    tdst = Path(a.tables_dst) if a.tables_dst else Path(cm.__file__).resolve().parent / "tables"
    tdst.mkdir(parents=True, exist_ok=True)
    for f in ("step_denali.json", "inference_denali.jsonl"):
        shutil.copy2(tsrc / f, tdst / f)
    if a.tables_dst:
        os.environ["TSFM_COST_TABLES"] = str(tdst)
    else:
        os.environ.pop("TSFM_COST_TABLES", None)
    cm._step_table.cache_clear()
    cm.inference_table.cache_clear()
    ds = cm.load_datasets(rel_dir / "data" / "datasets.csv")
    cells = denali_cells(ds)
    worst = cell_worst(cells, ds)
    tl_h = a.time or int(min(TIME_MAX_H, max(TIME_MIN_H, math.ceil(worst[0][0] / 0.7 / 3600))))
    image, sha = bd.current_image(nas.envs, "denali")
    v = load_settings("denali").values
    usd = float(v.get("TSFM_USD_PER_GPU_H") or 0.62)
    tag = rel[:7]
    names = {"bridge": f"dn-{tag}-bridge", "grid": f"dn-{tag}-grid"}
    for k, n in names.items():
        if k == "bridge" and a.grid_only:
            continue
        if (nas.jobs / n / "submission.json").exists():
            raise SystemExit(f"{n} exists (submissions are immutable): use a new release or remove it before anything is submitted")
    bt = bd.pack(br.cells(), ds, "denali", tl_h * 3600)
    if not a.grid_only:  # --grid-only: the bridge submission exists (and may be running); only the grid is (re)written
        bd.write_submission(nas.jobs, names["bridge"], cluster="denali", tasks=bt, release=rel, image=image,
                            image_sha256=sha, time_limit_s=tl_h * 3600, throttle=len(bt), usd_per_gpu_h=usd,
                            note="bridge cells, Denali half (results under $NAS_ROOT/bridge/denali)",
                            executor_module="tsfm_adapt.runner.bridge")
    tasks = pack_grid(cells, ds, tl_h * 3600)
    bd.write_submission(nas.jobs, names["grid"], cluster="denali", tasks=tasks, release=rel, image=image, image_sha256=sha,
                        time_limit_s=tl_h * 3600, throttle=a.throttle, usd_per_gpu_h=usd,
                        note="Denali grid: 13 models, model-major (DENALI_MODEL_PRIORITY), budget order 4096 -> 32768 -> 512 -> 64 and Part 2 full FT first within a model")
    lines = {}
    for k, n in names.items():
        sub, tl = bd.read_submission(nas.jobs, n)
        idx = [t["task"] for t in tl]
        text = describe(sub, tl, idx) + "\n" + sbatch_lines(sub, nas.root, v, idx) + "\n"
        (nas.jobs / n / "submit.txt").write_text(text)
        lines[k] = text
    gj, res = gather(nas, a.gates)
    summary = json.loads((nas.root / "denali" / "GATES_REPORT.json").read_text())
    write_commands(nas, gates=a.gates, gj=gj, res=res, summary=summary, step3=lines, names=names, release=rel)
    print("\n".join(lines.values()))
    return 0


# ========================================================================================= COMMANDS.md
def gates_line(nas, gates: str, indices: list[int] | None = None) -> str:
    txt = (nas.jobs / gates / "submit.txt").read_text()
    line = [ln for ln in txt.splitlines() if _is_sbatch(ln)][0]
    if indices is not None:
        from tsfm_adapt.runner.submit import array_spec
        line = re.sub(r"--array=[^ ]+", f"--array={array_spec(indices, 8)}", line)
    return line


def write_commands(nas, *, gates: str, gj: dict, res: dict | None = None, summary: dict | None = None,
                   step3: dict | None = None, names: dict | None = None, release: str | None = None,
                   repo_copy: Path | None = None) -> str:
    g_txt = (nas.jobs / gates / "submit.txt").read_text().strip().splitlines()
    est = " ".join(ln.lstrip("# ") for ln in g_txt if ln.startswith("#"))
    failed = [g["task"] for g in gj["tasks"] if res is not None and not (res.get(g["name"]) or {}).get("pass")]
    M = "python -m tsfm_adapt.runner"
    L = ["# Denali commands (generated; do not edit by hand)", "",
         f"Generated {_now()} by `{M}.denali_report` / `denali_gates plan`. Denali lines: paste on denali-submit "
         "(each is one line, logs its job ID to the NAS with `tee -a`). markov-2 lines: run in the repo with "
         "`PYTHONPATH=src $TSFM_PYTHON` (venv) on markov-2.", "",
         "Concurrency: every Denali array carries an explicit `%N` throttle; nothing grabs free GPUs beyond it. "
         "STEP 1: %8. STEP 3a: 6 tasks at once. STEP 3b: %16 (one array, tasks in priority order). Re-submits keep the throttle.", "",
         "## STEP 1: gates (Denali)", "",
         f"What: env check, per-model G-parity / G-determinism / eval-batch probe / timing / mini cell, data staging smoke of all "
         f"33 datasets, preemption test. {est}", "",
         "Before: credits loaded; `squeue -u $USER` empty of old tsfm jobs.", "", "```bash", gates_line(nas, gates), "```", "",
         f"Check: `sacct -j <jobid> --format=JobID,State,Elapsed,ExitCode,NodeList` (all COMPLETED; FAILED = a gate failed, "
         f"its JSON says why). Results: `$NAS_ROOT/status/denali_gates/<jobid>_<task>.json`; logs `$NAS_ROOT/jobs/{gates}/logs/`.", ""]
    if failed:
        L += [f"Re-run only the failed/missing tasks {failed} (same release; runner parts skip finished runs):", "",
              "```bash", gates_line(nas, gates, failed), "```", ""]
    L += ["## STEP 2: report (markov-2)", "", "```bash", f"{M}.denali_report report --gates {gates}", "```", "",
          "Writes `$NAS_ROOT/denali/GATES_REPORT.md`. Then, after reading it:", "", "```bash",
          f"{M}.denali_report apply-eval   # Denali eval batches into configs/protocol_microbatch.yaml", "```", "",
          "Commit, `bash scripts/slurm/release.sh`, then:", "", "```bash",
          f"{M}.denali_report finalize --gates {gates} --release <new release sha>", "```", "",
          "That writes the STEP 3 submissions and rewrites this file with their lines.", ""]
    if summary:
        c = summary["cost"]
        L += [f"Report summary: all pass = {summary['all_pass']}; Denali share {summary['n_cells']} cells, expected "
              f"{c['expected_gpu_h']:,.0f} GPU-h (${c['usd_expected']:,.0f}), p90 {c['p90_gpu_h']:,.0f} GPU-h (${c['usd_p90']:,.0f}); "
              f"days @16 GPUs {_f(summary['days']['16'][0], '{:.1f}')} (p90 {_f(summary['days']['16'][1], '{:.1f}')}); "
              f"--time {summary['time_limit_h']} h.", ""]
    prov = ""
    if not step3:
        try:
            prov = _provisional(nas, gj)
        except Exception as e:  # noqa: BLE001
            prov = f"(provisional estimate unavailable: {e})"
    L += ["## STEP 3a: bridge cells, Denali half", ""]
    if step3:
        L += ["What: timestral-123m × {mitbih, electricity_h} × {head, LoRA, full} × 4096 × seeds 0–2, real protocol, "
              "results under `$NAS_ROOT/bridge/denali/` (executor `tsfm_adapt.runner.bridge`).", "",
              "```bash", [x for x in step3["bridge"].splitlines() if _is_sbatch(x)][0], "```", "",
              step3["bridge"].splitlines()[0], "",
              "Then on markov-2 (validation-based g only; pass = |Δg| ≤ 0.005 per cell and mean signed Δg within ±0.002):", "",
              "```bash", f"{M}.bridge compare   # -> $NAS_ROOT/bridge/BRIDGE_REPORT.md", "```", ""]
    else:
        L += ["(generated by STEP 2 finalize)", "", prov.split("\n")[0], ""]
    L += ["## STEP 3b: grid (Denali)", ""]
    if step3:
        L += ["Before: bridge compare PASS (or your decision), and the markov-2 bridge half moved out of `results/`:", "",
              "```bash", f"{M}.bridge relocate          # dry run: lists the moves", f"{M}.bridge relocate --apply  # needs your OK", "```", "",
              "What: 13 models, one array in priority order (4096 → 32768 → 512 → 64; Part 2 full FT first within a budget), %16.", "",
              "```bash", [x for x in step3["grid"].splitlines() if _is_sbatch(x)][0], "```", "",
              step3["grid"].splitlines()[0], "",
              "Check daily (markov-2): the monitor's report; `" + f"{M}.submit status {names['grid']}" + "`.", "",
              "Resubmit unfinished tasks (prints one Denali line naming only those indices):", "", "```bash",
              f"{M}.submit resubmit {names['grid']}", "```", "",
              "fp32 follow-ups (§4.3, M10; prints a new submission's Denali line):", "", "```bash",
              f"{M}.submit followup {names['grid']}", "```", ""]
    else:
        L += ["(generated by STEP 2 finalize)", "", prov.split("\n")[-1], ""]
    md = "\n".join(L) + "\n"
    out = nas.root / "denali" / "COMMANDS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    rc = repo_copy or Path(__file__).resolve().parents[3] / "docs" / "DENALI_COMMANDS.md"
    try:
        rc.write_text(md)
    except OSError:
        pass
    return md


def _provisional(nas, gj: dict) -> str:
    """Before the Pro 6000 is measured: bridge and grid cost from the A5000 cost model (CLUSTER_SPEED 1 = an upper
    bound if the Pro 6000 is faster). Two lines: bridge, grid."""
    from tsfm_adapt.runner import bridge as br
    from tsfm_adapt.runner import bundles as bd
    from tsfm_adapt.runner import costmodel as cm
    rel_dir = nas.release(gj["release"])
    ds = cm.load_datasets(rel_dir / "data" / "datasets.csv")
    usd = 0.62
    bt = bd.pack(br.cells(), ds, "denali", 12 * 3600)
    cells = denali_cells(ds)
    tasks = pack_grid(cells, ds, 23 * 3600)
    be, bw = sum(t.expected_s for t in bt) / 3600, sum(t.worst_s for t in bt) / 3600
    ge, gw = sum(t.expected_s for t in tasks) / 3600, sum(t.worst_s for t in tasks) / 3600
    return (f"Provisional (A5000 cost model, before the Pro 6000 is measured): 6 cells, expected {be:.1f} GPU-h (${be * usd:.0f}), "
            f"worst {bw:.1f} GPU-h. Check before 3b: `bridge compare` PASS.\n"
            f"Provisional (A5000 cost model, upper bound if the Pro 6000 is faster): {len(cells)} cells, expected {ge:,.0f} GPU-h "
            f"(${ge * usd:,.0f}), worst {gw:,.0f} GPU-h (${gw * usd:,.0f}); at 16 GPUs ≈ {makespan([t.expected_s for t in tasks], 16) / 86400:.1f} days. "
            "Check before: gates all PASS, report read, eval batches applied in a new release, bridge relocated.")


def commands_only(a) -> int:
    nas = _nas()
    gj = json.loads((nas.jobs / a.gates / "gates.json").read_text())
    print(write_commands(nas, gates=a.gates, gj=gj))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("report")
    p.add_argument("--gates", required=True)
    p = sp.add_parser("apply-eval")
    p.add_argument("--yaml", default=str(Path(__file__).resolve().parents[3] / "configs" / "protocol_microbatch.yaml"))
    p = sp.add_parser("finalize")
    p.add_argument("--gates", required=True)
    p.add_argument("--release", required=True)
    p.add_argument("--time", type=int, default=None, help="hours; default from the worst cell (0.7 rule)")
    p.add_argument("--throttle", type=int, default=16)
    p.add_argument("--accept-eval-mismatch", action="store_true")
    p.add_argument("--grid-only", action="store_true", help="keep the existing bridge submission; write only the grid")
    p.add_argument("--allow-missing-release", action="store_true", help="tests only")
    p.add_argument("--tables-dst", default="", help="tests only (default: the repo's runner/tables, committed by the lead)")
    p = sp.add_parser("commands")
    p.add_argument("--gates", required=True)
    a = ap.parse_args(argv)
    return {"report": report, "apply-eval": apply_eval, "finalize": finalize, "commands": commands_only}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
