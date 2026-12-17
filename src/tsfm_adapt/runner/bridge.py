"""Bridge cells (spec §5.6, R4-E19; DENALI_COMMANDS 3a): timestral-123m x {mitbih, electricity_h} x 3 methods
x 4096 x seeds 0-2 on both GPU types.

* Executor module (``TSFM_EXECUTOR_MODULE=tsfm_adapt.runner.bridge``): the real executor and the real protocol
  (no schedule override), with results and attempt markers under ``$NAS_ROOT/bridge/<cluster>/`` so the
  bridge copy never shares run IDs with the main grid (one model = one GPU type in ``results/``).
* ``compare``: per cell, g on **validation** = ln(val_loss_step0) - ln(ft_effect_val_loss) from the run
  records (valsub), mean over seeds 0-2 at the cell's selected LR, per cluster; pass if |Δg| <= 0.005 for
  every cell and the mean signed Δg is within ±0.002. Status/validation fields only (§9.4): the spec's g is
  test-based (§2.6); test g is not computed here (stage-2 tag first).
* ``relocate``: move the markov-2 half that ran into the main ``results/`` (bridge-m2b, 12-17) to
  ``$NAS_ROOT/bridge/markov2/`` (runs, sealed forecasts, ΔW/adapters, attempt markers). Dry run unless
  ``--apply``. Must run before the Denali grid reaches timestral-123m (else the Denali runs hit markov-2 DONEs
  of the same run IDs -> .dup alarms and a mixed-hardware model).

    python -m tsfm_adapt.runner.bridge compare [--out $NAS_ROOT/bridge/BRIDGE_REPORT.md]
    python -m tsfm_adapt.runner.bridge relocate [--apply]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from tsfm_adapt.runner import executor as _real

MODEL = "timestral-123m"
DATASETS = ("mitbih", "electricity_h")
BUDGET = 4096
TOL_CELL, TOL_MEAN = 0.005, 0.002

make_heartbeat = _real.make_heartbeat
execute_cell = _real.execute_cell


def bridge_root(nas_root: Path, cluster: str) -> Path:
    return Path(nas_root) / "bridge" / cluster


def make_context(*, results_root: Path, status_root: Path, nas_root: Path, cluster: str, code_hash: str,
                 image_hash: str, heartbeat, packed: bool = False):
    from tsfm_adapt.settings import get_settings
    root = bridge_root(get_settings().nas.root, cluster)
    return _real.make_context(results_root=root / "results", status_root=root / "status", nas_root=nas_root,
                              cluster=cluster, code_hash=code_hash, image_hash=image_hash, heartbeat=heartbeat,
                              packed=packed)


def cells():
    from tsfm_adapt.contracts.runspec import CellSpec
    from tsfm_adapt.finetune import protocol as P
    return [CellSpec(MODEL, d, m, BUDGET, P.cell_precision(MODEL, m)) for d in DATASETS for m in ("full", "head", "lora")]


# ------------------------------------------------------------------------------------------ compare
def _cell_g(results: Path, cell) -> dict:
    from tsfm_adapt.contracts import outputs as out
    sel = [lr for lr in cell.row["lr_mults"] if out.read_done(out.run_dir(results, cell.seed_runs(lr)[0])) is not None]
    if len(sel) != 1:
        return {"status": "incomplete", "selected_lr": sel}
    runs = [r for r in cell.sweep_runs() if r.lr_mult == sel[0]] + cell.seed_runs(sel[0])
    gs, rows = [], []
    for r in runs:
        p = out.run_dir(results, r) / "record.json"
        if not p.exists():
            return {"status": "incomplete", "selected_lr": sel[0], "missing": r.run_id}
        rec = json.loads(p.read_text())
        row = {k: rec.get(k) for k in ("run_id", "status", "cluster", "gpu_name", "steps_run", "cap_hit",
                                       "val_loss_step0", "ft_effect_val_loss", "code_hash")}
        if rec["status"] == "ok" and rec["val_loss_step0"] and rec["ft_effect_val_loss"]:
            row["g_val"] = math.log(rec["val_loss_step0"]) - math.log(rec["ft_effect_val_loss"])
            gs.append(row["g_val"])
        rows.append(row)
    return {"status": "ok" if len(gs) == len(runs) else "diverged_runs", "selected_lr": sel[0],
            "g_val": sum(gs) / len(gs) if gs else None, "runs": rows}


def compare(nas_root: Path) -> dict:
    """markov-2 half: bridge/markov2/results if relocated, else the main results root (cluster from records)."""
    m2 = bridge_root(nas_root, "markov2") / "results"
    if not (m2 / "runs").exists():
        m2 = Path(nas_root) / "results"
    dn = bridge_root(nas_root, "denali") / "results"
    out_rows, deltas = [], []
    for c in cells():
        a, b = _cell_g(m2, c), _cell_g(dn, c)
        r = {"cell": c.cell_id, "markov2": a, "denali": b}
        if a.get("g_val") is not None and b.get("g_val") is not None:
            r["delta_g_val"] = b["g_val"] - a["g_val"]
            r["pass"] = abs(r["delta_g_val"]) <= TOL_CELL
            deltas.append(r["delta_g_val"])
        else:
            r["pass"] = False
        out_rows.append(r)
    mean = sum(deltas) / len(deltas) if deltas else None
    complete = len(deltas) == len(out_rows)
    return {"metric": "g on validation (valsub): ln(val_loss_step0) - ln(ft_effect_val_loss), mean of seeds 0-2 at the selected LR",
            "tolerance": {"cell_abs": TOL_CELL, "mean_signed": TOL_MEAN}, "cells": out_rows, "mean_signed_delta": mean,
            "complete": complete, "markov2_root": str(m2), "denali_root": str(dn),
            "pass": complete and all(r["pass"] for r in out_rows) and mean is not None and abs(mean) <= TOL_MEAN}


def _fmt(v) -> str:
    return "–" if v is None else f"{v:+.4f}"


def compare_md(res: dict) -> str:
    L = ["# Bridge cells: markov-2 (A5000) vs Denali (Pro 6000)", "",
         f"Metric: {res['metric']}. Status/validation fields only; no test metric read. "
         f"The spec's g (§2.6) is on test: it is not computed before the stage-2 tag.", "",
         f"**Overall: {'PASS' if res['pass'] else 'FAIL / incomplete'}**; mean signed Δg = "
         f"{_fmt(res['mean_signed_delta'])} (tolerance ±{res['tolerance']['mean_signed']}); per cell |Δg| ≤ {res['tolerance']['cell_abs']}.", "",
         "| cell | LR m2 | LR denali | g m2 | g denali | Δg | pass |", "|---|---|---|---|---|---|---|"]
    f = _fmt
    for r in res["cells"]:
        a, b = r["markov2"], r["denali"]
        L.append(f"| {r['cell']} | {a.get('selected_lr')} | {b.get('selected_lr')} | {f(a.get('g_val'))} | "
                 f"{f(b.get('g_val'))} | {f(r.get('delta_g_val'))} | {'yes' if r['pass'] else 'NO'} |")
    L += ["", f"Roots: markov-2 `{res['markov2_root']}`, Denali `{res['denali_root']}`."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------- relocate
def relocate(nas_root: Path, apply: bool) -> list[tuple[str, str]]:
    """Moves (os.rename, same NAS file system) every main-root output of the bridge runs that a markov-2 job
    wrote: run dirs whose DONE says cluster markov2, their sealed forecast dirs, ΔW/adapter dirs and attempt
    markers. Writes bridge/markov2/RELOCATED.json (old -> new) when applied."""
    from tsfm_adapt.contracts import outputs as out
    from tsfm_adapt.contracts.runspec import zs_run
    from tsfm_adapt.finetune import protocol as P
    nas_root = Path(nas_root)
    src, dst = nas_root / "results", bridge_root(nas_root, "markov2") / "results"
    specs = []
    for c in cells():
        specs += list(c.sweep_runs()) + [r for lr in c.row["lr_mults"] for r in c.seed_runs(lr)]
    for d in DATASETS:
        specs += [zs_run(MODEL, d, "bf16"), zs_run(MODEL, d, P.cell_precision(MODEL, "zs"), role="zs_l1")]
    moves = []
    for r in specs:
        rd = out.run_dir(src, r)
        dn = out.read_done(rd)
        if dn is None or dn.get("cluster") != "markov2":
            continue
        moves.append((rd, out.run_dir(dst, r)))
        for area in ("deltaw", "adapters"):
            p = src / area / r.model / r.dataset / r.run_id
            if p.exists():
                moves.append((p, dst / area / r.model / r.dataset / r.run_id))
        for root in ("unseen_dev", "holdout"):
            p = src / "sealed" / root / "forecasts" / r.model / r.dataset / r.run_id
            if p.exists():
                moves.append((p, dst / "sealed" / root / "forecasts" / r.model / r.dataset / r.run_id))
        p = nas_root / "status" / "attempts" / r.run_id
        if p.exists():
            moves.append((p, bridge_root(nas_root, "markov2") / "status" / "attempts" / r.run_id))
    if apply:
        done = []
        for a, b in moves:
            if b.exists():
                raise SystemExit(f"target exists: {b}")
            b.parent.mkdir(parents=True, exist_ok=True)
            os.rename(a, b)
            done.append((str(a), str(b)))
        log = bridge_root(nas_root, "markov2") / "RELOCATED.json"
        prev = json.loads(log.read_text()) if log.exists() else []
        log.write_text(json.dumps(prev + done, indent=1))
    return [(str(a), str(b)) for a, b in moves]


def main(argv=None) -> int:
    from tsfm_adapt.settings import get_settings
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("compare")
    p.add_argument("--out", type=Path, default=None)
    p = sp.add_parser("relocate")
    p.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    nas = get_settings().nas.root
    if a.cmd == "compare":
        res = compare(nas)
        md = compare_md(res)
        out_md = a.out or (nas / "bridge" / "BRIDGE_REPORT.md")
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md)
        out_md.with_suffix(".json").write_text(json.dumps(res, indent=1))
        print(md)
        return 0 if res["pass"] else 1
    moves = relocate(nas, a.apply)
    for x, y in moves:
        print(f"{'moved' if a.apply else 'would move'} {x} -> {y}")
    print(f"# {len(moves)} paths {'moved' if a.apply else '(dry run; add --apply)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
