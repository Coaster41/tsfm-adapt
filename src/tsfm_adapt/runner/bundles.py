"""Bundle generator (D1, D2, D4): cells -> fixed array tasks, worst case <= 0.7 x --time.

A **submission** is one sbatch array. Its directory on the NAS (CONTRACTS §5: infra's format):

    $NAS_ROOT/jobs/<submission>/submission.json   cluster, release, image, sbatch settings, totals
                               /tasks.json        [{task, cells: [CellSpec.to_dict()], models, datasets,
                                                    worst_s, expected_s}]  -- task index = SLURM_ARRAY_TASK_ID
                               /jobids.txt        appended by Coen's sbatch line (`--parsable | tee -a`)
                               /logs/%A_%a.out    Slurm stdout/stderr
                               /followups/        fp32 follow-up cells reported by the executor (§4.3)

Packing: cells are grouped by model (one model staged per task), sorted by worst-case seconds (largest
first) and placed first-fit into tasks of capacity ``frac x time_limit``. A task pays its node staging
once and ZS once per (model, dataset) it contains. Order of tasks = D4 priority (budget 4096 -> 32768 ->
512 -> 64, Part 2 models' full FT first) so low array indices start first.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from tsfm_adapt.contracts.runspec import METHODS, CellSpec
from tsfm_adapt.runner import costmodel as cm
from tsfm_adapt.runner.hfcache import PART2

BUDGET_PRIORITY = {4096: 0, 32768: 1, 512: 2, 64: 3}
CAPACITY_FRAC = 0.7


@dataclass
class Task:
    task: int
    cells: list[CellSpec] = field(default_factory=list)
    worst_s: float = cm.TASK_OVERHEAD_S
    expected_s: float = cm.TASK_OVERHEAD_S
    zs_done: set = field(default_factory=set)

    def to_dict(self) -> dict:
        return {"task": self.task, "cells": [c.to_dict() for c in self.cells],
                "models": sorted({c.model for c in self.cells}), "datasets": sorted({c.dataset for c in self.cells}),
                "worst_s": round(self.worst_s, 1), "expected_s": round(self.expected_s, 1)}


def build_cells(models, datasets: dict[str, cm.DatasetInfo], methods=METHODS, budgets=(64, 512, 4096, 32768),
                precision: str = "bf16") -> list[CellSpec]:
    """All main-grid cells for these models x datasets, honouring each dataset's budgets_run (hold-out: 4096)."""
    cells = []
    for m in models:
        for d, info in datasets.items():
            for b in budgets:
                if b in info.budgets:
                    cells += [CellSpec(m, d, meth, b, precision) for meth in methods]
    return cells


def priority(c: CellSpec) -> tuple:
    return (BUDGET_PRIORITY[c.budget], not (c.model in PART2 and c.method == "full"), c.model, c.dataset, c.method)


def pack(cells: list[CellSpec], datasets: dict[str, cm.DatasetInfo], cluster: str, time_limit_s: float,
         frac: float = CAPACITY_FRAC, slowdown: float = 1.0) -> list[Task]:
    """slowdown: wall-time factor of one task when ``pack`` tasks share a GPU (GPU packing, markov-2);
    a task's worst case times the slowdown must fit in frac x time limit."""
    cap = frac * time_limit_s / slowdown
    by_model: dict[str, list[CellSpec]] = {}
    for c in cells:
        by_model.setdefault(c.model, []).append(c)
    tasks: list[Task] = []
    for m in sorted(by_model, key=lambda m: min(priority(c) for c in by_model[m])):
        group = by_model[m]
        cost = {c: (cm.cell_seconds(c, datasets[c.dataset], worst=True, cluster=cluster, include_zs=False),
                    cm.cell_seconds(c, datasets[c.dataset], worst=False, cluster=cluster, include_zs=False))
                for c in group}
        zs = {d: cm.zs_seconds(m, datasets[d], cluster) for d in {c.dataset for c in group}}
        mine: list[Task] = []
        for c in sorted(group, key=lambda c: (BUDGET_PRIORITY[c.budget], -cost[c][0])):
            w, e = cost[c]
            for t in mine:
                extra = 0.0 if c.dataset in t.zs_done else zs[c.dataset]
                if t.worst_s + w + extra <= cap:
                    break
            else:
                t = Task(len(tasks) + len(mine))
                mine.append(t)
                extra = zs[c.dataset]
                if t.worst_s + w + extra > cap:
                    raise ValueError(f"{c.cell_id}: worst case {(w + extra) / 3600:.1f} h alone exceeds "
                                     f"{frac} x {time_limit_s / 3600:.1f} h; raise --time" + (f" (packing slowdown {slowdown:g})" if slowdown != 1 else ""))
            t.cells.append(c)
            t.worst_s += w + extra
            t.expected_s += e + extra
            t.zs_done.add(c.dataset)
        tasks += mine
    for i, t in enumerate(tasks):
        t.task = i
        t.cells.sort(key=priority)
    return tasks


def current_image(envs: Path, cluster: str) -> tuple[str, str]:
    """(image name, its sha256) for new submissions on ``cluster``.

    markov-2 (and any other cluster): ``envs/CURRENT``, exactly as before. Denali: ``envs/CURRENT.denali`` when
    it exists (12-18, Coen: a Denali-only image with the newer cuBLAS; docs/DENALI_GPU_NOTES.md), else
    ``envs/CURRENT``. The sha256 is always read from the sidecar of the image actually named, never from the
    pointer. Written submissions keep their recorded image: resubmit/followup read ``sub["image"]``."""
    ptr = envs / "CURRENT.denali" if cluster == "denali" and (envs / "CURRENT.denali").exists() else envs / "CURRENT"
    image = ptr.read_text().strip()
    return image, image_sha256(envs, image)


def image_sha256(envs: Path, image: str) -> str:
    return json.loads((envs / image.replace(".sif", ".json")).read_text())["sha256"]


def write_submission(jobs_root: Path, name: str, *, cluster: str, tasks: list[Task], release: str, image: str,
                     image_sha256: str, time_limit_s: int, throttle: int, usd_per_gpu_h: float | None,
                     note: str = "", pack: int = 1, pack_slowdown: float = 1.0, low_throttle: int = 0,
                     executor_module: str = "", template: str = "") -> Path:
    """pack > 1: array element e runs tasks e*pack .. e*pack+pack-1 as separate runner processes on one GPU
    (markov-2 GPU packing); GPU-hours are then task seconds x slowdown / pack."""
    d = Path(jobs_root) / name
    if (d / "submission.json").exists():
        raise FileExistsError(f"{d} exists; submissions are immutable (resubmit instead)")
    (d / "logs").mkdir(parents=True, exist_ok=True)
    (d / "followups").mkdir(exist_ok=True)
    if pack < 1 or pack_slowdown < 1:
        raise ValueError("pack >= 1 and pack_slowdown >= 1")
    g = pack_slowdown / pack  # GPU-seconds per task-second
    worst_h = sum(t.worst_s for t in tasks) / 3600 * g
    exp_h = sum(t.expected_s for t in tasks) / 3600 * g
    sub = {
        "submission": name, "cluster": cluster, "release": release, "image": image, "image_sha256": image_sha256,
        "time_limit_s": int(time_limit_s), "throttle": int(throttle), "n_tasks": len(tasks),
        "n_cells": sum(len(t.cells) for t in tasks), "capacity_frac": CAPACITY_FRAC,
        "gpu_hours_worst": round(worst_h, 1), "gpu_hours_expected": round(exp_h, 1),
        "usd_per_gpu_h": usd_per_gpu_h,
        "usd_expected": None if usd_per_gpu_h is None else round(exp_h * usd_per_gpu_h, 2),
        "cluster_speed": cm.CLUSTER_SPEED[cluster], "note": note,
        "pack": int(pack), "pack_slowdown": float(pack_slowdown), "n_elements": -(-len(tasks) // int(pack)),
        "low_throttle": int(low_throttle),  # markov2: low.p elements at once besides datalab.p (0 = none)
    }
    if executor_module:  # e.g. tsfm_adapt.runner.bridge: exported by every submit/resubmit/followup line
        sub["executor_module"] = executor_module
    if template:  # sbatch script in scripts/slurm/ (default: the cluster's grid script, submit.TEMPLATE)
        sub["template"] = template
    _atomic_json(d / "tasks.json", [t.to_dict() for t in tasks])
    _atomic_json(d / "submission.json", sub)  # last: its presence means the submission is complete
    return d


def read_submission(jobs_root: Path, name: str) -> tuple[dict, list[dict]]:
    d = Path(jobs_root) / name
    return json.loads((d / "submission.json").read_text()), json.loads((d / "tasks.json").read_text())


def _atomic_json(p: Path, obj) -> None:
    tmp = p.with_name(f".{p.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False))
    os.replace(tmp, p)
