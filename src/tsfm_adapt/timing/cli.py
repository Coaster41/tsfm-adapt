"""Timing entrypoint: ``python -m tsfm_adapt.timing.cli {smoke,micro,ft,arima} CONFIG``.

Both phases expand their config into an ordered task list and run as a pool of
identical workers (one per GPU, e.g. a Slurm array). A worker claims the next task by
atomically creating ``<out>/claims/<task>``; each finished task writes
``<out>/rows/<task>.parquet``. Rerunning skips tasks with rows; ``--reclaim`` first
removes claims without rows (tasks a killed job left unfinished).
"""

from __future__ import annotations

import argparse
import itertools
import os
import traceback
from pathlib import Path

import pandas as pd
import torch
import yaml

from tsfm_adapt.data.gift import GiftDataset
from tsfm_adapt.finetune.loop import FTConfig
from tsfm_adapt.models import load_adapter
from tsfm_adapt.timing import micro, realistic, smoke
from tsfm_adapt.timing.env import snapshot


def micro_tasks(cfg: dict) -> list[dict]:
    return [{"id": f"A__{m}", "model": m} for m in cfg["models"]]


def ft_tasks(cfg: dict) -> list[dict]:
    """Dataset-major order: all models on the first dataset first, so cutting the
    run short drops datasets, not models."""
    tasks = []
    for d in cfg["datasets"]:
        for budget, model, method in itertools.product(d["budgets"], cfg["models"], cfg["methods"]):
            if model in cfg.get("full_only", []) and method != "full":
                continue
            tid = f"B__{d['name'].replace('/', '-')}__{d['term']}__{budget}__{model}__{method}"
            tasks.append({"id": tid, "model": model, "method": method, "dataset": d, "budget": budget})
    return tasks


def run_micro(task: dict, cfg: dict, device: torch.device) -> list[dict]:
    settings = [micro.Setting(**s) for s in cfg["settings"]]
    return micro.run_model(
        lambda: load_adapter(task["model"], device), cfg["methods"], settings,
        cfg["batch_sizes"], cfg["warmup"], cfg["measure"], cfg["fp32_batch_size"],
        cfg["max_batch_cap"], cfg["lora_rank"],
    )


def run_ft(task: dict, cfg: dict, device: torch.device) -> list[dict]:
    d = task["dataset"]
    if cfg.get("lr_from_grid"):  # round 3: the protocol's grid centre (configs/lr_grid.yaml)
        from tsfm_adapt.protocol.common import load_lr_grid

        lr = load_lr_grid()[task["model"]][task["method"]]["centre"]
    else:
        lr = cfg.get("lr_override", {}).get(task["model"], cfg["lr"])[task["method"]]
    ft = FTConfig(method=task["method"], **cfg["ft"], lr=lr)
    horizon = GiftDataset(d["name"], d["term"]).prediction_length
    row = realistic.run(
        lambda: load_adapter(task["model"], device, context_length=d["context_length"], horizon=horizon),
        d["name"], d["term"], d["context_length"], task["budget"], ft, cfg["max_test_windows"],
    )
    return [row]


def smoke_tasks(cfg: dict) -> list[dict]:
    return [{"id": f"S__{m}", "model": m} for m in cfg["models"]]


def run_smoke(task: dict, cfg: dict, device: torch.device) -> list[dict]:
    return smoke.run(lambda: load_adapter(task["model"], device), cfg["datasets"],
                     cfg["steps"], cfg["max_test_windows"])


def arima_tasks(cfg: dict) -> list[dict]:
    return [{"id": f"C__{d['name'].replace('/', '-')}__{d['term']}", "model": "autoarima", "dataset": d}
            for d in cfg["datasets"]]


def run_arima(task: dict, cfg: dict, device: torch.device) -> list[dict]:
    d = task["dataset"]
    return [realistic.run_arima(d["name"], d["term"], d["context_length"],
                                cfg["arima_windows"], cfg["arima_processes"])]


from tsfm_adapt.protocol.phases import PHASES as R3_PHASES  # noqa: E402
from tsfm_adapt.protocol.diag4096 import diag_tasks, run_diag  # noqa: E402

PHASES = {
    **R3_PHASES,
    "diag4096": (diag_tasks, run_diag),
    "micro": (micro_tasks, run_micro),
    "ft": (ft_tasks, run_ft),
    "arima": (arima_tasks, run_arima),
    "smoke": (smoke_tasks, run_smoke),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=PHASES)
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default=None, help="substring filter on task ids")
    ap.add_argument("--reclaim", action="store_true")
    ap.add_argument("--list", action="store_true", help="print task ids and exit")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    expand, execute = PHASES[args.phase]
    tasks = [t for t in expand(cfg) if args.only is None or args.only in t["id"]]
    if args.list:
        print("\n".join(t["id"] for t in tasks))
        return
    claims, rows_dir = args.out / "claims", args.out / "rows"
    claims.mkdir(parents=True, exist_ok=True)
    rows_dir.mkdir(parents=True, exist_ok=True)
    if args.reclaim:
        for c in claims.iterdir():
            if not (rows_dir / f"{c.name}.parquet").exists():
                c.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("DATALOADER_WORKERS", cfg.get("ft", {}).get("num_workers", 0)))
    env = snapshot(device, workers)
    for task in tasks:
        if (rows_dir / f"{task['id']}.parquet").exists():
            continue
        try:
            fd = os.open(claims / task["id"], os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, env["slurm_job_id"].encode())
        os.close(fd)
        print(f"[{env['gpu_index']}] {task['id']}", flush=True)
        try:
            rows = execute(task, cfg, device)
            for r in rows:
                r["status"] = r.get("status", "ok")
        except Exception as e:
            traceback.print_exc()
            rows = [{"model": task["model"], "method": task.get("method", ""),
                     "status": f"error: {type(e).__name__}: {e}"[:500]}]
        finally:
            torch.cuda.empty_cache()
        df = pd.DataFrame([{"task_id": task["id"], **env, **r} for r in rows])
        df.to_parquet(rows_dir / f"{task['id']}.parquet", index=False)


if __name__ == "__main__":
    main()
