"""Pre-freeze diagnostic ``diag4096`` (LR grid at budget 4096, step cap, window coverage).

A separate loop (``finetune_diag``) so the frozen pilot loop (``finetune.loop.finetune``) is not
touched. It reuses the frozen building blocks (``_train_step``, ``val_loss``, ``Chunker``,
``scaled_pinball`` via ``val_loss``, ``apply_method``) and copies the outer loop of ``finetune``
line for line, with three additions:

* **Sampler** (protocol v5 §5.2): each step draws ``batch_size`` window indices *with
  replacement* from the seed's budget draw, from ``default_rng(sha256 key)`` with the v5 key
  ``{model}|{dataset}|{method}|{budget}|{lr_idx}|{seed}|train`` (§1.2). ``sampler="pilot"``
  instead uses the pilot's shuffled DataLoader; with it, the loop reproduces ``finetune``
  exactly (``tests/test_diag4096.py``).
* **Index stream** (§3.5): the sampled indices of every step are returned (and saved), so
  coverage can be computed up to any checkpoint.
* **Cap snapshots**: for each cap c in ``caps`` the best-so-far post-step-0 checkpoint after the
  evaluation at step c (weights on CPU, step, val loss). This is exactly what a run with
  ``max_steps = c`` would have returned: same RNG stream, same evaluations up to c, and a run
  stopped at c evaluates at c (c is a multiple of ``eval_every``). If the run stops or diverges
  before c, the cap result is the final result.

Divergence and precision rules are the pilot's: non-finite loss/grad/val, or training-loss EMA >
``diverge_factor`` x its value at step 10. There is no fp32 fallback (the pilot had none;
FlowState always trains in fp32 inside its adapter).
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tsfm_adapt.settings import REPO_ROOT

from tsfm_adapt.data.windows import Windows
from tsfm_adapt.finetune.loop import Chunker, FTResult, _loader, _sync, _train_step, val_loss
from tsfm_adapt.finetune.methods import apply_method
from tsfm_adapt.protocol.common import Data, Task, free, is_task_shaped, load_lr_grid, make_adapter, test_metrics
from tsfm_adapt.timing.env import SharingMonitor

LR_MULTS = (1 / 16, 1 / 4, 1.0, 4.0, 16.0)  # 5-point grid; lr_idx is the index into this tuple


def v5_seed(key: str) -> int:
    """Protocol v5 §1.2: first 16 hex digits of sha256(key)."""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)


@dataclass
class DiagConfig:
    method: str
    lr: float
    seed: int = 0
    sampler: str = "replacement"  # or "pilot"
    sampler_seed: int = 0  # v5_seed of the training-sampler key (replacement sampler)
    max_steps: int = 10000
    caps: tuple = (2000, 5000)
    batch_size: int = 32
    eval_every: int = 25
    patience: int = 6
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    lora_rank: int = 8
    bf16: bool = True
    num_workers: int = 0
    eval_batch_size: int = 128
    diverge_factor: float = 5.0
    ema_beta: float = 0.9
    dead_param_steps: int = 5
    early_stopping: bool = True  # False: run to max_steps (Arms B/C; patience emulated offline)


@dataclass
class CapSnap:
    cap: int
    steps: int
    best_step: int
    best_val: float
    diverged: bool
    early_stopped: bool
    state: dict | None = field(default=None, repr=False)  # CPU copy of the trainable params


class _ReplacementSampler:
    def __init__(self, train: Windows, batch_size: int, seed: int):
        self.train, self.bs = train, batch_size
        self.rng = np.random.default_rng(seed)
        self.stream: list[np.ndarray] = []

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self.rng.integers(0, len(self.train), self.bs)
        self.stream.append(idx.astype(np.int64))
        cs, ys = zip(*(self.train.get(int(i)) for i in idx))
        return torch.from_numpy(np.stack(cs)), torch.from_numpy(np.stack(ys))


class _PilotSampler:
    def __init__(self, train: Windows, batch_size: int, seed: int, workers: int):
        self.loader = _loader(train, batch_size, True, workers, seed)
        self.it = iter(self.loader)
        self.stream: list[np.ndarray] = []  # not logged in pilot mode

    def next(self):
        try:
            return next(self.it)
        except StopIteration:
            self.it = iter(self.loader)
            return next(self.it)


def finetune_diag(adapter, train: Windows, val: Windows, cfg: DiagConfig) -> tuple[FTResult, dict, np.ndarray]:
    """Fine-tune in place (module ends with the final ft_effect weights).
    Returns (result, {cap: CapSnap}, index stream [steps, batch])."""
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    device = adapter.device
    params = apply_method(adapter, cfg.method, cfg.lora_rank)
    named_trainable = [(n, p) for n, p in adapter.module.named_parameters() if p.requires_grad]
    trainable = [p for _, p in named_trainable]
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    levels = torch.tensor(adapter.quantile_levels, device=device)
    horizon = train.prediction_length
    sampler = (_ReplacementSampler(train, cfg.batch_size, cfg.sampler_seed) if cfg.sampler == "replacement"
               else _PilotSampler(train, cfg.batch_size, cfg.seed, cfg.num_workers))
    val_loader = _loader(val, cfg.eval_batch_size, False, cfg.num_workers, cfg.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()
    compute_s = data_s = val_s = 0.0
    train_chunks, eval_chunks = Chunker(cfg.batch_size), Chunker(cfg.eval_batch_size)

    def run_val(step: int, ema: float) -> dict:
        nonlocal val_s
        t0 = time.perf_counter()
        rec = {"step": step, "val": val_loss(adapter, val_loader, horizon, cfg.bf16, eval_chunks), "train_ema": ema}
        _sync(device)
        val_s += time.perf_counter() - t0
        return rec

    def snapshot() -> dict[str, torch.Tensor]:
        return {n: p.detach().clone() for n, p in named_trainable}

    zs_state = snapshot()
    history = [run_val(0, math.nan)]
    zs = history[0]["val"]
    best, best_step, best_state = math.inf, 0, None
    bad, step, stopped, diverged, reason = 0, 0, False, not math.isfinite(zs), ""
    if diverged:
        reason = "non-finite ZS val loss"
    ema = ema0 = math.nan
    ever_grad = {n: False for n, _ in named_trainable}
    snaps: dict[int, CapSnap] = {}

    def take(cap: int) -> None:
        st = None if best_state is None else {n: t.detach().to("cpu", copy=True) for n, t in best_state.items()}
        snaps[cap] = CapSnap(cap, step, best_step, best, diverged, stopped, st)

    adapter.module.train()
    while step < cfg.max_steps and not diverged:
        t0 = time.perf_counter()
        ctx, y = sampler.next()
        t1 = time.perf_counter()
        ctx, y = ctx.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss, norm = _train_step(adapter, opt, trainable, ctx, y, levels, horizon, cfg, train_chunks)
        if step < cfg.dead_param_steps:
            for n, p in named_trainable:
                if not ever_grad[n] and p.grad is not None and bool(p.grad.abs().sum() > 0):
                    ever_grad[n] = True
        _sync(device)
        t2 = time.perf_counter()
        data_s += t1 - t0
        compute_s += t2 - t1
        step += 1
        if not (math.isfinite(loss) and math.isfinite(norm)):
            diverged, reason = True, f"non-finite train loss/grad at step {step}"
            break
        ema = loss if math.isnan(ema) else cfg.ema_beta * ema + (1 - cfg.ema_beta) * loss
        if step == min(10, cfg.max_steps):
            ema0 = ema
        if not math.isnan(ema0) and ema > cfg.diverge_factor * ema0:
            diverged, reason = True, f"train EMA {ema:.3g} > {cfg.diverge_factor} x initial {ema0:.3g} at step {step}"
        if step % cfg.eval_every == 0 or step == cfg.max_steps or diverged:
            rec = run_val(step, ema)
            history.append(rec)
            adapter.module.train()
            v = rec["val"]
            if not math.isfinite(v):
                diverged, reason = True, f"non-finite val loss at step {step}"
                break
            if v < best:
                best, best_step, bad = v, step, 0
                best_state = snapshot()
            else:
                bad += 1
                if cfg.early_stopping and bad >= cfg.patience:
                    stopped = True
            if step in cfg.caps and not diverged:
                take(step)
            if stopped:
                break
    for cap in cfg.caps:  # ended (stopped / diverged / max_steps) before this cap: cap result = final
        if cap not in snaps:
            take(cap)
    with torch.no_grad():
        named = dict(adapter.module.named_parameters())
        for n, p in (best_state or zs_state).items():
            named[n].copy_(p)
    _sync(device)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
    dead = [n for n, ok in ever_grad.items() if not ok] if step else []
    res = FTResult(
        params=params, steps=step, best_step=best_step, deployed_step=best_step if best < zs else 0,
        early_stopped=stopped, diverged=diverged, diverge_reason=reason,
        zs_val_loss=zs, best_val_loss=best, deployed_val_loss=min(best, zs),
        wall_s=time.perf_counter() - t_start, compute_s=compute_s, data_s=data_s, val_s=val_s,
        n_evals=len(history), peak_mem_mb=peak, train_micro_batch=train_chunks.size,
        eval_micro_batch=eval_chunks.size, final_train_ema=ema,
        dead_params=dead, dead_param_count=sum(p.numel() for n, p in named_trainable if n in set(dead)),
        history=history,
    )
    stream = np.stack(sampler.stream) if sampler.stream else np.zeros((0, cfg.batch_size), np.int64)
    return res, snaps, stream


# ---------------------------------------------------------------- phase

def _dkey(name: str) -> str:
    """Dataset key used in v5 seed strings: 'custom:ecg' -> 'ecg', 'electricity/H' -> 'electricity/H'."""
    return name.replace("custom:", "")


def entities(data: Data) -> np.ndarray:
    """Entity id per series: MIT-BIH record for ecg (6 series per record), the series otherwise."""
    info = getattr(data.ds, "meta", {}).get("series_info") if hasattr(data.ds, "meta") else None
    if info is None:
        import json

        from tsfm_adapt.settings import get_settings

        p = get_settings().pilot_data / f"{_dkey(data.task.name)}.json"
        info = json.loads(p.read_text()).get("series_info") if p.exists() else None
    if info and "record" in info[0]:
        assert len(info) == len(data.ds.series)
        return np.array([r["record"] for r in info])
    return np.arange(len(data.ds.series)).astype(str)


def coverage(stream: np.ndarray, upto_step: int, train: Windows, ent: np.ndarray) -> dict:
    """Distinct windows / entities sampled in steps 1..upto_step (protocol v5 §3.5)."""
    s = np.unique(stream[:upto_step].ravel()) if upto_step > 0 else np.zeros(0, np.int64)
    e_draw = set(ent[train.series_idx])
    e_seen = set(ent[train.series_idx[s]]) if len(s) else set()
    return {"windows_seen_distinct": int(len(s)), "window_cov": len(s) / len(train),
            "entities_in_draw": len(e_draw), "entities_seen": len(e_seen), "entity_cov": len(e_seen) / len(e_draw),
            "series_seen": int(len(np.unique(train.series_idx[s]))) if len(s) else 0}


PILOT_CELLS = REPO_ROOT / "results" / "pilot" / "summary" / "cells.csv"


def _pilot_lr(model: str, method: str, ds: str, budget: int) -> float:
    c = pd.read_csv(PILOT_CELLS)
    r = c[(c.model == model) & (c.method == method) & (c.ds == ds) & (c.budget == budget)]
    return float(r.selected_lr.iloc[0])


def _armA_selected3(rows_dir: str, model: str, method: str, slug: str, budget: int) -> int:
    """Arm A's selection on the 3-point sub-grid {1/4, 1, 4} (lr_idx 1..3): lowest final (cap 10000,
    patience 6) ft_effect validation loss among non-diverged runs with best_step > 0; ties -> lower LR
    (v5 §5.4). Validation columns only."""
    import glob

    fs = glob.glob(str(Path(rows_dir) / f"A__G__{slug}__{budget}__{model}__{method}__lr*.parquet"))
    cols = ["lr_idx", "c10000_best_val", "c10000_diverged", "c10000_best_step", "status"]
    r = pd.concat([pd.read_parquet(f, columns=cols) for f in fs])
    r = r[(r.status == "ok") & r.lr_idx.isin([1, 2, 3]) & ~r.c10000_diverged.astype(bool) & (r.c10000_best_step > 0)]
    if r.empty:
        raise ValueError(f"no valid Arm A run for {model}/{method}")
    return int(r.sort_values(["c10000_best_val", "lr_idx"]).lr_idx.iloc[0])


def diag_tasks(cfg: dict) -> list[dict]:
    tasks = []
    for arm in cfg["arms"]:
        d = arm["dataset"]
        slug = Task.from_dict(d).slug
        for m in arm.get("models", cfg.get("models")):
            for meth in (["full"] if is_task_shaped(m) else arm.get("methods", cfg.get("methods", ["head", "lora", "full"]))):
                lis, src = arm["lr_idx"], "grid"
                if lis == "pilot":  # the pilot-selected LR; index mapped from the 3-point to the 5-point grid
                    c = pd.read_csv(PILOT_CELLS)
                    r = c[(c.model == m) & (c.method == meth) & (c.ds == _dkey(d["name"])) & (c.budget == arm["budget"])]
                    lis, src = [int(r.lr_index.iloc[0]) + 1], "pilot"
                elif lis == "armA3":  # Arm A's 3-point selection (needs Arm A rows)
                    lis, src = [_armA_selected3(arm["armA_rows"], m, meth, slug, arm["budget"])], "armA3"
                for li in lis:
                    tasks.append({"id": f"{arm['tag']}__G__{slug}__{arm['budget']}__{m}__{meth}__lr{li}", "model": m,
                                  "method": meth, "dataset": d, "budget": arm["budget"], "lr_idx": li, "lr_source": src,
                                  "ft": arm.get("ft", {})})
    # slow models first so the tail is short
    order = {m: i for i, m in enumerate(cfg.get("slow_first", []))}
    return sorted(tasks, key=lambda t: order.get(t["model"], len(order)))


def run_diag(task: dict, cfg: dict, device) -> list[dict]:
    model, method, budget, li = task["model"], task["method"], task["budget"], task["lr_idx"]
    dkey = _dkey(task["dataset"]["name"])
    data = Data(Task.from_dict(task["dataset"]), data_seed=v5_seed(f"{dkey}|budget|0"))
    train = data.train(budget)
    if task["lr_source"] == "pilot":
        lr = _pilot_lr(model, method, dkey, budget)
    else:
        lr = load_lr_grid()[model][method]["centre"] * LR_MULTS[li]
    skey = f"{model}|{dkey}|{method}|{budget}|{li}|0|train"
    dc = DiagConfig(method=method, lr=lr, seed=0, sampler="replacement", sampler_seed=v5_seed(skey),
                    **{k: (tuple(v) if k == "caps" else v) for k, v in {**cfg.get("ft", {}), **task.get("ft", {})}.items()})
    t0 = time.perf_counter()
    a = make_adapter(model, device, data)
    zs = test_metrics(a, data)
    with SharingMonitor(a.device) as mon:
        res, snaps, stream = finetune_diag(a, train, data.val, dc)
        final = CapSnap(dc.max_steps, res.steps, res.best_step, res.best_val_loss, res.diverged, res.early_stopped)
        ent = entities(data)
        row = {k: v for k, v in res.as_row().items()}
        row.update({"model": model, "method": method, "budget": budget, "budget_effective": len(train), "lr": lr,
                    "lr_idx": li, "lr_mult": LR_MULTS[li], "lr_source": task["lr_source"], "seed": 0,
                    "draw_key": f"{dkey}|budget|0", "sampler_key": skey, "sampler": dc.sampler,
                    "precision": "fp32" if model.startswith("flowstate") else "bf16", "fp32_fallback": False,
                    "eval_every": dc.eval_every, "patience": dc.patience, "max_steps": dc.max_steps,
                    "early_stopping": dc.early_stopping, "arm": task["id"].split("__")[0],
                    "dataset": task["dataset"]["name"], "context_length": data.task.context_length,
                    "horizon": data.horizon, "n_val_windows": len(data.val), "n_test_windows": len(data.test),
                    "train_draw_hash": hashlib.sha256(train.series_idx.tobytes() + train.ends.tobytes()).hexdigest()[:16]})
        row.update({f"zs_{k}": v for k, v in zs.items()})
        # test metrics per cap. The module holds the final ft_effect weights, so the final checkpoint is
        # evaluated first; cap snapshots are then loaded in turn. Identical checkpoints are evaluated once.
        named = dict(a.module.named_parameters())
        cache: dict[int, dict] = {}
        for snap in [final] + [snaps[c] for c in dc.caps]:
            if snap.best_step > 0 and snap.best_step not in cache:
                if snap is not final:
                    with torch.no_grad():
                        for n, p in snap.state.items():
                            named[n].copy_(p.to(named[n].device))
                cache[snap.best_step] = test_metrics(a, data)
            tag = f"c{snap.cap}"
            m = cache.get(snap.best_step) if snap.best_step > 0 else None
            row.update({f"{tag}_steps": snap.steps, f"{tag}_best_step": snap.best_step, f"{tag}_best_val": snap.best_val,
                        f"{tag}_diverged": snap.diverged, f"{tag}_early_stopped": snap.early_stopped})
            row.update({f"{tag}_{k}": v for k, v in (m or {}).items()})
            row.update({f"{tag}_{k}": v for k, v in coverage(stream, snap.best_step, train, ent).items()})
        row.update({f"stop_{k}": v for k, v in coverage(stream, res.steps, train, ent).items()})
        sdir = Path(cfg["stream_dir"])
        sdir.mkdir(parents=True, exist_ok=True)
        np.save(sdir / f"{task['id']}.npy", stream.astype(np.uint16 if len(train) < 65536 else np.int32))
    row.update({"gpu_s": time.perf_counter() - t0, **mon.fields()})
    del a
    free(device)
    return [row]
