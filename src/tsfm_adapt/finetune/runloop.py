"""The v6.2 training loop for one run (spec §5.2-§5.3, §4.3; F1-F3, F6 D14 hooks, heartbeat hooks).

Differences from the round-3 ``finetune.loop.finetune`` (kept for the legacy phases and gates):
* data: keyed sampler with replacement from the seed's frozen draw (F2), not a shuffled DataLoader;
* schedule: ``protocol.Schedule`` (early evaluations at 64/512; patience on the 25-step grid);
* divergence (§4.3): a non-finite training loss, gradient norm or validation loss ends the loop with
  ``nonfinite=True`` (the caller restarts once in fp32); validation loss > 1.5 x step 0 for 3
  consecutive evaluations ends it with ``diverged=True``; the round-3 train-EMA rule is gone;
* fixed micro-batch (gradient accumulation) and fixed eval batch: an OOM propagates, nothing adapts.

On return the module holds the ``ft_effect`` weights (the step-0 weights if there is no post-0
evaluation). ``ft_state``/``base_state`` are CPU fp32 copies of the trainable tensors.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from tsfm_adapt.finetune.frozen_windows import KeyedSampler, WindowSource
from tsfm_adapt.finetune.loop import scaled_pinball
from tsfm_adapt.finetune.protocol import DIVERGE_CONSECUTIVE, DIVERGE_FACTOR, GRAD_CLIP, WEIGHT_DECAY, Schedule
from tsfm_adapt.models.base import ForecastAdapter

DEAD_PARAM_STEPS = 5


@dataclass
class LoopResult:
    steps_run: int = 0
    cap_hit: bool = False
    early_stopped: bool = False
    nonfinite: bool = False
    diverged: bool = False
    reason: str = ""
    history: list = field(default_factory=list)  # [[step, val_loss], ...]
    val0: float = math.nan
    ft_effect_step: int | None = None
    ft_effect_val: float = math.nan
    deployed_step: int = 0
    deployed_val: float = math.nan
    sampled_idx: np.ndarray | None = None
    wall_s: float = 0.0
    compute_s: float = 0.0
    val_s: float = 0.0
    dead_params: list = field(default_factory=list)
    peak_mem_mb: float = 0.0


def setup_determinism() -> None:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _autocast(adapter: ForecastAdapter, bf16: bool):
    return torch.autocast(adapter.device.type, torch.bfloat16, enabled=bf16)


@torch.no_grad()
def predict(adapter: ForecastAdapter, ctx: np.ndarray, horizon: int, bf16: bool, batch: int) -> np.ndarray:
    """Library inference path, eval mode: [N, H, Q] float32 (CPU numpy). Fixed batch size."""
    was = adapter.module.training
    adapter.module.eval()
    out = []
    for i in range(0, len(ctx), batch):
        c = torch.from_numpy(ctx[i: i + batch]).to(adapter.device)
        with _autocast(adapter, bf16):
            out.append(adapter.forward(c, horizon).float().cpu())
    adapter.module.train(was)
    return torch.cat(out).numpy() if out else np.zeros((0, horizon, len(adapter.quantile_levels)), np.float32)


@torch.no_grad()
def val_loss(adapter: ForecastAdapter, ctx: np.ndarray, y: np.ndarray, bf16: bool, batch: int) -> float:
    was = adapter.module.training
    adapter.module.eval()
    levels = torch.tensor(adapter.quantile_levels, device=adapter.device)
    tot, n = 0.0, 0
    for i in range(0, len(ctx), batch):
        c = torch.from_numpy(ctx[i: i + batch]).to(adapter.device)
        t = torch.from_numpy(y[i: i + batch]).to(adapter.device)
        with _autocast(adapter, bf16):
            q = adapter.forward(c, t.shape[1]).float()
        tot += float(scaled_pinball(q, t, c, levels)) * len(t)
        n += len(t)
    adapter.module.train(was)
    return tot / max(n, 1)


def train_loop(adapter: ForecastAdapter, sched: Schedule, sampler: KeyedSampler, src: WindowSource,
               val_ctx: np.ndarray, val_y: np.ndarray, lr: float, bf16: bool, micro_batch: int,
               eval_batch: int, hook=None, ckpt_steps=(), on_ckpt=None) -> tuple[LoopResult, dict, dict]:
    """Run one training run; returns (result, base_state, ft_state). ``hook(step=, step_cap=,
    last_val_loss=, best_val_loss=, phase=)`` is called every step (the heartbeat throttles)."""
    dev = adapter.device
    named = [(n, p) for n, p in adapter.module.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
    levels = torch.tensor(adapter.quantile_levels, device=dev)
    H = src.H
    res = LoopResult()
    hook = hook or (lambda **kw: None)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    def snap() -> dict:
        return {n: p.detach().float().cpu().clone() for n, p in named}

    base = snap()
    best_state = None
    t_start = time.perf_counter()

    def evaluate(step: int) -> float:
        t0 = time.perf_counter()
        hook(phase="eval", step=step, step_cap=sched.step_cap)
        v = val_loss(adapter, val_ctx, val_y, bf16, eval_batch)
        res.val_s += time.perf_counter() - t0
        res.history.append([step, v])
        return v

    v0 = evaluate(0)
    res.val0 = v0
    if not math.isfinite(v0):
        res.nonfinite, res.reason = True, "non-finite validation loss at step 0"
    best, bad, above = math.inf, 0, 0
    ever_grad = {n: False for n, _ in named}
    step = 0
    adapter.module.train()
    while not res.nonfinite and step < sched.step_cap:
        t0 = time.perf_counter()
        ctx, y = src.pool(sampler.next())
        ctx_t, y_t = torch.from_numpy(ctx).to(dev), torch.from_numpy(y).to(dev)
        opt.zero_grad(set_to_none=True)
        losses = []
        for i in range(0, len(y_t), micro_batch):
            c, t = ctx_t[i: i + micro_batch], y_t[i: i + micro_batch]
            with _autocast(adapter, bf16):
                q = adapter.forward_train(c, t, H)
            loss = scaled_pinball(q.float(), t, c, levels) * (len(t) / len(y_t))
            loss.backward()
            losses.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        loss = float(torch.stack(losses).sum())
        norm = float(norm)
        step += 1
        if not (math.isfinite(loss) and math.isfinite(norm)):
            res.nonfinite, res.reason = True, f"non-finite train loss/grad at step {step}"
            break
        opt.step()
        if step <= DEAD_PARAM_STEPS:
            for n, p in named:
                if not ever_grad[n] and p.grad is not None and bool(p.grad.abs().sum() > 0):
                    ever_grad[n] = True
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        res.compute_s += time.perf_counter() - t0
        hook(phase="train", step=step, step_cap=sched.step_cap)
        if not sched.is_eval(step):
            continue
        v = evaluate(step)
        adapter.module.train()
        if not math.isfinite(v):
            res.nonfinite, res.reason = True, f"non-finite validation loss at step {step}"
            break
        if v < best:
            best, bad = v, 0
            res.ft_effect_step, res.ft_effect_val = step, v
            best_state = snap()
        elif sched.counts_for_patience(step):
            bad += 1
        hook(phase="train", step=step, step_cap=sched.step_cap, last_val_loss=v, best_val_loss=best)
        if on_ckpt is not None and step in ckpt_steps:
            on_ckpt(step, snap())
        above = above + 1 if v > DIVERGE_FACTOR * v0 else 0
        if above >= DIVERGE_CONSECUTIVE:
            res.diverged = True
            res.reason = f"val loss > {DIVERGE_FACTOR} x step 0 for {DIVERGE_CONSECUTIVE} consecutive evals at step {step}"
            break
        if bad >= sched.patience:
            res.early_stopped = True
            break
    res.steps_run = step
    res.cap_hit = step >= sched.step_cap and not (res.early_stopped or res.diverged or res.nonfinite)
    res.dead_params = [n for n, ok in ever_grad.items() if not ok] if step else []
    final = best_state or base
    with torch.no_grad():
        m = dict(adapter.module.named_parameters())
        for n, t in final.items():
            m[n].copy_(t.to(m[n].dtype))
    if math.isfinite(best) and best < v0:
        res.deployed_step, res.deployed_val = res.ft_effect_step, best
    else:
        res.deployed_step, res.deployed_val = 0, v0
    res.sampled_idx = sampler.sampled_idx()
    res.wall_s = time.perf_counter() - t_start
    if dev.type == "cuda":
        res.peak_mem_mb = torch.cuda.max_memory_allocated(dev) / 2**20
    return res, base, final
