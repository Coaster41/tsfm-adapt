"""LR range test and the rule that turns it into a 3-value LR grid per (model, method).

Range test: from the pretrained weights, ``steps`` AdamW steps (same loss, batch size,
grad clipping, bf16 and trainable set as the FT loop) with the LR raised exponentially
from ``lr_min`` to ``lr_max``, one fresh training batch per step. The training loss is
smoothed with an EMA (beta 0.9, bias-corrected). The run *diverges* at the first step
where the loss is non-finite or the EMA exceeds ``div_factor`` (1.5) x the lowest EMA so far.
(Pinball loss is bounded here: a destroyed model scores only ~4-5x the pretrained loss, so
a 4x criterion fired 1-2 decades after the loss had clearly degraded; see DECISIONS.md.)

Rule (``lr_grid``), applied identically to every (model, method):
    lr_div    = LR at the divergence step (``lr_max`` if the sweep never diverges)
    centre    = lr_div / 100
    grid      = centre x {1/4, 1, 4}
The sweep's divergence LR is where a ~100-step ramp blows up. Sustained fine-tuning of a
pretrained model is best well below it: with centre = lr_div/10 (round-3 v1), gate C6 found
the best val loss at the sweep's lowest point (x1/16) for 42/53 (model, method) and the
centre often worse than zero-shot, so the centre sits two decades below lr_div and the top of
the grid at lr_div / 25. The x4 spacing spans 1.2 decades. Gate C6 checks the rule: final
val loss vs LR on a wider sweep must be U-shaped around the grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from tsfm_adapt.data.windows import Windows
from tsfm_adapt.finetune.loop import Chunker, _loader, _train_step
from tsfm_adapt.finetune.methods import apply_method
from tsfm_adapt.models.base import ForecastAdapter

CENTRE_DIVISOR = 100.0
GRID_MULTIPLIERS = (0.25, 1.0, 4.0)


@dataclass
class RangeTestConfig:
    method: str
    lr_min: float = 1e-6
    lr_max: float = 1e-1
    steps: int = 100
    batch_size: int = 32
    grad_clip: float = 1.0
    bf16: bool = True
    lora_rank: int = 8
    seed: int = 0
    ema_beta: float = 0.9
    div_factor: float = 1.5


def lr_range_test(adapter: ForecastAdapter, train: Windows, cfg: RangeTestConfig) -> dict:
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    params = apply_method(adapter, cfg.method, cfg.lora_rank)
    trainable = [p for p in adapter.module.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.lr_min, weight_decay=0.0)
    levels = torch.tensor(adapter.quantile_levels, device=adapter.device)
    horizon = train.prediction_length
    loader = _loader(train, cfg.batch_size, True, 0, cfg.seed)
    chunks = Chunker(cfg.batch_size)
    ratio = cfg.lr_max / cfg.lr_min
    lrs, losses, emas = [], [], []
    avg, best, div_step = 0.0, math.inf, None
    step_cfg = SimpleNamespace(bf16=cfg.bf16, grad_clip=cfg.grad_clip)
    batches = iter(loader)
    adapter.module.train()
    for i in range(cfg.steps):
        lr = cfg.lr_min * ratio ** (i / (cfg.steps - 1))
        for g in opt.param_groups:
            g["lr"] = lr
        try:
            ctx, y = next(batches)
        except StopIteration:
            batches = iter(loader)
            ctx, y = next(batches)
        ctx, y = ctx.to(adapter.device), y.to(adapter.device)
        loss, norm = _train_step(adapter, opt, trainable, ctx, y, levels, horizon, step_cfg, chunks)
        lrs.append(lr)
        losses.append(loss)
        if not math.isfinite(loss) or not math.isfinite(norm):
            emas.append(math.nan)
            div_step = i
            break
        avg = cfg.ema_beta * avg + (1 - cfg.ema_beta) * loss
        ema = avg / (1 - cfg.ema_beta ** (i + 1))
        emas.append(ema)
        best = min(best, ema)
        if i >= 5 and ema > cfg.div_factor * best:
            div_step = i
            break
    lr_div = lrs[div_step] if div_step is not None else cfg.lr_max
    finite = [(e, lr) for e, lr in zip(emas, lrs) if math.isfinite(e)]
    lr_minloss = min(finite)[1] if finite else math.nan
    return {
        "method": cfg.method, "trainable_params": params.trainable,
        "lr_div": lr_div, "diverged_in_sweep": div_step is not None,
        "lr_minloss": lr_minloss, "loss_first": emas[0] if emas else math.nan,
        "ema_min": best, "steps_run": len(lrs),
        "trace": ";".join(f"{lr:.3e}:{l:.5g}:{e:.5g}" for lr, l, e in zip(lrs, losses, emas)),
        **lr_grid(lr_div),
    }


def lr_grid(lr_div: float) -> dict:
    centre = lr_div / CENTRE_DIVISOR
    grid = [float(f"{centre * m:.3g}") for m in GRID_MULTIPLIERS]
    return {"lr_centre": float(f"{centre:.3g}"), "lr_grid": grid}


def lr_div_from_trace(trace: str, div_factor: float, min_step: int = 5) -> tuple[float | None, int | None]:
    """Re-apply the divergence criterion to a stored trace (lr, loss, EMA): first step with
    a non-finite EMA, or (from ``min_step`` on) EMA > div_factor x the lowest EMA so far.
    (None, None) if the trace never meets it. Valid for any div_factor <= the one the sweep
    ran with, since the sweep stops at its own divergence step."""
    best = math.inf
    for i, (lr, _, ema) in enumerate(parse_trace(trace)):
        if not math.isfinite(ema):
            return float(lr), i
        best = min(best, ema)
        if i >= min_step and ema > div_factor * best:
            return float(lr), i
    return None, None


def parse_trace(trace: str) -> np.ndarray:
    """[n, 3] array of (lr, loss, ema) from a stored ``trace`` string."""
    return np.array([[float(v) for v in t.split(":")] for t in trace.split(";") if t])
