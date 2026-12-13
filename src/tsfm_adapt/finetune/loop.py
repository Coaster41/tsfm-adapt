"""One FT loop for every model and method (methods differ only in trainable params).

Loss: pinball loss averaged over the model's own quantile levels and the horizon,
divided per window by max(mean |context|, 0.1 x mean |target|) (so series of different scale weigh the same;
the model still sees raw values and applies its own scaler). Training computes it on
``adapter.forward_train`` (teacher-forced where the model rolls out over the horizon);
validation and test always use the library ZS path ``adapter.forward``.

Two checkpoints per run (round-3 protocol):

* ``deployed``: best validation loss over all evaluations *including* step 0 (the ZS
  weights). Because step 0 is the only pre-training checkpoint, ``deployed`` is either the
  ZS model (``deployed_step == 0``) or the ``ft_effect`` checkpoint.
* ``ft_effect``: best validation loss over steps > 0. Early-stopping patience counts
  evaluations since the last improvement of this post-step-0 best, so a run never stops
  early just because step 0 is best; the minimum run is ``eval_every * (patience + 1)``.

At the end the ``ft_effect`` weights are loaded into the module (ZS weights if no post-0
evaluation exists, e.g. immediate divergence).

Divergence: a non-finite training loss or gradient norm, a non-finite validation loss, or
the training-loss EMA exceeding ``diverge_factor`` x its initial value stops the run with
``diverged = True`` and a reason; selection code must treat such runs as invalid.

Timing: data wait, compute (H2D + forward + backward + optimizer step, synchronized)
and validation time are accumulated separately.

Memory: if a batch does not fit, it is split into micro-batches (gradient accumulation,
same effective batch, same updates up to float error); the micro-batch is halved on
each OOM and the final size is recorded. Evaluation batches shrink the same way.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader

from tsfm_adapt.data.windows import WindowDataset, Windows
from tsfm_adapt.finetune.methods import ParamCount, apply_method
from tsfm_adapt.models.base import ForecastAdapter


@dataclass
class FTConfig:
    method: str
    lr: float
    max_steps: int = 2000
    batch_size: int = 32
    eval_every: int = 50
    patience: int = 5
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    lora_rank: int = 8
    bf16: bool = True
    num_workers: int = 0
    max_val_windows: int = 512
    eval_batch_size: int = 128
    seed: int = 0
    diverge_factor: float = 5.0
    ema_beta: float = 0.9
    track_tf_val: bool = False  # also compute the teacher-forced val loss at each eval (gate C3)
    dead_param_steps: int = 5  # steps over which trainable params with all-zero grads are found
    early_stopping: bool = True


@dataclass
class FTResult:
    params: ParamCount
    steps: int
    best_step: int  # ft_effect checkpoint (best val over steps > 0); 0 if none
    deployed_step: int  # 0 (ZS weights) or best_step
    early_stopped: bool
    diverged: bool
    diverge_reason: str
    zs_val_loss: float
    best_val_loss: float  # ft_effect val loss
    deployed_val_loss: float
    wall_s: float
    compute_s: float
    data_s: float
    val_s: float
    n_evals: int
    peak_mem_mb: float
    train_micro_batch: int
    eval_micro_batch: int
    final_train_ema: float
    dead_params: list[str] = field(default_factory=list)
    dead_param_count: int = 0
    history: list[dict] = field(default_factory=list)

    def as_row(self) -> dict:
        row = asdict(self)
        for k in ("history", "params", "dead_params"):
            row.pop(k)
        row["trainable_params"] = self.params.trainable
        row["total_params"] = self.params.total
        row["head_params"] = self.params.head
        row["head_share"] = self.params.head_share
        row["n_lora_modules"] = len(self.params.lora_modules)
        row["lora_modules"] = _collapse(self.params.lora_modules)
        row["dead_params"] = _collapse(self.dead_params)
        row["val_history"] = ";".join(
            f"{h['step']}:{h['val']:.5f}" + (f"/{h['tf_val']:.5f}" if "tf_val" in h else "") for h in self.history)
        row["train_ema_history"] = ";".join(f"{h['step']}:{h['train_ema']:.5f}" for h in self.history)
        return row


def _collapse(names) -> str:
    """Module/param names with layer indices folded (``layers.3.x`` -> ``layers.*.x``)."""
    return ";".join(sorted({re.sub(r"\.\d+\.", ".*.", n) for n in names}))


def scaled_pinball(
    q: torch.Tensor, y: torch.Tensor, ctx: torch.Tensor, levels: torch.Tensor, reduce: bool = True
) -> torch.Tensor:
    """Mean pinball loss over levels/horizon, per window scaled by
    max(mean |context|, 0.1 x mean |target|).

    The target term is a floor for degenerate windows only: a (near-)zero context before a
    non-zero target (e.g. an electricity meter switching on) used to get weight ~1/1e-6 and
    dominated whole batches (pilot, electricity/H: identical loss spike in every model at the
    same step). Windows whose context and target are both all-zero carry no scale and get
    weight 0, as do windows with no observed context value (none since the sampler fix). On nar_pos, dysts, ecg, m4_hourly, hospital and us_births no training or
    validation window has target > 10x context, so the loss there is unchanged."""
    q = q.float()
    diff = y.unsqueeze(-1) - q
    loss = torch.maximum(levels * diff, (levels - 1) * diff).mean(-1)
    mask = ~torch.isnan(y)
    loss = torch.where(mask, loss, 0.0).sum(1) / mask.sum(1).clamp(min=1)
    ctx_scale = torch.nanmean(ctx.abs(), dim=1).nan_to_num(1.0)
    tgt_scale = torch.where(mask, y.abs(), 0.0).sum(1) / mask.sum(1).clamp(min=1)
    scale = torch.maximum(ctx_scale, 0.1 * tgt_scale)
    observed = torch.isfinite(ctx).any(1)  # a context with no observed value carries no signal
    per_window = torch.where((scale > 0) & observed, loss / scale.clamp(min=1e-6), 0.0)
    return per_window.mean() if reduce else per_window


def _loader(windows: Windows, batch_size: int, shuffle: bool, workers: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(
        WindowDataset(windows), batch_size=batch_size, shuffle=shuffle,
        num_workers=workers, generator=g, pin_memory=True,
        persistent_workers=workers > 0,
    )


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


class Chunker:
    """Runs ``fn`` over dim-0 chunks of at most ``size`` rows, halving ``size`` on OOM."""

    def __init__(self, size: int):
        self.size = size

    def run(self, fn, *tensors: torch.Tensor, on_oom=None) -> list:
        """``on_oom`` runs before each retry (e.g. to drop partially accumulated grads)."""
        while True:
            try:
                n = len(tensors[0])
                return [fn(*(t[i : i + self.size] for t in tensors)) for i in range(0, n, self.size)]
            except (torch.OutOfMemoryError, RuntimeError) as e:
                if not _is_oom(e) or self.size == 1:
                    raise
                self.size //= 2
                if on_oom is not None:
                    on_oom()
                torch.cuda.empty_cache()


def _predict(adapter: ForecastAdapter, ctx: torch.Tensor, horizon: int, bf16: bool,
             target: torch.Tensor | None = None) -> torch.Tensor:
    with torch.autocast(adapter.device.type, torch.bfloat16, enabled=bf16):
        if target is None:
            return adapter.forward(ctx, horizon).float()
        return adapter.forward_train(ctx, target, horizon).float()


@torch.no_grad()
def forecast(
    adapter: ForecastAdapter, windows: Windows, batch_size: int, bf16: bool,
    chunker: Chunker | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantile forecasts (library ZS path) for all windows: (y[N, H], q[N, H, Q])."""
    adapter.module.eval()
    chunker = chunker or Chunker(batch_size)
    h = windows.prediction_length
    ys, qs = [], []
    for ctx, y in _loader(windows, batch_size, False, 0, 0):
        parts = chunker.run(lambda c: _predict(adapter, c, h, bf16).cpu(), ctx.to(adapter.device))
        ys.append(y.numpy())
        qs.append(torch.cat(parts).numpy())
    return np.concatenate(ys), np.concatenate(qs)


@torch.no_grad()
def val_loss(
    adapter: ForecastAdapter, loader: DataLoader, horizon: int, bf16: bool, chunker: Chunker,
    teacher_forced: bool = False,
) -> float:
    """Mean scaled pinball over ``loader`` (eval mode); ZS path unless ``teacher_forced``."""
    adapter.module.eval()
    levels = torch.tensor(adapter.quantile_levels, device=adapter.device)
    total, n = 0.0, 0

    def chunk_loss(c: torch.Tensor, y: torch.Tensor) -> float:
        q = _predict(adapter, c, horizon, bf16, y if teacher_forced else None)
        return scaled_pinball(q, y, c, levels).item() * len(y)

    for ctx, y in loader:
        total += sum(chunker.run(chunk_loss, ctx.to(adapter.device), y.to(adapter.device)))
        n += len(y)
    return total / n


def _train_step(adapter, opt, trainable, ctx, y, levels, horizon, cfg, chunker: Chunker) -> tuple[float, float]:
    """One optimizer step on ``forward_train``; returns (loss, pre-clip grad norm)."""
    losses = []

    def micro(c: torch.Tensor, t: torch.Tensor) -> None:
        with torch.autocast(adapter.device.type, torch.bfloat16, enabled=cfg.bf16):
            q = adapter.forward_train(c, t, horizon)
        loss = scaled_pinball(q, t, c, levels) * (len(t) / len(y))
        loss.backward()
        losses.append(loss.detach())

    def reset() -> None:
        opt.zero_grad(set_to_none=True)
        losses.clear()

    opt.zero_grad(set_to_none=True)
    chunker.run(micro, ctx, y, on_oom=reset)
    norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
    loss = torch.stack(losses).sum()
    if torch.isfinite(loss) and torch.isfinite(norm):
        opt.step()
    return float(loss), float(norm)


def finetune(
    adapter: ForecastAdapter, train: Windows, val: Windows, cfg: FTConfig
) -> FTResult:
    """Fine-tune in place; on return the module holds the ``ft_effect`` weights."""
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    device = adapter.device
    params = apply_method(adapter, cfg.method, cfg.lora_rank)  # LoRA init uses the seeded RNG
    named_trainable = [(n, p) for n, p in adapter.module.named_parameters() if p.requires_grad]
    trainable = [p for _, p in named_trainable]
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    levels = torch.tensor(adapter.quantile_levels, device=device)
    horizon = train.prediction_length
    train_loader = _loader(train, cfg.batch_size, True, cfg.num_workers, cfg.seed)
    val_loader = _loader(val, cfg.eval_batch_size, False, cfg.num_workers, cfg.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()
    compute_s = data_s = val_s = 0.0
    train_chunks, eval_chunks = Chunker(cfg.batch_size), Chunker(cfg.eval_batch_size)

    def run_val(step: int, ema: float) -> dict:
        nonlocal val_s
        t0 = time.perf_counter()
        rec = {"step": step, "val": val_loss(adapter, val_loader, horizon, cfg.bf16, eval_chunks),
               "train_ema": ema}
        if cfg.track_tf_val:
            rec["tf_val"] = val_loss(adapter, val_loader, horizon, cfg.bf16, eval_chunks, teacher_forced=True)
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
    batches = iter(train_loader)
    adapter.module.train()
    while step < cfg.max_steps and not diverged:
        t0 = time.perf_counter()
        try:
            ctx, y = next(batches)
        except StopIteration:
            batches = iter(train_loader)
            ctx, y = next(batches)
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
                    break
    with torch.no_grad():
        named = dict(adapter.module.named_parameters())
        for n, p in (best_state or zs_state).items():
            named[n].copy_(p)
    _sync(device)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
    dead = [n for n, ok in ever_grad.items() if not ok] if step else []
    deployed_step = best_step if best < zs else 0
    return FTResult(
        params=params, steps=step, best_step=best_step, deployed_step=deployed_step,
        early_stopped=stopped, diverged=diverged, diverge_reason=reason,
        zs_val_loss=zs, best_val_loss=best, deployed_val_loss=min(best, zs),
        wall_s=time.perf_counter() - t_start, compute_s=compute_s, data_s=data_s, val_s=val_s,
        n_evals=len(history), peak_mem_mb=peak, train_micro_batch=train_chunks.size,
        eval_micro_batch=eval_chunks.size, final_train_ema=ema,
        dead_params=dead, dead_param_count=sum(p.numel() for n, p in named_trainable if n in set(dead)),
        history=history,
    )
