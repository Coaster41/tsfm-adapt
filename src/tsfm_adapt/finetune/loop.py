"""One FT loop for every model and method (methods differ only in trainable params).

Loss: pinball loss averaged over the model's own quantile levels and the horizon,
divided per window by the mean |context| (so series of different scale weigh the same;
the model still sees raw values and applies its own scaler).

Early stopping: validation loss (same loss, all ``val`` windows up to
``max_val_windows``) at step 0 and every ``eval_every`` steps; stop after ``patience``
evaluations without improvement, or at ``max_steps``; the best weights are restored.

Timing: data wait, compute (H2D + forward + backward + optimizer step, synchronized)
and validation time are accumulated separately.

Memory: if a batch does not fit, it is split into micro-batches (gradient accumulation,
same effective batch, same updates up to float error); the micro-batch is halved on
each OOM and the final size is recorded. Evaluation batches shrink the same way.
"""

from __future__ import annotations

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
    num_workers: int = 2
    max_val_windows: int = 512
    eval_batch_size: int = 128
    seed: int = 0


@dataclass
class FTResult:
    params: ParamCount
    steps: int
    best_step: int
    early_stopped: bool
    best_val_loss: float
    zs_val_loss: float
    wall_s: float
    compute_s: float
    data_s: float
    val_s: float
    n_evals: int
    peak_mem_mb: float
    train_micro_batch: int
    eval_micro_batch: int
    history: list[tuple[int, float]] = field(default_factory=list)

    def as_row(self) -> dict:
        row = asdict(self)
        row.pop("history")
        row["trainable_params"] = self.params.trainable
        row["total_params"] = self.params.total
        row.pop("params")
        return row


def scaled_pinball(
    q: torch.Tensor, y: torch.Tensor, ctx: torch.Tensor, levels: torch.Tensor
) -> torch.Tensor:
    """Mean pinball loss over levels/horizon, per window scaled by mean |context|."""
    q = q.float()
    diff = y.unsqueeze(-1) - q
    loss = torch.maximum(levels * diff, (levels - 1) * diff).mean(-1)
    mask = ~torch.isnan(y)
    loss = torch.where(mask, loss, 0.0).sum(1) / mask.sum(1).clamp(min=1)
    scale = torch.nanmean(ctx.abs(), dim=1).nan_to_num(1.0).clamp(min=1e-6)
    return (loss / scale).mean()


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


def _predict(adapter: ForecastAdapter, ctx: torch.Tensor, horizon: int, bf16: bool) -> torch.Tensor:
    with torch.autocast(adapter.device.type, torch.bfloat16, enabled=bf16):
        return adapter.forward(ctx, horizon).float()


@torch.no_grad()
def forecast(
    adapter: ForecastAdapter, windows: Windows, batch_size: int, bf16: bool,
    chunker: Chunker | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantile forecasts for all windows: (y[N, H], q[N, H, Q])."""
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
    adapter: ForecastAdapter, loader: DataLoader, horizon: int, bf16: bool, chunker: Chunker
) -> float:
    adapter.module.eval()
    levels = torch.tensor(adapter.quantile_levels, device=adapter.device)
    total, n = 0.0, 0

    def chunk_loss(c: torch.Tensor, y: torch.Tensor) -> float:
        return scaled_pinball(_predict(adapter, c, horizon, bf16), y, c, levels).item() * len(y)

    for ctx, y in loader:
        total += sum(chunker.run(chunk_loss, ctx.to(adapter.device), y.to(adapter.device)))
        n += len(y)
    return total / n


def _train_step(adapter, opt, trainable, ctx, y, levels, horizon, cfg, chunker: Chunker) -> None:
    def micro(c: torch.Tensor, t: torch.Tensor) -> None:
        with torch.autocast(adapter.device.type, torch.bfloat16, enabled=cfg.bf16):
            q = adapter.forward(c, horizon)
        (scaled_pinball(q, t, c, levels) * (len(t) / len(y))).backward()

    opt.zero_grad(set_to_none=True)
    chunker.run(micro, ctx, y, on_oom=lambda: opt.zero_grad(set_to_none=True))
    torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
    opt.step()


def finetune(
    adapter: ForecastAdapter, train: Windows, val: Windows, cfg: FTConfig
) -> FTResult:
    torch.manual_seed(cfg.seed)
    device = adapter.device
    params = apply_method(adapter, cfg.method, cfg.lora_rank)
    trainable = [p for p in adapter.module.parameters() if p.requires_grad]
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

    def run_val() -> float:
        nonlocal val_s
        t0 = time.perf_counter()
        v = val_loss(adapter, val_loader, horizon, cfg.bf16, eval_chunks)
        _sync(device)
        val_s += time.perf_counter() - t0
        return v

    zs = best = run_val()
    history = [(0, zs)]
    best_state = {n: p.detach().clone() for n, p in adapter.module.named_parameters() if p.requires_grad}
    best_step, bad, step, stopped = 0, 0, 0, False
    batches = iter(train_loader)
    adapter.module.train()
    while step < cfg.max_steps:
        t0 = time.perf_counter()
        try:
            ctx, y = next(batches)
        except StopIteration:
            batches = iter(train_loader)
            ctx, y = next(batches)
        t1 = time.perf_counter()
        ctx, y = ctx.to(device, non_blocking=True), y.to(device, non_blocking=True)
        _train_step(adapter, opt, trainable, ctx, y, levels, horizon, cfg, train_chunks)
        _sync(device)
        t2 = time.perf_counter()
        data_s += t1 - t0
        compute_s += t2 - t1
        step += 1
        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            v = run_val()
            history.append((step, v))
            adapter.module.train()
            if v < best:
                best, best_step, bad = v, step, 0
                best_state = {n: p.detach().clone() for n, p in adapter.module.named_parameters() if p.requires_grad}
            else:
                bad += 1
                if bad >= cfg.patience:
                    stopped = True
                    break
    with torch.no_grad():
        named = dict(adapter.module.named_parameters())
        for n, p in best_state.items():
            named[n].copy_(p)
    _sync(device)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
    return FTResult(
        params=params, steps=step, best_step=best_step, early_stopped=stopped,
        best_val_loss=best, zs_val_loss=zs, wall_s=time.perf_counter() - t_start,
        compute_s=compute_s, data_s=data_s, val_s=val_s, n_evals=len(history),
        peak_mem_mb=peak, train_micro_batch=train_chunks.size,
        eval_micro_batch=eval_chunks.size, history=history,
    )
