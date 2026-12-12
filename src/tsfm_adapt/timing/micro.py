"""Phase A microbenchmarks: one model, every method × setting × batch size.

The batch is real data (windows from the setting's dataset), staged on the GPU once,
so the timings are pure compute (data loading is measured in Phase B).

Per (method, setting): trainable params; for each batch size the median
forward+backward+step time over ``measure`` steps after ``warmup`` steps (bf16 autocast;
fp32 too at ``fp32_batch_size``), peak memory and windows/s; the largest power-of-two
batch that fits; zero-shot inference time per window.
"""

from __future__ import annotations

import functools
import gc
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from tsfm_adapt.data.gift import GiftDataset
from tsfm_adapt.data.windows import SplitSpec, sample_train_windows
from tsfm_adapt.finetune.loop import scaled_pinball
from tsfm_adapt.finetune.methods import apply_method
from tsfm_adapt.models.base import ForecastAdapter
from tsfm_adapt.timing.env import SharingMonitor


@dataclass(frozen=True)
class Setting:
    name: str
    dataset: str
    term: str
    context_length: int

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        ctx, tgt, h = _pool(self.dataset, self.term, self.context_length)
        reps = -(-n // len(ctx))
        return ctx.repeat(reps, 1)[:n], tgt.repeat(reps, 1)[:n], h


@functools.cache
def _pool(dataset: str, term: str, context_length: int, size: int = 1024):
    ds = GiftDataset(dataset, term)
    spec = SplitSpec.for_dataset(ds, context_length)
    w = sample_train_windows(ds.series, spec, size, seed=0)
    pairs = [w.get(i) for i in range(len(w))]
    ctx = torch.stack([torch.from_numpy(c) for c, _ in pairs])
    tgt = torch.stack([torch.from_numpy(t) for _, t in pairs])
    return ctx, tgt, spec.prediction_length


def _sync() -> None:
    torch.cuda.synchronize()


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def _free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


class Stepper:
    def __init__(self, adapter: ForecastAdapter, lr: float = 1e-5):
        self.adapter = adapter
        self.params = [p for p in adapter.module.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=lr)
        self.levels = torch.tensor(adapter.quantile_levels, device=adapter.device)

    def step(self, ctx: torch.Tensor, y: torch.Tensor, h: int, bf16: bool) -> float:
        with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
            q = self.adapter.forward_train(ctx, y, h)
        loss = scaled_pinball(q, y, ctx, self.levels)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return loss.item()


def _median_time(
    fn: Callable[[], object], warmup: int, measure: int, budget_s: float = 60.0
) -> list[float]:
    """Per-call times after warmup. Slow calls (first one > budget_s / measure) cut
    both counts so one configuration costs ~budget_s, never below 2 warmup / 10 timed."""
    t0 = time.perf_counter()
    fn()
    _sync()
    first = time.perf_counter() - t0
    if first * measure > budget_s:
        warmup, measure = 2, max(10, int(budget_s / first))
    for _ in range(warmup - 1):
        fn()
    _sync()
    times = []
    for _ in range(measure):
        t0 = time.perf_counter()
        fn()
        _sync()
        times.append(time.perf_counter() - t0)
    return times


def bench_train(
    stepper: Stepper, ctx: torch.Tensor, y: torch.Tensor, h: int, bf16: bool,
    warmup: int, measure: int,
) -> dict:
    dev = stepper.adapter.device
    ctx, y = ctx.to(dev), y.to(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    losses = []
    times = _median_time(lambda: losses.append(stepper.step(ctx, y, h, bf16)), warmup, measure)
    med = statistics.median(times)
    return {
        "step_s_median": med,
        "step_s_p10": statistics.quantiles(times, n=10)[0],
        "step_s_p90": statistics.quantiles(times, n=10)[-1],
        "n_timed_steps": len(times),
        "windows_per_s": len(ctx) / med,
        "peak_mem_mb": torch.cuda.max_memory_allocated(dev) / 2**20,
        "loss_finite": all(map(lambda v: v == v and abs(v) != float("inf"), losses)),
    }


def max_batch(stepper: Stepper, setting: Setting, h: int, bf16: bool, cap: int) -> int:
    """Largest power-of-two batch (<= cap) for which one training step fits."""
    best, bs = 0, 8
    while bs <= cap:
        ctx, y, _ = setting.batch(bs)
        try:
            stepper.step(ctx.to(stepper.adapter.device), y.to(stepper.adapter.device), h, bf16)
            _sync()
            best = bs
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if not _is_oom(e):
                raise
            break
        finally:
            stepper.opt.zero_grad(set_to_none=True)
            _free()
        bs *= 2
    return best


def bench_inference(adapter: ForecastAdapter, ctx: torch.Tensor, h: int, warmup: int, measure: int) -> float:
    ctx = ctx.to(adapter.device)

    def run():
        with torch.autocast("cuda", torch.bfloat16):
            adapter.predict(ctx, h)

    return statistics.median(_median_time(run, warmup, measure)) / len(ctx)


def run_model(
    make_adapter: Callable[[], ForecastAdapter],
    methods: list[str],
    settings: list[Setting],
    batch_sizes: list[int],
    warmup: int,
    measure: int,
    fp32_batch_size: int,
    max_batch_cap: int,
    lora_rank: int,
) -> list[dict]:
    rows = []
    for method in methods:
        adapter = make_adapter()
        params = apply_method(adapter, method, lora_rank)
        stepper = Stepper(adapter)
        for s in settings:
            base = {
                "model": adapter.name, "method": method, "setting": s.name,
                "dataset": s.dataset, "context_length": s.context_length,
                "trainable_params": params.trainable, "total_params": params.total,
            }
            _, _, h = s.batch(1)
            base["horizon"] = h
            for bs in batch_sizes:
                for bf16 in ([True, False] if bs == fp32_batch_size else [True]):
                    row = {**base, "batch_size": bs, "bf16": bf16}
                    ctx, y, _ = s.batch(bs)
                    with SharingMonitor(adapter.device) as mon:
                        try:
                            row |= bench_train(stepper, ctx, y, h, bf16, warmup, measure)
                            row["status"] = "ok"
                        except (torch.OutOfMemoryError, RuntimeError) as e:
                            row["status"] = "oom" if _is_oom(e) else f"error: {e}"[:300]
                    row |= mon.fields()
                    stepper.opt.zero_grad(set_to_none=True)
                    _free()
                    rows.append(row)
            with SharingMonitor(adapter.device) as mon:
                mb = max_batch(stepper, s, h, True, max_batch_cap)
                zs_ctx, _, _ = s.batch(min(128, mb) if mb else 8)
                try:
                    inf = bench_inference(adapter, zs_ctx, h, 3, 10) if method == methods[0] else None
                except (torch.OutOfMemoryError, RuntimeError) as e:
                    if not _is_oom(e):
                        raise
                    inf = None
            rows.append({**base, "batch_size": mb, "bf16": True, "status": "max_batch",
                         "zs_infer_s_per_window": inf, **mon.fields()})
            _free()
        del stepper, adapter
        _free()
    return rows
