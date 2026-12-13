"""Temporal splits and budgeted stride-1 training windows.

Per univariate series of length T, with horizon H and ``W_test`` GIFT-Eval test windows::

    [ ---------- train ---------- | val: n_val * H | test: W_test * H ]
                                  ^ val_start      ^ test_start

* Training windows (stride 1): target = y[e-H:e] with e <= val_start, context = the
  ``context_length`` points before it (left-padded with NaN when history is short).
  A window needs at least ``min_context`` observed context points.
* Validation windows: non-overlapping, targets tile [val_start, test_start).
* Test windows: non-overlapping, targets tile [test_start, T) (identical to GIFT-Eval).

Budget = number of training windows, drawn uniformly without replacement from the
pool of all valid stride-1 windows of the dataset (seeded). If the budget exceeds the
pool, the whole pool is used and ``Windows.budget_effective`` says so.

Round-3 protocol (``nested_train_windows``): one seeded, randomly ordered draw of
``MAX_BUDGET`` windows (or the whole pool) per dataset and ``data_seed``; budget b is its
first b windows, so budgets are nested (64 ⊂ 512 ⊂ 4096 ⊂ 32768) and the subsample does
not depend on the run seed. Datasets whose pool is below ``MIN_POOL`` are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from tsfm_adapt.data.gift import GiftDataset


@dataclass(frozen=True)
class SplitSpec:
    context_length: int
    prediction_length: int
    test_windows: int
    val_windows: int
    min_context: int

    @classmethod
    def for_dataset(
        cls, ds: GiftDataset, context_length: int, val_windows: int | None = None
    ) -> "SplitSpec":
        h = ds.prediction_length
        return cls(
            context_length=context_length,
            prediction_length=h,
            test_windows=ds.test_windows,
            val_windows=val_windows if val_windows is not None else ds.test_windows,
            min_context=min(context_length, h),
        )

    def boundaries(self, length: int) -> tuple[int, int]:
        """(val_start, test_start) for a series of the given length."""
        test_start = length - self.test_windows * self.prediction_length
        val_start = test_start - self.val_windows * self.prediction_length
        return val_start, test_start


@dataclass
class Windows:
    """A set of (series, end) windows over a list of series."""

    series: list[np.ndarray]
    series_idx: np.ndarray
    ends: np.ndarray
    context_length: int
    prediction_length: int
    budget_requested: int | None = None

    def __len__(self) -> int:
        return len(self.ends)

    @property
    def budget_effective(self) -> int:
        return len(self)

    def get(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = self.series[self.series_idx[i]]
        e = int(self.ends[i])
        h, c = self.prediction_length, self.context_length
        target = s[e - h : e]
        lo = e - h - c
        ctx = s[max(lo, 0) : e - h]
        if lo < 0:
            ctx = np.concatenate([np.full(-lo, np.nan, dtype=np.float32), ctx])
        return ctx, target

    def history(self, i: int) -> np.ndarray:
        """Full observed history before the target (used for the MASE scale)."""
        e = int(self.ends[i])
        return self.series[self.series_idx[i]][: e - self.prediction_length]


def leading_missing(series: list[np.ndarray]) -> np.ndarray:
    """Index of the first finite value of each series (its length if it has none)."""
    out = np.empty(len(series), dtype=np.int64)
    for i, s in enumerate(series):
        fin = np.isfinite(s)
        out[i] = int(np.argmax(fin)) if fin.any() else len(s)
    return out


def train_pool_size(series: list[np.ndarray], spec: SplitSpec) -> np.ndarray:
    """Number of valid stride-1 training windows per series.

    The pool of a series starts at its first observed value, so every window has at least
    ``min_context`` observed context points (electricity/H: 212 of 370 series start with
    up to 31k NaN; counting from index 0 put 21% of the windows' whole context in that
    padding). Series without leading NaN are unaffected."""
    h = spec.prediction_length
    lead = leading_missing(series)
    out = np.empty(len(series), dtype=np.int64)
    for i, s in enumerate(series):
        val_start, _ = spec.boundaries(len(s))
        out[i] = max(0, val_start - lead[i] - (h + spec.min_context) + 1)
    return out


def sample_train_windows(
    series: list[np.ndarray], spec: SplitSpec, budget: int | None, seed: int
) -> Windows:
    """Draw ``budget`` stride-1 training windows uniformly from the pool (None = all)."""
    counts = train_pool_size(series, spec)
    total = int(counts.sum())
    if total == 0:
        raise ValueError("no training windows: series too short for this split")
    n = total if budget is None else min(budget, total)
    rng = np.random.default_rng(seed)
    flat = np.sort(rng.choice(total, size=n, replace=False))
    offsets = np.concatenate([[0], np.cumsum(counts)])
    sidx = np.searchsorted(offsets, flat, side="right") - 1
    first_end = spec.prediction_length + spec.min_context + leading_missing(series)
    ends = first_end[sidx] + (flat - offsets[sidx])
    return Windows(series, sidx, ends, spec.context_length, spec.prediction_length, budget)


MAX_BUDGET = 32768
MIN_POOL = 4096


class PoolTooSmall(ValueError):
    pass


def nested_train_windows(
    series: list[np.ndarray], spec: SplitSpec, budget: int, data_seed: int = 0,
    max_budget: int = MAX_BUDGET, min_pool: int = MIN_POOL,
) -> Windows:
    """First ``budget`` windows of a fixed random ordering of ``max_budget`` pool windows.

    A uniformly random ordered sample without replacement: every prefix is itself a uniform
    sample without replacement, and smaller budgets are subsets of larger ones."""
    counts = train_pool_size(series, spec)
    total = int(counts.sum())
    if total < min_pool:
        raise PoolTooSmall(f"training pool {total} < {min_pool}")
    if budget > max_budget:
        raise ValueError(f"budget {budget} > max_budget {max_budget}")
    rng = np.random.default_rng(data_seed)
    order = rng.choice(total, size=min(max_budget, total), replace=False, shuffle=True)
    flat = np.sort(order[: min(budget, total)])
    offsets = np.concatenate([[0], np.cumsum(counts)])
    sidx = np.searchsorted(offsets, flat, side="right") - 1
    first_end = spec.prediction_length + spec.min_context + leading_missing(series)
    ends = first_end[sidx] + (flat - offsets[sidx])
    return Windows(series, sidx, ends, spec.context_length, spec.prediction_length, budget)


def _tiled_windows(
    series: list[np.ndarray], spec: SplitSpec, which: str
) -> tuple[np.ndarray, np.ndarray]:
    h = spec.prediction_length
    sidx, ends = [], []
    for i, s in enumerate(series):
        val_start, test_start = spec.boundaries(len(s))
        start, n = (val_start, spec.val_windows) if which == "val" else (
            test_start, spec.test_windows)
        if start - spec.min_context < 0:
            continue
        for k in range(1, n + 1):
            sidx.append(i)
            ends.append(start + k * h)
    return np.asarray(sidx, dtype=np.int64), np.asarray(ends, dtype=np.int64)


def eval_windows(
    series: list[np.ndarray],
    spec: SplitSpec,
    which: str,
    max_windows: int | None = None,
    seed: int = 0,
) -> Windows:
    """Validation or test windows; optionally subsampled (seeded) to ``max_windows``."""
    if which not in ("val", "test"):
        raise ValueError(which)
    sidx, ends = _tiled_windows(series, spec, which)
    if max_windows is not None and len(ends) > max_windows:
        keep = np.sort(np.random.default_rng(seed).choice(len(ends), max_windows, replace=False))
        sidx, ends = sidx[keep], ends[keep]
    return Windows(series, sidx, ends, spec.context_length, spec.prediction_length)


class WindowDataset(Dataset):
    def __init__(self, windows: Windows):
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, tgt = self.windows.get(i)
        return torch.from_numpy(ctx), torch.from_numpy(tgt)
