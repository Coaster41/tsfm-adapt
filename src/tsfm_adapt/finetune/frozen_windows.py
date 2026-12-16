"""Window tensors from the frozen tables (CONTRACTS §2), and the F2 keyed training sampler.

``WindowSource`` turns ``(series_idx, target_start)`` pairs of a ``FrozenDataset`` into
``context [n, C]`` (left NaN padding) and ``target [n, H]`` float32 arrays, exactly as
``FrozenDataset.context`` / ``.target`` do, but vectorised over a batch (no pandas per window).

``KeyedSampler`` (spec §5.2, §1.2): windows are sampled *with replacement* from the seed's
training set (``FrozenDataset.train_ids(seed, budget)``, sorted pool ids) by a NumPy Generator
seeded with ``seed_from_key({model}|{dataset}|{method}|{budget}|{lr_mult}|{seed}|train)``. One
draw of ``batch`` positions per optimizer step; the pool ids of every step are the sampled-index
log (CONTRACTS §4). The stream depends only on the key, so an fp32 restart or a resubmission
replays the same batches.
"""

from __future__ import annotations

import numpy as np

from tsfm_adapt.contracts import seeding as sk
from tsfm_adapt.contracts.hashing import sha256_bytes
from tsfm_adapt.contracts.tables import FrozenDataset


class WindowSource:
    def __init__(self, fd: FrozenDataset, C: int):
        self.fd, self.C, self.H = fd, int(C), fd.H
        ser = fd.series
        self.offset = ser.offset.to_numpy(np.int64)
        self.length = ser.length.to_numpy(np.int64)
        self.values = fd.values

    def batch(self, series_idx, target_start) -> tuple[np.ndarray, np.ndarray]:
        s = np.asarray(series_idx, np.int64)
        t = np.asarray(target_start, np.int64)
        n, C, H = len(s), self.C, self.H
        ctx = np.full((n, C), np.nan, np.float32)
        y = np.full((n, H), np.nan, np.float32)
        for i in range(n):
            off, L, ti = self.offset[s[i]], self.length[s[i]], t[i]
            lo = max(0, ti - C)
            ctx[i, C - (ti - lo):] = self.values[off + lo: off + ti]
            hi = min(L, ti + H)
            if hi > ti:
                y[i, : hi - ti] = self.values[off + ti: off + hi]
        return ctx, y

    def frame(self, df) -> tuple[np.ndarray, np.ndarray]:
        """Windows of a val/test table (rows in table order)."""
        return self.batch(df.series_idx.to_numpy(), df.target_start.to_numpy())

    def pool(self, ids) -> tuple[np.ndarray, np.ndarray]:
        s, t = self.fd.pool_windows(np.asarray(ids, np.int64))
        return self.batch(s, t)


class KeyedSampler:
    """Per-step batches with replacement from ``train_ids``; logs pool ids per step."""

    def __init__(self, train_ids: np.ndarray, key: str, batch: int = 32):
        self.ids = np.asarray(train_ids, np.int64)
        if len(self.ids) == 0:
            raise ValueError("empty training set")
        self.key, self.batch = key, batch
        self.rng = np.random.default_rng(sk.seed_from_key(key))
        self.log: list[np.ndarray] = []

    def next(self) -> np.ndarray:
        ids = self.ids[self.rng.integers(0, len(self.ids), size=self.batch)]
        self.log.append(ids)
        return ids

    def sampled_idx(self) -> np.ndarray:
        return np.stack(self.log) if self.log else np.zeros((0, self.batch), np.int64)


def ids_sha256(a) -> str:
    """Hash of an id set or ordered id stream (int64 little-endian bytes)."""
    return sha256_bytes(np.ascontiguousarray(np.asarray(a, "<i8")).tobytes())


def zs_l1_ids(fd: FrozenDataset, seeds=(0, 1, 2)) -> np.ndarray:
    """§5.5 / G11: the union of the main seeds' training draws at the dataset's largest run budget
    (= the whole draws when 32768 runs), sorted ascending; the row order of ``draws__zs``."""
    b = max(fd.budgets)
    return np.unique(np.concatenate([fd.draw(s)[: fd.b_eff(b)] for s in seeds]))
