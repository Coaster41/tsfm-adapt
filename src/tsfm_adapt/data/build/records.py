"""The record every source reader yields.

A reader is a function ``read(raw_dir: Path, spec: DatasetSpec) -> Iterable[SeriesRec]``; it does
only source-specific work (parsing, choosing variables, resampling). Ordering, trimming, splits and
everything frozen happen downstream in ``tables``/``write``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SeriesRec:
    series_id: str          # stable, unique within the dataset (e.g. 'MT_001', 'NRSMAI/TEMP', 'SC4001/c003')
    entity_id: str          # physical unit (M6); several series may share one
    values: np.ndarray      # 1-D float32, NaN = missing
    variable: str = ""      # variable name for multivariate sources
    start: str = ""         # ISO timestamp of values[0], '' if unknown
    meta: dict = field(default_factory=dict)  # free-form, goes to the build log only

    def __post_init__(self):
        v = np.asarray(self.values, dtype=np.float32)
        if v.ndim != 1:
            raise ValueError(f"{self.series_id}: values must be 1-D, got {v.shape}")
        v = v.copy()
        v[~np.isfinite(v)] = np.nan  # inf -> NaN
        self.values = v
        for tok in ("__", "|"):
            if tok in self.entity_id:
                raise ValueError(f"entity_id {self.entity_id!r} contains {tok!r}")
