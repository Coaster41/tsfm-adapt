"""Non-GIFT datasets (pilot): generated or downloaded series stored as ``.npz`` + ``.json``.

A custom dataset exposes the same fields the protocol reads from ``GiftDataset``
(``name``, ``term``, ``freq``, ``series``, ``prediction_length``, ``seasonality``,
``test_windows``, ``task_kwargs()``), with H, season and FlowState's scale factor fixed in
its metadata instead of derived from a pandas frequency. Test windows follow the GIFT rule
(``ceil(0.1 * min_len / H)``, capped at 20).

Files live under ``$TSFM_DATA`` (default: ``TSFM_DATA`` in ``configs/cluster/<cluster>.env``) and are
produced by ``scripts/make_pilot_data.py`` (fixed seeds). ``load_dataset("custom:<name>")``
loads one; any other name is a GIFT-Eval config.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from tsfm_adapt.data.gift import MAX_WINDOW, TEST_SPLIT, GiftDataset

from tsfm_adapt.settings import get_settings

DATA_ROOT = get_settings().pilot_data


@dataclass
class ArrayDataset:
    name: str
    term: str = "short"
    root: Path = field(default=DATA_ROOT)

    @cached_property
    def meta(self) -> dict:
        return json.loads((self.root / f"{self.key}.json").read_text())

    @property
    def key(self) -> str:
        return self.name.removeprefix("custom:")

    @cached_property
    def series(self) -> list[np.ndarray]:
        with np.load(self.root / f"{self.key}.npz") as z:
            return [z[k].astype(np.float32) for k in sorted(z.files, key=lambda s: int(s.split("_")[-1]))]

    @property
    def freq(self) -> str:
        return self.meta["freq"]

    @property
    def domain(self) -> str | None:
        return self.meta.get("domain")

    @property
    def prediction_length(self) -> int:
        return int(self.meta["prediction_length"][self.term])

    @property
    def seasonality(self) -> int:
        return int(self.meta["seasonality"])

    @cached_property
    def test_windows(self) -> int:
        min_len = min(len(s) for s in self.series)
        return min(max(1, math.ceil(TEST_SPLIT * min_len / self.prediction_length)), MAX_WINDOW)

    def task_kwargs(self) -> dict:
        return {"freq": self.freq, "domain": self.domain, "scale_factor": self.meta.get("flowstate_scale_factor")}


def load_dataset(name: str, term: str = "short"):
    if name.startswith("custom:"):
        return ArrayDataset(name, term)
    return GiftDataset(name, term)


def save_dataset(key: str, series: list[np.ndarray], meta: dict, root: Path = DATA_ROOT) -> None:
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / f"{key}.npz", **{f"s_{i}": s.astype(np.float32) for i, s in enumerate(series)})
    (root / f"{key}.json").write_text(json.dumps(meta, indent=1))
