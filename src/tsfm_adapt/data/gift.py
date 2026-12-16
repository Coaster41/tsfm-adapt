"""GIFT-Eval dataset access, read in place from the uni2ts checkout.

Split conventions follow gift-eval (``gift_eval/data.py``): the test region is the
last ``windows * prediction_length`` points of every series, evaluated as
non-overlapping rolling windows. Multivariate series are split into univariate ones
(item ids get a ``_dim{i}`` suffix), matching ``to_univariate=True``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import datasets
import numpy as np
from gluonts.time_feature import get_seasonality, norm_freq_str
from pandas.tseries.frequencies import to_offset

from tsfm_adapt.settings import get_settings

# Paths from configs/cluster/<cluster>.env (docs/CONTRACTS.md §1); $GIFT_EVAL still overrides.
GIFT_ROOT = get_settings().gift_eval
DATASET_PROPERTIES = get_settings().gift_dataset_properties
# gift-eval notebooks' ``pretty_names`` (dataset key -> dataset_properties key)
PRETTY_NAMES = {
    "saugeenday": "saugeen",
    "temperature_rain_with_missing": "temperature_rain",
    "kdd_cup_2018_with_missing": "kdd_cup_2018",
    "car_parts_with_missing": "car_parts",
}
TEST_SPLIT = 0.1
MAX_WINDOW = 20
M4_PRED_LENGTH_MAP = {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}
PRED_LENGTH_MAP = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60}
TERM_MULTIPLIER = {"short": 1, "medium": 10, "long": 15}
_DEPRECATED_FREQ = {
    "Y": "A", "YE": "A", "QE": "Q", "ME": "M", "h": "H", "min": "T", "s": "S",
}


def _base_freq(freq: str) -> str:
    f = norm_freq_str(to_offset(freq).name)
    return _DEPRECATED_FREQ.get(f, f)


@dataclass
class GiftDataset:
    """One GIFT-Eval config, e.g. ``GiftDataset("electricity/H", "short")``."""

    name: str
    term: str = "short"
    root: Path = field(default=GIFT_ROOT)

    @cached_property
    def _hf(self) -> datasets.Dataset:
        return datasets.load_from_disk(str(self.root / self.name)).with_format("numpy")

    @cached_property
    def freq(self) -> str:
        return str(self._hf[0]["freq"])

    @cached_property
    def series(self) -> list[np.ndarray]:
        """All univariate target series as float32 arrays (NaN = missing)."""
        out = []
        for t in self._hf["target"]:
            t = np.asarray(t, dtype=np.float32)
            out.extend(t if t.ndim > 1 else [t])
        return out

    @cached_property
    def prediction_length(self) -> int:
        f = _base_freq(self.freq)
        table = M4_PRED_LENGTH_MAP if "m4" in self.name else PRED_LENGTH_MAP
        return TERM_MULTIPLIER[self.term] * table[f]

    @cached_property
    def seasonality(self) -> int:
        return get_seasonality(self.freq)

    @cached_property
    def domain(self) -> str | None:
        """GIFT-Eval domain (dataset_properties.json), used by FlowState's scale factor."""
        import json

        key = self.name.split("/")[0].lower()
        if not DATASET_PROPERTIES.exists():  # a silent None would change FlowState's scale factor
            raise FileNotFoundError(DATASET_PROPERTIES)
        props = json.loads(DATASET_PROPERTIES.read_text())
        return props.get(PRETTY_NAMES.get(key, key), {}).get("domain")

    def task_kwargs(self) -> dict:
        """Arguments for ``ForecastAdapter.set_task``."""
        return {"freq": self.freq, "domain": self.domain, "no_daily": "l2c" in self.name}

    @cached_property
    def test_windows(self) -> int:
        if "m4" in self.name:
            return 1
        min_len = min(len(s) for s in self.series)
        w = math.ceil(TEST_SPLIT * min_len / self.prediction_length)
        return min(max(1, w), MAX_WINDOW)
