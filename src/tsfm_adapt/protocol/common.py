"""Shared pieces of the round-3 phases: model set, data, adapter loading, test metrics."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from tsfm_adapt.data.custom import load_dataset
from tsfm_adapt.data.windows import SplitSpec, Windows, eval_windows, nested_train_windows
from tsfm_adapt.finetune.loop import FTConfig, forecast
from tsfm_adapt.metrics import evaluate
from tsfm_adapt.models import TASK_SHAPED, load_adapter
from tsfm_adapt.models.base import ForecastAdapter
from tsfm_adapt.settings import REPO_ROOT

MODELS_R3 = [
    # matched tier (20-35M where available)
    "chronos2-28m", "chronos3-25m", "toto2-22m", "timestral-28m", "moirai2-11m", "flowstate-r1.1", "kairos-23m",
    # ladders
    "timestral-5m", "timestral-123m", "timestral-209m", "chronos3-46m", "chronos3-156m",
    "toto2-4m", "toto2-313m", "chronos2-120m",
    # large + diversity
    "timesfm25-200m", "timesfm3-331m", "tirex2-83m",
]
LR_GRID_FILE = Path(os.environ.get("TSFM_LR_GRID", REPO_ROOT / "configs" / "lr_grid.yaml"))


@dataclass
class Task:
    """One dataset setting: GIFT config or ``custom:<name>``, term, context length."""

    name: str
    term: str = "short"
    context_length: int = 512
    max_test_windows: int = 1000
    max_val_windows: int = 512
    val_windows: int | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @property
    def slug(self) -> str:
        return f"{self.name.replace('/', '-').replace('custom:', '')}__{self.term}"


class Data:
    """Splits for one task; train windows are the nested budget draw (data seed 0)."""

    def __init__(self, task: Task, data_seed: int = 0):
        self.task = task
        self.ds = load_dataset(task.name, task.term)
        self.spec = SplitSpec.for_dataset(self.ds, task.context_length, task.val_windows)
        self.val = eval_windows(self.ds.series, self.spec, "val", task.max_val_windows, seed=0)
        self.test = eval_windows(self.ds.series, self.spec, "test", task.max_test_windows, seed=0)
        self.data_seed = data_seed
        self._hist = None

    def train(self, budget: int, min_pool: int = 4096) -> Windows:
        return nested_train_windows(self.ds.series, self.spec, budget, self.data_seed, min_pool=min_pool)

    @property
    def horizon(self) -> int:
        return self.spec.prediction_length

    def test_histories(self) -> list[np.ndarray]:
        if self._hist is None:
            self._hist = [self.test.history(i) for i in range(len(self.test))]
        return self._hist


def make_adapter(model: str, device, data: Data) -> ForecastAdapter:
    a = load_adapter(model, device, context_length=data.task.context_length, horizon=data.horizon)
    a.set_task(**data.ds.task_kwargs())
    return a


def test_metrics(adapter: ForecastAdapter, data: Data, bf16: bool = True, batch_size: int = 128) -> dict:
    t0 = time.perf_counter()
    y, q = forecast(adapter, data.test, batch_size, bf16)
    m = evaluate(y, q, adapter.quantile_levels, data.test_histories(), data.ds.seasonality)
    m["test_s"] = time.perf_counter() - t0
    return m


def load_lr_grid(path: Path = LR_GRID_FILE) -> dict:
    return yaml.safe_load(path.read_text()) if path.exists() else {}


def grid_for(model: str, method: str, grid: dict | None = None) -> list[float]:
    grid = load_lr_grid() if grid is None else grid
    try:
        return list(grid[model][method]["grid"])
    except KeyError as e:
        raise KeyError(f"no LR grid for {model}/{method} in {LR_GRID_FILE}; run the lrrange phase") from e


def ft_config(method: str, lr: float, seed: int = 0, **kw) -> FTConfig:
    return FTConfig(method=method, lr=lr, seed=seed, **kw)


def free(device) -> None:
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_task_shaped(model: str) -> bool:
    return model in TASK_SHAPED
