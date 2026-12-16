"""Gates 2-3 on GPU, one model per task.

* ZS: MASE/WQL on full GIFT-Eval test sets (capped) of a few univariate datasets,
  next to the published gift-eval results for the same model and seasonal naive.
* FT: 20 bf16 steps per method on a fixed m4_hourly batch; loss first/last and
  trainable-param counts.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch

from tsfm_adapt.data.gift import GiftDataset, _base_freq
from tsfm_adapt.data.windows import SplitSpec, eval_windows
from tsfm_adapt.finetune.loop import forecast
from tsfm_adapt.metrics import evaluate
from tsfm_adapt.models.base import ForecastAdapter
from tsfm_adapt.finetune.methods import apply_method
from tsfm_adapt.timing.micro import Setting, Stepper
from tsfm_adapt.settings import get_settings

GIFT_RESULTS = get_settings().gift_results
PUBLISHED = {
    "chronos2-120m": "chronos-2", "moirai2-11m": "Moirai2", "timesfm25-200m": "TimesFM-2.5",
    "flowstate-r1.1": "FlowState-r1.1", "kairos-23m": "Kairos_23m",
}


def published(model: str, dataset: str, term: str, freq: str) -> dict:
    """gift-eval keys are ``name/freq/term``; configs without a freq subdir use the base freq."""
    name = dataset if "/" in dataset else f"{dataset}/{_base_freq(freq)}"
    key = f"{name}/{term}".lower()
    out = {}
    for tag, folder in (("pub", PUBLISHED.get(model)), ("snaive", "seasonal_naive")):
        if folder is None:
            continue
        df = pd.read_csv(GIFT_RESULTS / folder / "all_results.csv")
        row = df[df["dataset"].str.lower() == key]
        if len(row):
            out[f"{tag}_mase"] = float(row["eval_metrics/MASE[0.5]"].iloc[0])
            out[f"{tag}_wql"] = float(row["eval_metrics/mean_weighted_sum_quantile_loss"].iloc[0])
    return out


def run(make_adapter: Callable[[], ForecastAdapter], datasets: list[dict], steps: int,
        max_test_windows: int) -> list[dict]:
    rows = []
    adapter = make_adapter()
    for d in datasets:
        ds = GiftDataset(d["name"], d["term"])
        adapter.set_task(**ds.task_kwargs())  # FlowState: scale factor from the frequency
        spec = SplitSpec.for_dataset(ds, d["context_length"])
        test = eval_windows(ds.series, spec, "test", max_test_windows, seed=0)
        y, q = forecast(adapter, test, 64, bf16=False)
        m = evaluate(y, q, adapter.quantile_levels, [test.history(i) for i in range(len(test))], ds.seasonality)
        rows.append({"check": "zs", "model": adapter.name, "dataset": d["name"], "term": d["term"],
                     "n_test_windows": len(test), "mase": m["mase"], "wql": m["wql"], "pce": m["pce"],
                     **published(adapter.name, d["name"], d["term"], ds.freq)})
    del adapter
    torch.cuda.empty_cache()
    setting = Setting("smoke", "m4_hourly", "short", 512)
    ctx, y, h = setting.batch(32)
    for method in ("head", "lora", "full"):
        adapter = make_adapter()
        params = apply_method(adapter, method)
        stepper = Stepper(adapter, lr={"head": 1e-3, "lora": 1e-3, "full": 3e-5}[method])
        dev = adapter.device
        losses = [stepper.step(ctx.to(dev), y.to(dev), h, bf16=True) for _ in range(steps)]
        rows.append({"check": "ft20", "model": adapter.name, "method": method,
                     "trainable_params": params.trainable, "total_params": params.total,
                     "loss_first": losses[0], "loss_last": losses[-1],
                     "loss_min": min(losses), "decreased": losses[-1] < losses[0]})
        del stepper, adapter
        torch.cuda.empty_cache()
    return rows
