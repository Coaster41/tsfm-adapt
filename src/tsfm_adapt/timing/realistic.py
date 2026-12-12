"""Phase B: real FT to early stop for one (model, method, dataset, budget).

Round 3: the loop's two-checkpoint protocol (ft_effect is what the module holds at the
end; ``ft_*`` metrics are the ft_effect checkpoint, ``deployed`` = ZS when
``deployed_step == 0``), nested budget draws (data seed 0), training through
``forward_train`` (teacher forcing where the model rolls out).

Returns one row: FT timings (wall, compute, data, validation), steps to early stop,
and ZS→FT test MASE/WQL/PCE on a capped subsample of test windows (a sanity check, not
a result).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from collections.abc import Callable
from dataclasses import asdict

import numpy as np
import pandas as pd

from tsfm_adapt.data.gift import GiftDataset
from tsfm_adapt.data.windows import SplitSpec, eval_windows, nested_train_windows
from tsfm_adapt.finetune.loop import FTConfig, finetune, forecast
from tsfm_adapt.metrics import evaluate
from tsfm_adapt.models.base import ForecastAdapter
from tsfm_adapt.data.custom import load_dataset
from tsfm_adapt.models.baselines import ARIMA_MAX_WINDOWS, LEVELS, autoarima_forecast
from tsfm_adapt.timing.env import SharingMonitor


def _test_metrics(adapter: ForecastAdapter, test, ds: GiftDataset, cfg: FTConfig) -> tuple[dict, float]:
    t0 = time.perf_counter()
    y, q = forecast(adapter, test, cfg.eval_batch_size, cfg.bf16)
    elapsed = time.perf_counter() - t0
    hist = [test.history(i) for i in range(len(test))]
    return evaluate(y, q, adapter.quantile_levels, hist, ds.seasonality), elapsed


def run(
    make_adapter: Callable[[], ForecastAdapter],
    dataset: str,
    term: str,
    context_length: int,
    budget: int,
    cfg: FTConfig,
    max_test_windows: int,
) -> dict:
    t_load = time.perf_counter()
    ds = GiftDataset(dataset, term)
    spec = SplitSpec.for_dataset(ds, context_length)
    train = nested_train_windows(ds.series, spec, budget, data_seed=0, min_pool=0)
    val = eval_windows(ds.series, spec, "val", cfg.max_val_windows, seed=cfg.seed)
    test = eval_windows(ds.series, spec, "test", max_test_windows, seed=cfg.seed)
    data_prep_s = time.perf_counter() - t_load

    t_model = time.perf_counter()
    adapter = make_adapter()
    adapter.set_task(**ds.task_kwargs())
    model_load_s = time.perf_counter() - t_model

    with SharingMonitor(adapter.device) as mon:
        zs, zs_infer_s = _test_metrics(adapter, test, ds, cfg)
        res = finetune(adapter, train, val, cfg)
        ft, _ = _test_metrics(adapter, test, ds, cfg)

    row = {
        "model": adapter.name, "method": cfg.method, "dataset": dataset, "term": term, "freq": ds.freq,
        "context_length": context_length, "horizon": spec.prediction_length,
        "budget_requested": budget, "budget_effective": len(train),
        "n_val_windows": len(val), "n_test_windows": len(test),
        "data_prep_s": data_prep_s, "model_load_s": model_load_s,
        "zs_test_infer_s": zs_infer_s,
        **{f"cfg_{k}": v for k, v in asdict(cfg).items()},
        **res.as_row(),
        **{f"zs_{k}": v for k, v in zs.items()},
        **{f"ft_{k}": v for k, v in ft.items()},
        **mon.fields(),
    }
    return row


def _arima_one(args: tuple) -> tuple[np.ndarray, float]:
    ctx, h, season = args
    t0 = time.perf_counter()
    q, method = autoarima_forecast(ctx, h, season, return_method=True)
    return q, time.perf_counter() - t0, method


def run_arima(dataset: str, term: str, context_length: int, n_windows: int, processes: int) -> dict:
    """AutoARIMA on a seeded subsample of test windows, ``processes`` CPU workers."""
    ds = load_dataset(dataset, term)
    spec = SplitSpec.for_dataset(ds, context_length)
    test = eval_windows(ds.series, spec, "test", min(n_windows, ARIMA_MAX_WINDOWS), seed=0)
    pairs = [test.get(i) for i in range(len(test))]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(processes) as pool:
        out = pool.map(_arima_one, [(c, spec.prediction_length, ds.seasonality) for c, _ in pairs])
    wall = time.perf_counter() - t0
    y = np.stack([t for _, t in pairs])
    q = np.stack([o[0] for o in out])
    per = [o[1] for o in out]
    methods = pd.Series([o[2] for o in out]).value_counts().to_dict()
    m = evaluate(y, q, LEVELS, [test.history(i) for i in range(len(test))], ds.seasonality)
    return {
        "model": "autoarima", "method": "local-fit", "dataset": dataset, "term": term,
        "freq": ds.freq, "context_length": context_length, "horizon": spec.prediction_length,
        "n_test_windows": len(test), "arima_processes": processes, "wall_s": wall,
        "fit_predict_s_per_window_median": float(np.median(per)),
        "fit_predict_s_per_window_mean": float(np.mean(per)),
        "arima_methods": json.dumps(methods), "seasonality": ds.seasonality,
        **{f"zs_{k}": v for k, v in m.items()},
    }
