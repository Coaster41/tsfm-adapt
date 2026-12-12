"""Reference forecasters timed alongside the TSFMs.

* N-BEATS (neuralforecast ``NBEATS`` network, default generic+trend+seasonality stacks),
  randomly initialised and trained through the same FT loop with method ``full``.
  Inputs are standardised per window (context mean/std) and outputs mapped back, the
  usual per-window scaling for global neural forecasters.
* AutoARIMA (statsforecast), a local model fit per window on CPU; no training budget.
"""

from __future__ import annotations

import numpy as np
import torch
from neuralforecast.losses.pytorch import MQLoss
from neuralforecast.models import NBEATS
from torch import nn

from tsfm_adapt.models.base import ForecastAdapter

LEVELS = [round(0.1 * i, 1) for i in range(1, 10)]


class NBeatsAdapter(ForecastAdapter):
    name = "nbeats"
    hf_id = "neuralforecast.NBEATS (random init)"
    quantile_levels = LEVELS
    patch_size = 1
    head_definition = "none: randomly initialised, trained with full FT only"
    has_pretrained_head = False
    # neuralforecast keeps MQLoss's quantile levels as a Parameter (we use our own loss), and
    # the last block's backcast basis feeds nothing (only forecasts leave the last block).
    structural_zero_grad = (r"^loss\.", r"^blocks\.2\.basis\.backcast_basis")

    def __init__(self, context_length: int, horizon: int, device: str | torch.device = "cpu"):
        self.context_length, self.horizon = context_length, horizon
        super().__init__(device)

    def _load(self) -> nn.Module:
        return NBEATS(
            h=self.horizon, input_size=self.context_length,
            loss=MQLoss(quantiles=LEVELS), random_seed=0,
        )

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        mask = ~torch.isnan(context)
        loc = torch.nanmean(context, dim=1, keepdim=True).nan_to_num(0.0)
        x = torch.where(mask, context - loc, 0.0)
        scale = (x.pow(2).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)).sqrt()
        scale = scale.clamp(min=1e-6)
        out = self.module({"insample_y": (x / scale).unsqueeze(-1),
                           "insample_mask": mask.float().unsqueeze(-1)})
        q = out.reshape(len(context), self.horizon, len(LEVELS))[:, :horizon]
        return q * scale.unsqueeze(-1) + loc.unsqueeze(-1)

    @property
    def head_prefixes(self) -> list[str]:
        return []

    @property
    def lora_targets(self) -> str:
        return ""


ARIMA_SEASON_CAP = 24  # seasonal periods above this (sub-hourly data) go through MSTL
ARIMA_MAX_WINDOWS = 100  # reference ARIMA runs on a seeded subsample of at most this many test windows


def _interval_cols(fc: dict, levels: list[int]) -> np.ndarray:
    cols = [fc[f"lo-{lv}"] for lv in levels] + [fc["mean"]] + [fc[f"hi-{lv}"] for lv in reversed(levels)]
    return np.stack(cols, axis=-1)


def _seasonal_naive(y: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """Seasonal naive point forecast with empirical quantiles of the seasonal-difference errors."""
    m = season if len(y) > season else 1
    point = np.tile(y[-m:], horizon // m + 1)[:horizon]
    err = y[m:] - y[:-m] if len(y) > m else np.zeros(1)
    steps = np.ceil((np.arange(horizon) + 1) / m)
    qs = np.quantile(err, LEVELS) if len(err) else np.zeros(len(LEVELS))
    return point[:, None] + qs[None, :] * np.sqrt(steps)[:, None]


def autoarima_forecast(context: np.ndarray, horizon: int, season: int, return_method: bool = False):
    """AutoARIMA quantile forecast [horizon, 9] at LEVELS for one context window.

    season <= ARIMA_SEASON_CAP: seasonal AutoARIMA (statsforecast). Longer periods
    (sub-hourly data, e.g. 96 for 15-min) make the seasonal ARIMA search intractable
    (> 36 core-min per window on ett1/15T), so they use MSTL: STL at the native period plus
    a non-seasonal AutoARIMA on the remainder. Any failure falls back to seasonal naive.
    """
    from statsforecast.models import MSTL, AutoARIMA

    y = context[~np.isnan(context)].astype(np.float64)
    levels = [80, 60, 40, 20]
    try:
        if season > ARIMA_SEASON_CAP and len(y) > 2 * season:
            model, method = MSTL(season_length=season, trend_forecaster=AutoARIMA(season_length=1)), "mstl+arima"
        else:
            model, method = AutoARIMA(season_length=season if len(y) > 2 * season else 1), "autoarima"
        q = _interval_cols(model.forecast(y=y, h=horizon, level=levels), levels)
        if not np.isfinite(q).all():
            raise FloatingPointError("non-finite ARIMA forecast")
    except Exception:  # noqa: BLE001 - reference baseline: never crash a run
        q, method = _seasonal_naive(y, horizon, season), "seasonal_naive_fallback"
    return (q, method) if return_method else q
