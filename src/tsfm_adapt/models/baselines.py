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


def autoarima_forecast(context: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """AutoARIMA quantile forecast [horizon, 9] at LEVELS for one context window."""
    from statsforecast.models import AutoARIMA

    y = context[~np.isnan(context)].astype(np.float64)
    model = AutoARIMA(season_length=season if len(y) > 2 * season else 1)
    levels = [80, 60, 40, 20]
    fc = model.forecast(y=y, h=horizon, level=levels)
    cols = [fc[f"lo-{lv}"] for lv in levels] + [fc["mean"]] + [fc[f"hi-{lv}"] for lv in reversed(levels)]
    return np.stack(cols, axis=-1)
