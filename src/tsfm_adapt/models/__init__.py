"""Model registry. Imports are lazy so one broken backend doesn't block the others."""

from __future__ import annotations

import importlib

import torch

from tsfm_adapt.models.base import ForecastAdapter

REGISTRY: dict[str, str] = {
    "moirai2-11m": "moirai:Moirai2Adapter",
    "moiraix-dec": "moirai:MoiraiXAdapter",
    "chronos2-28m": "chronos:Chronos2_28M",
    "chronos2-120m": "chronos:Chronos2_120M",
    "chronos2-synth": "chronos:Chronos2Synth",
    "chronos3-25m": "chronos:Chronos3_25M",
    "chronos3-46m": "chronos:Chronos3_46M",
    "chronos3-156m": "chronos:Chronos3_156M",
    "timesfm25-200m": "timesfm:TimesFM25Adapter",
    "timesfm3-331m": "timesfm:TimesFM3Adapter",
    "toto2-4m": "toto:Toto2_4M",
    "toto2-22m": "toto:Toto2_22M",
    "toto2-313m": "toto:Toto2_313M",
    "tirex2-83m": "tirex:TiRex2Adapter",
    "timestral-5m": "timestral:Timestral5M",
    "timestral-28m": "timestral:Timestral28M",
    "timestral-123m": "timestral:Timestral123M",
    "timestral-209m": "timestral:Timestral209M",
    "flowstate-r1.1": "flowstate:FlowStateAdapter",
    "kairos-10m": "kairos:Kairos10M",
    "kairos-23m": "kairos:Kairos23M",
    "kairos-50m": "kairos:Kairos50M",
    "nbeats": "baselines:NBeatsAdapter",
}

# Adapters whose architecture depends on the task (randomly initialised baselines).
TASK_SHAPED = {"nbeats"}


def adapter_class(name: str) -> type[ForecastAdapter]:
    module, cls = REGISTRY[name].split(":")
    return getattr(importlib.import_module(f"tsfm_adapt.models.{module}"), cls)


def load_adapter(
    name: str,
    device: str | torch.device = "cpu",
    context_length: int | None = None,
    horizon: int | None = None,
) -> ForecastAdapter:
    cls = adapter_class(name)
    if name in TASK_SHAPED:
        return cls(context_length=context_length, horizon=horizon, device=device)
    return cls(device=device)
