"""Contract shared by all model adapters.

An adapter owns one pretrained forecaster and exposes:

* ``module``: the ``nn.Module`` whose parameters are fine-tuned (LoRA is injected here).
* ``forward(context, horizon)``: differentiable quantile forecast. ``context`` is
  [B, C] float32 in the original scale with NaN for missing/left padding; the result is
  [B, horizon, Q] in the original scale at ``quantile_levels``. This must follow the
  model's own inference path (its scaler, default patch size, and its own rollout when
  ``horizon`` exceeds a single pass), so the zero-shot forecast is the model's default.
* ``head_prefixes``: parameter-name prefixes (relative to ``module``) of the pretrained
  output head, trained by head-only FT.
* ``lora_targets``: regex over module names (relative to ``module``) of the body's
  ``nn.Linear`` layers that receive LoRA adapters (attention + MLP projections).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class ForecastAdapter(ABC):
    name: str
    hf_id: str
    quantile_levels: list[float]
    patch_size: int
    head_definition: str
    has_pretrained_head: bool = True

    def __init__(self, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.module: nn.Module = self._load().to(self.device)

    @abstractmethod
    def _load(self) -> nn.Module: ...

    @abstractmethod
    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor: ...

    @property
    @abstractmethod
    def head_prefixes(self) -> list[str]: ...

    @property
    @abstractmethod
    def lora_targets(self) -> str: ...

    @torch.no_grad()
    def predict(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        was_training = self.module.training
        self.module.eval()
        out = self.forward(context.to(self.device), horizon)
        self.module.train(was_training)
        return out

    def num_params(self) -> int:
        return sum(p.numel() for p in self.module.parameters())
