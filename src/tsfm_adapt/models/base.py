"""Contract shared by all model adapters.

An adapter owns one pretrained forecaster and exposes:

* ``module``: the ``nn.Module`` whose parameters are fine-tuned (LoRA is injected here).
* ``forward(context, horizon)``: differentiable quantile forecast. ``context`` is
  [B, C] float32 in the original scale with NaN for missing/left padding; the result is
  [B, horizon, Q] in the original scale at ``quantile_levels``. This must follow the
  model's own inference path (its scaler, default patch size, and its own rollout when
  ``horizon`` exceeds a single pass), so the zero-shot forecast is the model's default.
  This is the path used for validation, test and zero-shot.
* ``forward_train(context, target, horizon)``: the forecast the training loss is computed
  on. For models whose inference path rolls out over the horizon (feeding its own
  predictions back), this is the *teacher-forced* version of the same graph: the
  fed-back values are replaced by the ground-truth ``target`` (see ``teacher_forcing``).
  For every other model it is ``forward``. For horizons that fit one pass both are
  identical by construction.
* ``head_prefixes``: parameter-name prefixes (relative to ``module``) of the pretrained
  output head, trained by head-only FT.
* ``lora_targets``: regex over module names (relative to ``module``) of the body's
  ``nn.Linear`` layers that receive LoRA adapters (attention + MLP projections).
* ``set_task(freq, domain)``: optional per-dataset setting (FlowState's time-scale
  factor); a no-op for every other model.
* ``structural_zero_grad``: regexes of trainable parameters that are expected to get an
  exactly-zero gradient for structural reasons on univariate data (checked in gate C1).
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
    # How training relates to inference: "none" (training uses the ZS path), or a short
    # description of the teacher-forced graph (see forward_train).
    teacher_forcing: str = "none"
    # Longest horizon the inference path produces without feeding predictions back.
    single_pass_horizon: int | None = None
    structural_zero_grad: tuple[str, ...] = ()
    # regexes of parameters the forecast never uses (e.g. heads for other tasks): never trained
    outside_forecast_graph: tuple[str, ...] = ()

    def __init__(self, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.module: nn.Module = self._load().to(self.device)

    @abstractmethod
    def _load(self) -> nn.Module: ...

    @abstractmethod
    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor: ...

    def forward_train(self, context: torch.Tensor, target: torch.Tensor, horizon: int) -> torch.Tensor:
        """Forecast used by the training loss (teacher-forced where the model rolls out)."""
        return self.forward(context, horizon)

    def set_task(self, freq: str | None = None, domain: str | None = None, **kw) -> None:
        """Per-dataset settings the library's predict path takes (default: none)."""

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


def block_teacher_forcing(single_pass, context: torch.Tensor, target: torch.Tensor,
                          horizon: int, block: int) -> torch.Tensor:
    """Teacher-forced block rollout for models without a causal single-forward form.

    Pass k forecasts steps [k*block, (k+1)*block) from the context extended by the
    ground truth of the first k*block target steps (instead of the fed-back median),
    exactly as the inference rollout would if its feedback were correct. Passes are
    independent (no sequential dependence), each is one batched forward.
    """
    outs, done = [], 0
    while done < horizon:
        step = min(block, horizon - done)
        ctx = context if done == 0 else torch.cat([context, target[:, :done].to(context.dtype)], dim=1)
        outs.append(single_pass(ctx, step))
        done += step
    return torch.cat(outs, dim=1)
