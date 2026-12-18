"""FlowState r1.1 adapter (``ibm-granite/granite-timeseries-flowstate-r1``, revision ``r1.1``;
code: granite-tsfm @ 4033eae, ``tsfm_public.FlowStateForPrediction``, Apache-2.0).

FlowState is an S5 state-space encoder with a functional-basis decoder whose time axis is
rescaled by a per-dataset ``scale_factor`` (``get_fixed_factor(freq, domain)``, base season
24). It is a native quantile forecaster: ``quantile_outputs`` (levels 0.1..0.9) are sorted
decoder outputs, and the point forecast is derived from them, so WQL is well defined.

``forward`` replicates the GIFT-Eval wrapper (``notebooks/hfdemo/flowstate/gift_wrapper.py``,
used by ``gift-eval/notebooks/flowstate.ipynb``): context cut to
``int(4096 / scale_factor)`` steps, leading NaNs stripped per series (interior NaNs stay NaN
and are handled by the model's missing-value channel), ``config.min_context = 0``, the
model's own ``forward(past_values, scale_factor, prediction_length)`` (which itself cuts the
context to ``int(4096/scale_factor) - mask_n``), and the wrapper's positivity clamp
(``all(nan_to_num(context, 1) >= 0)``). Rows are grouped by their stripped length, like the
wrapper's batching, so each forward sees no padding.

Horizons longer than one decoder patch (``6 / scale_factor`` steps) are produced by the
model's contiguous-patch-masking (CPM) path in one forward: ``mask_n`` unobserved steps are
appended and the predictions of positions inside the masked region are stitched. Nothing is
fed back, so the ZS path is also the training path (no teacher forcing needed).

``set_task(freq, domain)`` sets the scale factor (call it before forecasting); custom
datasets pass ``scale_factor`` directly.

Head: ``model.decoder`` (the functional-basis decoder's ``lin``: 512 -> 9 quantiles x 256
basis coefficients, 1.18M = 6.4%). LoRA: every encoder layer's gated MLP (``w1``, ``w2``,
``w3``) and the S5 block's ``output_gate``. The S5 state matrices (``B_tilde``,
``C_tilde``, ``Lambda``, ``log_Delta``, ``D``) are raw ``nn.Parameter``s that peft cannot
wrap; they train only under full FT.
"""

from __future__ import annotations

import torch
from torch import nn

from tsfm_adapt.models.base import ForecastAdapter

MIN_STEPS = 2  # shortest sequence FlowState's S5 layer accepts


class FlowStateAdapter(ForecastAdapter):
    name = "flowstate-r1.1"
    hf_id = "ibm-granite/granite-timeseries-flowstate-r1"
    revision = "r1.1"
    patch_size = 1
    quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    head_definition = "model.decoder.lin: Linear(512 -> 9 quantiles x 256 Legendre basis coefficients)"

    def __init__(self, device="cpu"):
        self.scale_factor = 1.0
        super().__init__(device)

    def _load(self) -> nn.Module:
        from tsfm_public import FlowStateForPrediction

        model = FlowStateForPrediction.from_pretrained(self.hf_id, revision=self.revision)
        model.config.min_context = 0
        return model.float().eval()

    def set_task(self, freq: str | None = None, domain: str | None = None, scale_factor: float | None = None,
                 no_daily: bool = False, **kw) -> None:
        from tsfm_public.models.flowstate.utils.utils import get_fixed_factor

        if scale_factor is None:
            scale_factor = get_fixed_factor(freq, domain)
            if no_daily:
                scale_factor /= 7
        self.scale_factor = float(scale_factor)

    @property
    def head_prefixes(self) -> list[str]:
        return ["model.decoder."]

    @property
    def lora_targets(self) -> str:
        return r"model\.encoder\.layers\.\d+\.(mlp\.(w1|w2|w3)|ssm\.output_gate)"

    def _group_forward(self, x: torch.Tensor, horizon: int) -> torch.Tensor:
        # The S5 scan uses complex tensors, which have no bf16 kernels: always fp32
        # (the library's own predict also runs fp32).
        with torch.autocast(x.device.type, enabled=False):
            return self._group_forward_fp32(x.float(), horizon)

    def _group_forward_fp32(self, x: torch.Tensor, horizon: int) -> torch.Tensor:
        out = self.module(
            past_values=x.unsqueeze(-1), scale_factor=self.scale_factor,
            prediction_length=horizon, batch_first=True,
        ).quantile_outputs  # [B, Q, >=H, 1]
        return out.squeeze(-1).transpose(-1, -2)[:, :horizon]

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        max_context = int(self.module.config.context_length / self.scale_factor)
        x = context[:, -max_context:]
        if x.shape[-1] < MIN_STEPS:
            x = torch.cat([x.new_full((len(x), MIN_STEPS - x.shape[-1]), float("nan")), x], -1)
        observed = ~torch.isnan(x)
        # The S5 discretization indexes kernel[:, -2]: a sequence of one step raises IndexError (Denali gate
        # 214270_8, ilinet). Keep leading NaNs so every row has >= MIN_STEPS steps; the missing-value channel
        # handles them. Rows with >= MIN_STEPS observed steps, and all-NaN rows, are unchanged.
        first = torch.where(observed.any(-1), observed.int().argmax(-1).clamp_max(x.shape[-1] - MIN_STEPS),
                            x.shape[-1])
        out = x.new_empty(len(x), horizon, len(self.quantile_levels))
        for start in torch.unique(first).tolist():
            rows = first == start
            seq = x[rows][:, start:] if start < x.shape[-1] else torch.zeros_like(x[rows])
            out[rows] = self._group_forward(seq, horizon).to(out.dtype)
        positive = (torch.nan_to_num(x, 1.0) >= 0).all(-1)
        return torch.where(positive[:, None, None], out.clamp_min(0.0), out)
