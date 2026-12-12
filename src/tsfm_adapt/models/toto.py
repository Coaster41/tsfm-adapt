"""Toto 2.0 adapters (``toto-2==2.0.0``, ``from toto2 import Toto2Model``).

``forward`` runs the body of ``Toto2Model.forecast`` (its ``@torch.no_grad`` wrapper is
bypassed via ``__wrapped__``) with the settings of the library's GluonTS predictor
(``Toto2GluonTSModelConfig`` defaults: ffill imputation, ``has_missing_values=True``,
``scaler_fallback_min_obs=8``, ``quantile_real_cap_k=1e4``) and ``decode_block_size=768``
for block decoding with median feedback on long horizons. The library's in-place KV cache
is replaced by one that concatenates, so the cached rollout stays differentiable.

Head: ``output_head`` (the residual MLP mapping final hidden states to 32 x 9 quantiles).
LoRA: the time/variate transformer layers' fused ``attn.in_proj`` (qkv), ``attn.out_proj``
and SwiGLU ``ffn.fc1``/``ffn.fc2``; the input ``patch_proj`` and the head are excluded.
"""

from __future__ import annotations

import torch
from toto2 import Toto2Model

from tsfm_adapt.models.base import ForecastAdapter, block_teacher_forcing

_PATCH = 32
_GLUONTS_FORECAST_KWARGS = dict(
    has_missing_values=True, scaler_fallback_min_obs=8, quantile_real_cap_k=1e4,
)


class _Position:
    def __init__(self):
        self.n = 0

    def sub_(self, k: int):
        self.n -= k


class _ConcatKVCacheLayer:
    """Same protocol as ``toto2.model.StaticKVCacheLayer`` but without in-place writes."""

    def __init__(self):
        self._position = _Position()
        self.keys = self.values = None

    def __call__(self, k: torch.Tensor, v: torch.Tensor):
        n = self._position.n
        if self.keys is not None:
            k = torch.cat([self.keys[:, :, :n], k], dim=2)
            v = torch.cat([self.values[:, :, :n], v], dim=2)
        self.keys, self.values = k, v
        self._position.n = k.size(2)


class _ConcatKVCache:
    def __init__(self, num_layers: int, max_size: int):
        self.cache_layers = [_ConcatKVCacheLayer() for _ in range(num_layers)]
        self.max_size = max_size
        self.ephemeral_len = 0


class _Toto2(Toto2Model):
    forecast_with_grad = Toto2Model.forecast.__wrapped__

    def _get_kv_cache(self, initial_patches, num_patches, batch_shape, device):
        return _ConcatKVCache(self.num_time_layers, initial_patches + 2 * num_patches)


def _ffill(x: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """``toto2.model.ffill_imputation`` in torch: forward-fill, leading gaps -> 0."""
    idx = torch.where(observed, torch.arange(x.shape[-1], device=x.device), -1).cummax(-1).values
    filled = torch.gather(torch.where(observed, x, 0.0), -1, idx.clamp(min=0))
    return torch.where(idx >= 0, filled, 0.0)


class TotoAdapter(ForecastAdapter):
    quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    patch_size = _PATCH
    head_definition = "output_head: OutputResidualMLP (linear1, linear2, skip_proj) -> 32 steps x 9 quantiles"
    decode_block_size = 768
    single_pass_horizon = 768
    teacher_forcing = (
        "block (H > 768 only): block k forecast from context + true target[:768k] via the "
        "same forecast call; within a block Toto predicts from masked tokens (no feedback)"
    )

    def forward_train(self, context: torch.Tensor, target: torch.Tensor, horizon: int) -> torch.Tensor:
        """Within a 768-step block Toto reads masked future patches (no feedback); across
        blocks the library feeds the median back through its KV cache. Teacher forcing
        replaces that median with the truth: block k is the same forecast call on the
        context extended by the true first 768k steps (the causal scaler and cache make
        this equal to the cached decode, up to the real-space cap, which here uses the
        extended context's bounds)."""
        if horizon <= self.decode_block_size:
            return self.forward(context, horizon)
        return block_teacher_forcing(self.forward, context, target, horizon, self.decode_block_size)

    def _load(self) -> torch.nn.Module:
        return _Toto2.from_pretrained(self.hf_id).float().eval()

    @property
    def head_prefixes(self) -> list[str]:
        return ["output_head."]

    @property
    def lora_targets(self) -> str:
        return r"transformer\.layers\.\d+\.(attn\.(in_proj|out_proj)|ffn\.(fc1|fc2))"

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        b, c = context.shape
        observed = torch.isfinite(context)
        target = _ffill(context, observed)
        pad = (-c) % _PATCH
        target = torch.nn.functional.pad(target, (pad, 0))
        observed = torch.nn.functional.pad(observed, (pad, 0))
        inputs = {
            "target": target[:, None, :],
            "target_mask": observed[:, None, :],
            "series_ids": torch.zeros(b, 1, dtype=torch.long, device=context.device),
        }
        q = self.module.forecast_with_grad(
            inputs, horizon, decode_block_size=self.decode_block_size, **_GLUONTS_FORECAST_KWARGS,
        )
        return q[:, :, 0, :].permute(1, 2, 0)


class Toto2_4M(TotoAdapter):
    name = "toto2-4m"
    hf_id = "Datadog/Toto-2.0-4m"


class Toto2_22M(TotoAdapter):
    name = "toto2-22m"
    hf_id = "Datadog/Toto-2.0-22m"


class Toto2_313M(TotoAdapter):
    name = "toto2-313m"
    hf_id = "Datadog/Toto-2.0-313m"
