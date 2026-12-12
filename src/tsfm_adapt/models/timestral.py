"""Timestral adapters (``timestral==1.0.0``, ``mistralai/Timestral-{5M,28M,123M,209M}``).

``forward`` re-implements ``TimestralForecaster.forecast`` for univariate series without
covariates: NaN -> missing, forward fill, cap at the trained context, left-pad to the
patch size, block-autoregressive decoding (32 patches = 1024 steps per block, median fed
back) with the advancing refine frame, the ``1e4 * scale`` context cap, clampsym symmetric
averaging and non-negative clipping. Head and LoRA targets were read off
``TimestralModel.named_modules()``: the head is ``QuantileHead`` (``head.projection``), the
body is every transformer layer's fused attention projections (``wQKV``, ``wO``, sigmoid
``_gate``) and SwiGLU MLP (``w12``, ``w3``).
"""

from __future__ import annotations

import math

import torch
from timestral import TimestralModel, load_model
from timestral.forecaster import (
    ffill_with_mask,
    nonnegative_context,
    pad_to_patch,
    replace_extreme_values,
)
from timestral.scaler import advancing_block_frames, causal_patch_loc_scale, clamp_nonfinite
from torch import nn

from tsfm_adapt.models.base import ForecastAdapter

PER_SHOT_HORIZON_PATCHES = 32
QUANTILE_REAL_CAP_K = 1e4
EXTREME_VALUE_THRESHOLD = 1e30


class TimestralAdapter(ForecastAdapter):
    patch_size = 32
    quantile_levels = [0.01, *[round(0.05 * i, 2) for i in range(1, 20)], 0.99]
    head_definition = "head.projection: ResidualBlock (hidden/output/residual Linear) -> 32x21 monotone quantiles"
    has_pretrained_head = True

    def _load(self) -> nn.Module:
        return load_model(self.hf_id, device="cpu", dtype=torch.float32)

    @property
    def head_prefixes(self) -> list[str]:
        return ["head."]

    @property
    def lora_targets(self) -> str:
        return r"transformer\.layers\.\d+\.(attns\.\d+\.(wQKV|wO|_gate)|mlp\.(w12|w3))"

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        mask = torch.isfinite(context)
        inputs = torch.where(mask, context, torch.zeros_like(context))
        q = self._forecast_raw(inputs, mask, horizon)
        mirrored = self._forecast_raw(-inputs, mask, horizon)
        q = 0.5 * (q + (-mirrored).flip(-1))
        eligible = nonnegative_context(inputs, mask)
        return torch.where(eligible[:, None, None], q.clamp_min(0), q)

    def _forecast_raw(self, inputs: torch.Tensor, mask: torch.Tensor, horizon: int) -> torch.Tensor:
        model: TimestralModel = self.module
        cfg = model.config
        ps, max_ctx, med = cfg.patch_size, cfg.context_length, cfg.median_index
        per_shot = min(PER_SHOT_HORIZON_PATCHES, cfg.block_size)
        rows, rows_mask = pad_to_patch(ffill_with_mask(inputs, mask)[:, -max_ctx:], mask[:, -max_ctx:], ps)
        group_ids = torch.arange(rows.shape[0], device=rows.device)

        ctx, ctx_mask = rows, rows_mask
        blocks = []
        remaining = math.ceil(horizon / ps)
        while True:
            block = min(per_shot, remaining)
            q = self._refine_block(model.predict_block(ctx, ctx_mask, group_ids, block), ctx, ctx_mask)
            blocks.append(q)
            remaining -= block
            if remaining <= 0:
                break
            feedback = replace_extreme_values(q[..., med].detach(), EXTREME_VALUE_THRESHOLD)
            ctx = torch.cat([ctx, feedback], dim=-1)
            ctx_mask = torch.cat([ctx_mask, torch.ones_like(feedback, dtype=torch.bool)], dim=-1)
            if ctx.shape[-1] > max_ctx:
                keep = max(ps, (max_ctx // ps) * ps)
                ctx, ctx_mask = ctx[:, -keep:], ctx_mask[:, -keep:]
        q = torch.cat(blocks, dim=1)[:, :horizon]

        ctx_max = torch.nan_to_num(rows.masked_fill(~rows_mask, float("-inf")).amax(-1, keepdim=True), neginf=0.0)
        ctx_min = torch.nan_to_num(rows.masked_fill(~rows_mask, float("inf")).amin(-1, keepdim=True), posinf=0.0)
        _, scale = causal_patch_loc_scale(rows, rows_mask, ps, cfg.minimum_scale, cfg.stabilize_with_global)
        cap = scale[:, -1:] * QUANTILE_REAL_CAP_K
        return q.clamp((ctx_min - cap).unsqueeze(-1), (ctx_max + cap).unsqueeze(-1))

    def _refine_block(self, q: torch.Tensor, ctx: torch.Tensor, ctx_mask: torch.Tensor) -> torch.Tensor:
        """Move a decoded block from the last context patch's frame to the advancing refine frame."""
        model: TimestralModel = self.module
        ps = model.config.patch_size
        n_pred = q.shape[1] // ps
        if n_pred <= 1:
            return q
        _, loc, scale = model.scale(ctx, ctx_mask)
        loc0, scale0 = loc[:, -1], scale[:, -1]
        median = q[..., model.config.median_index].unflatten(-1, (n_pred, ps)).to(torch.float64)
        sinh_median = (median - loc0[:, None, None]) / scale0[:, None, None]
        loc_j, scale_j = advancing_block_frames(ctx, ctx_mask, sinh_median, model.config.minimum_scale)
        first = torch.zeros(loc_j.shape, dtype=torch.bool, device=loc_j.device)
        first[:, 0] = True
        loc_j = torch.where(first, loc0[:, None], loc_j.to(q.dtype)).repeat_interleave(ps, dim=-1)
        scale_j = torch.where(first, scale0[:, None], scale_j.to(q.dtype)).repeat_interleave(ps, dim=-1)
        sinh_norm = (q - loc0[:, None, None]) / scale0[:, None, None]
        return clamp_nonfinite(sinh_norm * scale_j[..., None] + loc_j[..., None])


class Timestral5M(TimestralAdapter):
    name = "timestral-5m"
    hf_id = "mistralai/Timestral-5M"


class Timestral28M(TimestralAdapter):
    name = "timestral-28m"
    hf_id = "mistralai/Timestral-28M"


class Timestral123M(TimestralAdapter):
    name = "timestral-123m"
    hf_id = "mistralai/Timestral-123M"


class Timestral209M(TimestralAdapter):
    name = "timestral-209m"
    hf_id = "mistralai/Timestral-209M"
