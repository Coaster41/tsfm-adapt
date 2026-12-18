"""Chronos-2 and Chronos-3 adapters, from ``chronos-forecasting==3.0.0``.

``forward`` calls the inner ``Chronos2Model`` / ``Chronos3Model`` forward (context with NaNs,
``num_output_patches``), the same call ``Chronos2Pipeline.fit`` trains through; the model does
its own instance norm (+arcsinh), patching and unscaling. Around it we replicate in torch the
pipelines' univariate ``predict`` (``cross_learning=False``): truncation to the model context,
and beyond ``max_output_patches`` the long-horizon unroll (deciles appended to the context as
9 paths, recombined by ``weighted_quantile``). Chronos-3 ``predict`` also applies, by default,
context upsampling (x4 for histories <= 1024 when 4 x horizon fits one pass), symmetric
averaging with the negated series, clipping at 0 for non-negative contexts, rounding for
integer contexts (here a straight-through round: same values, identity gradient) and a zero
forecast for all-NaN contexts; all are replicated.

Head: ``output_patch_embedding``, the residual MLP block mapping the forecast tokens' final
hidden states to quantiles x 16 steps (Chronos-3's non-crossing transform after it has no
parameters). LoRA: the encoder blocks' time-attention q/k/v/o, group-attention v/o and FFN
wi/wo (``Chronos2Pipeline.fit``'s default LoRA modules plus the FFN). Group-attention q/k are
left out: with every row its own group, each query sees a single key, so they get no gradient.
The input patch embedding, output head, and Chronos-3's aggregation head and text/frame
tokens are excluded.
"""

from __future__ import annotations

import math

import torch
from chronos import BaseChronosPipeline, Chronos2Pipeline
from chronos.utils import interpolate_quantiles, weighted_quantile
from einops import rearrange, repeat
from torch import nn

from tsfm_adapt.models.base import ForecastAdapter

DECILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# the pipelines' default ``unrolled_quantiles``
UNROLLED_QUANTILES = DECILES
# Chronos3Pipeline.upsampling_factor / upsampling_max_history
UPSAMPLING_FACTOR = 4
UPSAMPLING_MAX_HISTORY = 1024


class _ChronosAdapter(ForecastAdapter):
    quantile_levels = DECILES
    # Group attention with one series per group: each query sees a single key, so the
    # softmax is identically 1 and q/k get exactly zero gradient (full FT only).
    structural_zero_grad = (r"encoder\.block\.\d+\.layer\.1\.self_attention\.[qk]\.",)
    patch_size = 16
    head_definition = (
        "output_patch_embedding: residual MLP (hidden_layer, output_layer, residual_layer) "
        "from final hidden states of the forecast tokens to quantiles x 16 steps"
    )

    def _load(self) -> nn.Module:
        pipeline = BaseChronosPipeline.from_pretrained(self.hf_id, device_map="cpu", dtype=torch.float32)
        return pipeline.model.float()

    @property
    def head_prefixes(self) -> list[str]:
        return ["output_patch_embedding."]

    @property
    def lora_targets(self) -> str:
        return r"encoder\.block\.\d+\.layer\.(0\.self_attention\.[qkvo]|1\.self_attention\.[vo]|2\.mlp\.w[io])"

    def _rollout(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        """[B, T] -> [B, Q_model, horizon], as the pipelines' ``_predict_batch`` without covariates."""
        cfg = self.module.chronos_config
        levels = cfg.quantiles

        def step(ctx: torch.Tensor, remaining: int) -> torch.Tensor:
            n = min(math.ceil(remaining / cfg.output_patch_size), cfg.max_output_patches)
            return self.module(context=ctx, num_output_patches=n).quantile_preds

        prediction = step(context, horizon)
        predictions = [prediction]
        remaining = horizon - prediction.shape[-1]
        if remaining > 0:
            unrolled = torch.tensor(UNROLLED_QUANTILES)
            n_paths = len(unrolled)
            context = repeat(context, "b t -> b n t", n=n_paths)
            weights = torch.outer(
                Chronos2Pipeline._get_prob_mass_per_quantile_level(unrolled),
                Chronos2Pipeline._get_prob_mass_per_quantile_level(torch.tensor(levels)),
            ).flatten()
        while remaining > 0:
            paths = interpolate_quantiles(unrolled, levels, rearrange(prediction.detach(), "b q h -> b h q"))
            context = torch.cat([context, rearrange(paths, "b h n -> b n h")], dim=-1)[..., -cfg.context_length :]
            prediction = step(rearrange(context, "b n t -> (b n) t"), remaining)
            prediction = weighted_quantile(
                levels, weights, rearrange(prediction, "(b n) q h -> b h (n q)", n=n_paths)
            )
            prediction = rearrange(prediction, "b h q -> b q h")
            predictions.append(prediction)
            remaining -= prediction.shape[-1]
        return torch.cat(predictions, dim=-1)[..., :horizon]

    def _select(self, prediction: torch.Tensor) -> torch.Tensor:
        """[B, Q_model, H] -> [B, H, Q] at ``quantile_levels``."""
        levels = self.module.chronos_config.quantiles
        return prediction[:, [levels.index(q) for q in self.quantile_levels]].transpose(1, 2)


class Chronos2Adapter(_ChronosAdapter):
    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        context = context[:, -self.module.chronos_config.context_length :]
        return self._select(self._rollout(context, horizon))


class Chronos3Adapter(_ChronosAdapter):
    # Group attention over one series: the whole q/k path (q, k, their norms, the length
    # gain and the series RoPE signal) only shapes a softmax over a single key.
    structural_zero_grad = (
        r"encoder\.block\.\d+\.layer\.1\.self_attention\.(q|k|q_norm|k_norm)\.",
        r"encoder\.block\.\d+\.layer\.1\.self_attention\.logn_gain$",
        r"encoder\.block\.\d+\.layer\.1\.series_rope\.",
    )
    # aggregation_head only runs with an aggregation_mask (quantiles of the horizon's
    # sum/max/min); the text projector and row tags only with text inputs (without text the
    # model uses its learned no-text token, which is trained).
    outside_forecast_graph = (r"^aggregation_head\.", r"^text\.(projector|tags)\.")
    # Round forecasts of all-integer series (the pipeline's behaviour). Only the Denali parity diagnostic turns
    # it off, to compare forecasts before rounding (12-18); every run keeps the default.
    integer_rounding = True

    def _upsampled(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        """``Chronos3Pipeline._predict_upsampled`` with ``_upsampled_rows`` for singleton groups."""
        cfg = self.module.chronos_config
        r = UPSAMPLING_FACTOR
        if r * horizon > cfg.max_output_patches * cfg.output_patch_size:
            return self._rollout(context, horizon)
        keep = min(UPSAMPLING_MAX_HISTORY, cfg.context_length // r)
        observed = torch.isfinite(context)
        length = torch.where(observed.any(-1), context.shape[-1] - observed.int().argmax(-1), 0)
        upsampled = length <= keep
        prediction = context.new_empty(len(context), len(cfg.quantiles), horizon)
        for rows, factor, kept in ((~upsampled, 1, cfg.context_length), (upsampled, r, keep)):
            if rows.any():
                ctx = context[rows][..., -kept:].repeat_interleave(factor, -1)
                forecast = self._rollout(ctx, factor * horizon)
                prediction[rows] = forecast.unflatten(-1, (horizon, factor)).mean(-1)
        return prediction

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        if self.module.training:
            # SDPA with attention dropout: the fused (efficient/flash) backward is not
            # deterministic on GPU (same-seed runs differed by up to 4% MASE). The math kernel
            # is exact (rel. diff 0.0 after 30 steps) at +9-16% step time, +15% memory.
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel([SDPBackend.MATH]):
                return self._forward(context, horizon)
        return self._forward(context, horizon)

    def _forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        context = context[:, -self.module.chronos_config.context_length :]
        prediction = self._upsampled(context, horizon)
        floored_at_zero = context.nan_to_num(nan=torch.inf).amin(dim=-1) == 0
        if not floored_at_zero.all():
            average = (prediction - self._upsampled(-context, horizon).flip(1)) / 2
            prediction = torch.where(floored_at_zero[:, None, None], prediction, average)
        observed = context.nan_to_num(nan=0.0)
        nonnegative = (observed >= 0).all(dim=-1)[:, None, None]
        prediction = torch.where(nonnegative, prediction.clamp(min=0), prediction)
        if self.integer_rounding:
            integer = (observed == observed.round()).all(dim=-1)[:, None, None]
            prediction = torch.where(integer, prediction + (prediction.round() - prediction).detach(), prediction)
        all_missing = ~torch.isfinite(context).any(dim=-1)[:, None, None]
        prediction = torch.where(all_missing, torch.zeros_like(prediction), prediction)
        return self._select(prediction)


class Chronos2_120M(Chronos2Adapter):
    name = "chronos2-120m"
    hf_id = "amazon/chronos-2"


class Chronos2_28M(Chronos2Adapter):
    name = "chronos2-28m"
    hf_id = "autogluon/chronos-2-small"


class Chronos2Synth(Chronos2Adapter):
    """Chronos-2 (120M architecture) trained on synthetic data only (spec §1.3, R4-E9; M9).
    Same config as chronos2-120m except the quantile head: 13 levels (0.01, 0.05, deciles,
    0.95, 0.99) instead of 21, so its output layer is ~0.5M params smaller. The deciles the
    adapter uses are all present, so forward/rollout, head, LoRA targets and structural zeros
    are inherited unchanged (the long-horizon unroll recombines over the model's own levels)."""

    name = "chronos2-synth"
    hf_id = "autogluon/chronos-2-synth"


class Chronos3_25M(Chronos3Adapter):
    name = "chronos3-25m"
    hf_id = "amazon/chronos-3-tiny"


class Chronos3_46M(Chronos3Adapter):
    name = "chronos3-46m"
    hf_id = "amazon/chronos-3-mini"


class Chronos3_156M(Chronos3Adapter):
    name = "chronos3-156m"
    hf_id = "amazon/chronos-3-small"
