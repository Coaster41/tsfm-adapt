"""TimesFM adapters (``timesfm==3.0.2``): TimesFM-2.5 (``google/timesfm-2.5-200m-pytorch``)
and TimesFM-3.0 (``google/timesfm-3.0-pytorch``).

TimesFM-2.5 ``forward`` re-implements ``TimesFM_2p5_200M_torch.forecast`` under the
README's recommended ``ForecastConfig`` (``normalize_inputs``,
``use_continuous_quantile_head``, ``force_flip_invariance``, ``infer_is_positive``,
``fix_quantile_crossing``) with ``max_context`` = the input length rounded up to the patch
size: leading NaNs stripped and interior NaNs linearly interpolated, global z-norm over the
zero-padded context, per-patch running-stat RevIN, block-autoregressive decoding (128 steps
per block, the median fed back) and flip averaging. The library's KV-cached decode is
replaced by re-running the causal stack on the extended sequence, which gives the same
outputs and keeps autograd intact. Per the shared protocol the fed-back median is detached
(``_decode``): each block's outputs carry gradient, the feedback path does not.

TimesFM-3.0 ``forward`` re-implements ``TimesFM3Evaluator.predict_batch`` (the benchmark
defaults: symmetric averaging, quantile sorting, non-negative clamping, no z-norm) on top of
the model's own single-pass ``TimesFM3Torch.decode``, called without its ``no_grad`` wrapper.
Like the library's per-batch context, the input is cut to the longest observed history in the
batch rounded up to the patch size (the output is sensitive to the amount of masked padding).

Head and LoRA targets were read off ``named_modules()``. 2.5: head = the point and quantile
output ResidualBlocks; body = each layer's fused ``qkv_proj``, ``out`` and ``ff0``/``ff1``.
3.0: head = ``output_head``; body = each layer's sequence-attention q/k/v/out, the
variate-attention value/out (its q/k have no effect with a single variate) and ``ff0``/``ff1``.
"""

from __future__ import annotations

import math

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch_module
from timesfm.torch.util import revin, update_running_stats
from timesfm3 import TimesFM3Torch
from torch import nn
from torch.nn import functional as F

from tsfm_adapt.models.base import ForecastAdapter

TIMESFM3_MAX_CONTEXT = 15360


class _ZeroNaNGrad(torch.autograd.Function):
    """Identity whose backward maps NaN to 0.

    TimesFM-3's CPM RevIN refinement takes ``sqrt`` of a zero variance whenever a patch of
    model-predicted values is constant (constant context, fully masked leading patch); its
    backward is then 0 * inf = NaN where the true gradient is 0 (those values enter scaled by
    a zero sigma). Applied to the output-head logits, the only trainable input of that path.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return torch.where(torch.isnan(grad), 0.0, grad)


def _interpolate(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear interpolation of interior NaNs (edge-held at the end) as ``np.interp`` does.

    Returns the filled series (zeros before the first observation) and the leading-NaN mask.
    """
    valid = ~torch.isnan(x)
    length = x.shape[-1]
    idx = torch.arange(length, device=x.device).expand_as(x)
    prev = torch.where(valid, idx, -1).cummax(-1).values
    nxt = torch.where(valid, idx, length).flip(-1).cummin(-1).values.flip(-1)
    filled = torch.nan_to_num(x)
    x_prev = filled.gather(-1, prev.clamp(min=0))
    x_next = filled.gather(-1, nxt.clamp(max=length - 1))
    weight = (idx - prev) / (nxt - prev).clamp(min=1)
    interp = torch.where(nxt >= length, x_prev, x_prev + weight * (x_next - x_prev))
    leading = prev < 0
    return torch.where(valid, x, torch.where(leading, 0.0, interp)), leading


class TimesFMAdapter(ForecastAdapter):
    patch_size = 32
    quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class TimesFM25Adapter(TimesFMAdapter):
    name = "timesfm25-200m"
    hf_id = "google/timesfm-2.5-200m-pytorch"
    head_definition = (
        "output_projection_point (ResidualBlock -> 128 steps x [mean, 9 quantiles]) + "
        "output_projection_quantiles (ResidualBlock -> 1024-step continuous quantile head)"
    )

    def _load(self) -> nn.Module:
        module = TimesFM_2p5_200M_torch_module()
        module.load_state_dict(load_file(hf_hub_download(self.hf_id, "model.safetensors")))
        return module.float().eval()

    @property
    def head_prefixes(self) -> list[str]:
        return ["output_projection_point.", "output_projection_quantiles."]

    @property
    def lora_targets(self) -> str:
        return r"stacked_xf\.\d+\.(attn\.(qkv_proj|out)|ff0|ff1)"

    teacher_forcing = (
        "causal single forward over context + true target patches (global z-norm from the "
        "context, running RevIN over all patches); block k's median read at anchor nc-1+4k; "
        "quantile spread from anchor nc-1 as in inference"
    )
    single_pass_horizon = 128

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        return self._forward(context, horizon, None)

    def forward_train(self, context: torch.Tensor, target: torch.Tensor, horizon: int) -> torch.Tensor:
        """Teacher forcing. The inference decode re-runs the causal stack on the context
        extended by each 128-step block's median; with the truth in place of the median all
        blocks come out of one forward over context + target (the output at patch
        nc-1+4k is what the k-th decode step reads). Both flip branches get their truth
        (normalized with the context's global mean/std; the flip branch negated). Pretraining
        (decoder-only, each patch position predicts the next 128 steps) is the same loss at
        all positions; we keep the anchors and the spread-head combination of inference."""
        return self._forward(context, horizon, target)

    def _forward(self, context: torch.Tensor, horizon: int, target: torch.Tensor | None) -> torch.Tensor:
        mod = self.module
        if horizon > mod.os:
            raise ValueError(f"continuous quantile head supports horizon <= {mod.os}")
        out_len = math.ceil(horizon / mod.o) * mod.o
        max_context = min(
            math.ceil(context.shape[-1] / mod.p) * mod.p, mod.config.context_limit - out_len
        )
        x, masked = _interpolate(F.pad(context, ((-context.shape[-1]) % mod.p, 0), value=math.nan))
        x, masked = x[:, -max_context:], masked[:, -max_context:]

        is_positive = (x >= 0).all(-1)
        mu, sigma = x.mean(-1, keepdim=True), x.std(-1, keepdim=True)
        x = revin(x, mu, sigma)

        feedback = None
        if target is not None and out_len > mod.o:
            y = target[:, : out_len - mod.o].to(x.dtype)
            y_masked = torch.isnan(y)
            y = revin(torch.where(y_masked, 0.0, y), mu, sigma)
            feedback = (torch.cat([y, -y]), torch.cat([y_masked, y_masked]))
        full, spread = self._decode(torch.cat([x, -x]), torch.cat([masked, masked]), out_len, feedback)

        def flip(t: torch.Tensor) -> torch.Tensor:
            return torch.cat([t[..., :1], t[..., 1:].flip(-1)], dim=-1)

        full = (full[: len(x)] - flip(full[len(x) :])) / 2
        spread = (spread[: len(x)] - flip(spread[len(x) :])) / 2

        median = full[:, :horizon, mod.aridx : mod.aridx + 1]
        q = spread[:, :horizon, 1:] - spread[:, :horizon, mod.aridx : mod.aridx + 1] + median
        lower = q[..., :5].flip(-1).cummin(-1).values.flip(-1)
        upper = q[..., 4:].cummax(-1).values
        q = torch.cat([lower[..., :4], median, upper[..., 1:]], dim=-1)
        q = revin(q, mu, sigma, reverse=True)
        return torch.where(is_positive[:, None, None], q.clamp_min(0), q)

    def _decode(
        self, x: torch.Tensor, mask: torch.Tensor, out_len: int, feedback=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill + autoregressive decode; returns [B, out_len, 10] and the [B, 1024, 10] spread.

        With ``feedback = (values, masks)`` (normalized ground truth for the first
        ``out_len - 128`` steps) the decode is teacher-forced: one causal forward over context +
        feedback, block k read at the k-th anchor."""
        if feedback is not None:
            return self._decode_teacher_forced(x, mask, out_len, *feedback)
        mod = self.module
        b = x.shape[0]
        values, masks = x.view(b, -1, mod.p), mask.view(b, -1, mod.p)
        n = mu = sigma = torch.zeros(b, device=x.device)
        mus, sigmas = [], []

        def extend(new_values: torch.Tensor, new_masks: torch.Tensor) -> None:
            nonlocal n, mu, sigma
            for i in range(new_values.shape[1]):
                (n, mu, sigma), _ = update_running_stats(n, mu, sigma, new_values[:, i], new_masks[:, i])
                mus.append(mu)
                sigmas.append(sigma)

        extend(values, masks)
        outputs, spread = [], None
        while True:
            normed = revin(values, torch.stack(mus, 1), torch.stack(sigmas, 1))
            (_, _, out, quantile_spread), _ = mod(torch.where(masks, 0.0, normed), masks)
            outputs.append(revin(out[:, -1], mus[-1], sigmas[-1], reverse=True).view(b, mod.o, mod.q))
            if spread is None:
                spread = revin(quantile_spread[:, -1], mus[-1], sigmas[-1], reverse=True)
                spread = spread.view(b, mod.os, mod.q)
            if len(outputs) * mod.o >= out_len:
                return torch.cat(outputs, dim=1), spread
            new_values = outputs[-1][..., mod.aridx].reshape(b, mod.m, mod.p).detach()
            new_masks = torch.zeros_like(new_values, dtype=torch.bool)
            extend(new_values, new_masks)
            values, masks = torch.cat([values, new_values], 1), torch.cat([masks, new_masks], 1)


    def _decode_teacher_forced(self, x, mask, out_len, y, y_mask):
        mod = self.module
        b = x.shape[0]
        n_ctx = x.shape[1] // mod.p
        values = torch.cat([x, y], 1).view(b, -1, mod.p)
        masks = torch.cat([mask, y_mask], 1).view(b, -1, mod.p)
        n = mu = sigma = torch.zeros(b, device=x.device)
        mus, sigmas = [], []
        for i in range(values.shape[1]):
            (n, mu, sigma), _ = update_running_stats(n, mu, sigma, values[:, i], masks[:, i])
            mus.append(mu)
            sigmas.append(sigma)
        mus, sigmas = torch.stack(mus, 1), torch.stack(sigmas, 1)
        normed = revin(values, mus, sigmas)
        (_, _, out, quantile_spread), _ = mod(torch.where(masks, 0.0, normed), masks)
        anchors = n_ctx - 1 + mod.m * torch.arange(math.ceil(out_len / mod.o), device=x.device)
        outputs = revin(out[:, anchors], mus[:, anchors], sigmas[:, anchors], reverse=True)
        spread = revin(quantile_spread[:, n_ctx - 1], mus[:, n_ctx - 1], sigmas[:, n_ctx - 1], reverse=True)
        return outputs.reshape(b, -1, mod.q), spread.view(b, mod.os, mod.q)


class TimesFM3Adapter(TimesFMAdapter):
    name = "timesfm3-331m"
    # Variate attention over a single variate: softmax over one key, so the q/k path (projections,
    # their norms and the per-dim scale) gets no gradient.
    structural_zero_grad = (r"\.var_attn\.(query_proj|key_proj|query_ln|key_ln|per_dim_scale)\.",)
    hf_id = "google/timesfm-3.0-pytorch"
    head_definition = "output_head: Linear(1280 -> 64 steps x 9 quantiles)"

    def _load(self) -> nn.Module:
        module = TimesFM3Torch.from_pretrained(self.hf_id).float().eval()
        module.output_head.register_forward_hook(lambda _m, _i, out: _ZeroNaNGrad.apply(out))
        return module

    @property
    def head_prefixes(self) -> list[str]:
        return ["output_head."]

    @property
    def lora_targets(self) -> str:
        return (
            r"transformer_stack\.layers\.\d+\."
            r"(seq_attn\.(query|key|value|out)_proj|var_attn\.(value|out)_proj|ff0|ff1)"
        )

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        mod: TimesFM3Torch = self.module
        p = mod.input_patch_len
        x, masked = _interpolate(F.pad(context, ((-context.shape[-1]) % p, 0), value=math.nan))
        longest = int((~masked).sum(-1).max())
        keep = min(max(math.ceil(longest / p), 1) * p, TIMESFM3_MAX_CONTEXT)
        x, masked = x[:, -keep:], masked[:, -keep:]

        padded_horizon = math.ceil(horizon / mod.output_patch_len) * mod.output_patch_len
        q = TimesFM3Torch.decode.__wrapped__(
            mod, torch.cat([x, -x])[:, None], horizon=padded_horizon, mask=torch.cat([masked, masked])
        )[:, 0, :horizon]
        q = q.sort(-1).values
        q = (q[: len(x)] - q[len(x) :].flip(-1)) / 2

        observed = ~torch.isnan(context)
        nonnegative = observed.any(-1) & ((context >= 0) | ~observed).all(-1)
        return torch.where(nonnegative[:, None, None], q.clamp_min(0), q)
