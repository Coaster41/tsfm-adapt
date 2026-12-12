"""TiRex-2 adapter (``tirex-2==0.5.0``, ``from tirex2 import load_model``).

``forward`` replicates ``TiRex2.predict`` for univariate targets in tensors: the
postprocessor's trend detection and differencing, NaN padding to the model length,
the backbone forward, band calibration (raw rows) or differencing inversion
(trending rows), and the final quantile sort. Each series is its own group, so
the attention variate mixer is a no-op and the reverse xLSTM cell and its
``combination`` projection are not used (they only see covariates). The library has
no rollout: it truncates horizons above ``future_len`` (320). As our own extension,
``forward`` rolls out in 320-step passes, appending the detached median to the context
(each pass redoes trend detection/differencing on the extended context).

TiRex-2 is a recurrent stack (bi-mLSTM / bi-sLSTM time mixers), not a transformer.
``lora_targets`` matches the body's ``nn.Linear`` layers that a univariate forecast
actually uses: the mLSTM fused q/k/v/gate input projection ``in_proj`` and its
``out_proj``, and the SwiGLU FFN ``proj_up_gate``/``proj_up``/``proj_down`` of every
xLSTM block. The sLSTM gate projection is a custom einsum module (``HeadwiseLinear``),
which peft cannot wrap; the attention variate mixer and ``combination`` are skipped
because they get no gradient on univariate inputs. The input patch embedding and the
output head (``output_patch_embedding``, a residual MLP) are excluded.

Both ``ResidualBlock`` embeddings are compiled at class level by the library; they are
switched to eager here (same math), since inductor cannot build on hosts without
Python headers and eager is simpler for fine-tuning.

Kernels: loaded with ``device="cpu"``, the sLSTM runs the pure-torch recurrence
(``slstm_torch``) and the mLSTM the chunkwise native-autograd kernel; both support
backward and also run on CUDA after ``.to("cuda")``. The CUDA Triton kernels
(``device="cuda"``) are forward-only and fall back to these same torch kernels
whenever gradients are needed.
"""

from __future__ import annotations

import torch
from tirex2 import load_model
from tirex2.model.component.residual_block import ResidualBlock
from torch import nn

from tsfm_adapt.models.base import ForecastAdapter, block_teacher_forcing


class _EagerResidualBlock(ResidualBlock):
    """``ResidualBlock`` without its class-level ``torch.compile``, which needs a working inductor toolchain."""

    __call__ = nn.Module.__call__
    _call_impl = nn.Module._call_impl


class TiRex2Adapter(ForecastAdapter):
    name = "tirex2-83m"
    hf_id = "NX-AI/TiRex-2"
    patch_size = 32
    quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    head_definition = (
        "output_patch_embedding: residual MLP (hidden_layer, output_layer, residual_layer) "
        "mapping stack-output tokens to 9 quantiles x 32 steps"
    )

    def _load(self) -> nn.Module:
        model = load_model(self.hf_id, device="cpu").model.float()
        for block in model.modules():
            if isinstance(block, ResidualBlock):
                block.__class__ = _EagerResidualBlock
        return model

    @property
    def head_prefixes(self) -> list[str]:
        return ["output_patch_embedding."]

    @property
    def lora_targets(self) -> str:
        return r"stack\.\d+\.time_mixer\.(fwd_cell\.(in_proj|out_proj)|ffn\.(proj_up_gate|proj_up|proj_down))"

    teacher_forcing = (
        "block: pass k (320 steps) forecast from context + true target[:320k]; "
        "independent batched passes (bidirectional xLSTM, no causal single-forward form)"
    )
    single_pass_horizon = 320
    # Univariate inputs never reach the variate mixer or the reverse cell's combination.
    structural_zero_grad = (r"\.variate_mixer\.", r"\.combination\.", r"\.bwd_cell\.")

    def forward_train(self, context: torch.Tensor, target: torch.Tensor, horizon: int) -> torch.Tensor:
        """Teacher forcing for H > 320: each 320-step pass sees the true history (trend
        detection/differencing redone on it), which is exactly how TiRex-2 is pretrained."""
        return block_teacher_forcing(self._single_pass, context, target, horizon, self.module.future_len)

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        outs = []
        while horizon > 0:
            step = min(horizon, self.module.future_len)
            out = self._single_pass(context, step)
            outs.append(out)
            context = torch.cat([context, out[..., len(self.quantile_levels) // 2].detach()], dim=1)
            horizon -= step
        return torch.cat(outs, dim=1)

    def _single_pass(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        m = self.module
        cfg = m.postprocessor.cfg
        B, C = context.shape

        # PostProcessor.transform_input (tta_diff=True): difference rows with a linear trend.
        should_diff = m.postprocessor._detect_trends(context, [C] * B)
        last = m.postprocessor._diff_params(context)["last_values"]
        diffed = m.postprocessor._diff_forward(context, torch.zeros(B, dtype=torch.long, device=context.device))
        x = torch.where(should_diff[:, None], diffed, context)

        # TiRex2._fix_context_size (pad_context=True): NaN future, left-pad/truncate to model length.
        x = nn.functional.pad(x, (0, m.future_len), value=torch.nan)
        total = m.context_len + m.future_len
        x = nn.functional.pad(x, (total - x.shape[-1], 0), value=torch.nan) if x.shape[-1] < total else x[:, -total:]

        batch = {
            "x": x,
            "group_vector": torch.arange(1, B + 1, device=x.device, dtype=torch.float32),
            "target_mask": torch.ones(B, dtype=torch.bool, device=x.device),
        }
        pred = m(batch)[..., : -m.output_patch_size][:, :, -m.future_len :][:, :, :horizon]  # [B, Q, H]

        # PostProcessor.transform_output: raw-row band calibration / differencing inversion.
        q_med = pred.shape[1] // 2
        med = pred[:, q_med : q_med + 1]
        offset = pred - med
        t = torch.arange(1, horizon + 1, device=pred.device, dtype=pred.dtype)
        raw = med + cfg.raw_band_scale**0.5 * t ** (cfg.raw_band_exponent - 0.5) * offset

        rss_sq = torch.cumsum(offset * offset, dim=-1)
        rss = torch.sqrt(rss_sq.clamp_min(torch.finfo(rss_sq.dtype).tiny))
        rss = torch.where(rss_sq > 0, rss, torch.zeros_like(rss))
        band = offset.sum(dim=-1, keepdim=True).sign() * rss * t ** (cfg.diff_band_exponent - 0.5)
        integrated = torch.cumsum(med, dim=-1) + cfg.diff_band_scale**0.5 * band + last[:, None, None]

        out = torch.where(should_diff[:, None, None], integrated, raw)
        return out.sort(dim=1).values.transpose(1, 2)
