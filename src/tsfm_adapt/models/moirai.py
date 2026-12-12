"""Moirai-2.0 and MoiraiX adapters (``uni2ts`` from the local checkout ``/srv/disk00/ctadler/uni2ts``).

Both models share Moirai's packed-token input, built here for univariate targets
exactly as ``Moirai2Forecast.predict`` / ``MoiraiXForecast.predict`` do: NaNs are
marked unobserved and zero-filled (the library's ``CausalMeanImputation`` on a
``[T, 1]`` array fills every NaN with 0), prediction tokens are zeros with
``prediction_mask`` set, ``time_id`` counts from the first observed patch, and the
module's own ``PackedStdScaler`` normalizes over observed context tokens. The forecaster
is configured with ``context_length = max_context = 4000``, the setting of the user's
GIFT-Eval runs (``gift-eval/slurm/scripts/run_eval.sh``): longer contexts keep their
last 4000 steps; shorter ones are left-padded to 4000 with copies of the first
(imputed) value and its observed flag. Pad-only patches form a separate packed sample
and RoPE is relative, so only the partially padded first patch affects the forecast;
it is reproduced here by padding to the next multiple of the patch size.

* ``Moirai2Adapter`` (``uni2ts.model.moirai2``): causal decoder emitting 4 patches
  (64 steps) from the last context token. Longer horizons follow
  ``Moirai2Forecast.forward``: the batch is expanded over the 9 quantile tracks, each
  track's predicted patches are appended as observed values (which also re-enter the
  scaler), and the next 4 patches are the ``torch.quantile`` of the 81 values per step.
* ``MoiraiXAdapter`` (``uni2ts.model.moiraix``): the ``moiraix_dec_cpm_0`` checkpoint is
  causal with ``mask_inputs`` and ``predict_next=False``, so ``MoiraiXForecast`` with the
  defaults the user's eval used (``ar_method=None``, ``single_pass_horizon=None``, no
  spread head) reads every horizon patch in one pass from its mask token, taking
  predict-token 0. The separate ``moiraix`` package differs only by an opt-in
  ``zero_unobserved_inputs`` flag (off by default), so both give the same forecast.

Head: ``out_proj``, the residual MLP mapping final hidden states to
``num_predict_token x 9 quantiles x 16`` outputs. LoRA: q/k/v/out projections and the
gated FFN (``fc1``, ``fc_gate``, ``fc2``) of every ``encoder.layers.*``; the
``in_proj`` patch embedding, ``mask_encoding`` and ``out_proj`` are excluded.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from uni2ts.model.moirai2 import Moirai2Module
from uni2ts.model.moiraix import MoiraiXModule

from tsfm_adapt.models.base import ForecastAdapter


class _MoiraiAdapter(ForecastAdapter):
    patch_size = 16
    quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    max_context = 4000

    @property
    def head_prefixes(self) -> list[str]:
        return ["out_proj."]

    @property
    def lora_targets(self) -> str:
        return r"encoder\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|ffn\.(fc1|fc_gate|fc2))"

    def _pack(self, context: torch.Tensor, horizon: int):
        """``Forecast.predict`` + ``_convert`` for one univariate target (``context_length = max_context``)."""
        P = self.module.patch_size
        x = context[:, -self.max_context :]
        observed = ~torch.isnan(x)
        # Leading NaNs are the window's left padding of a short history. GIFT-Eval hands the
        # library the short series itself, which pads it with copies of the first value
        # (observed) and marks whole pad patches as padding (sample 0). Reproduce that:
        # fill the leading NaNs with the first observed value, mark them observed, and put
        # patches that are entirely leading padding in sample 0 (all-NaN rows: unchanged).
        idx = torch.arange(x.shape[1], device=x.device)
        first = torch.where(observed.any(-1), observed.int().argmax(-1), 0)
        leading = idx[None, :] < first[:, None]
        first_val = x.gather(1, first[:, None])
        x = torch.where(leading, first_val, x)
        observed = observed | leading
        x = torch.where(observed, x, torch.zeros_like(x))
        pad = -x.shape[1] % P
        x = torch.cat([x[:, :1].expand(-1, pad), x], 1)
        observed = torch.cat([observed[:, :1].expand(-1, pad), observed], 1)
        real = torch.cat([~leading[:, :1].expand(-1, pad) & (first[:, None] == 0), ~leading], 1)
        B, nc, nf = x.shape[0], x.shape[1] // P, math.ceil(horizon / P)
        x, observed = x.view(B, nc, P), observed.view(B, nc, P)

        started = (real.view(B, nc, P) & observed).any(-1).long().cummax(-1).values
        past_time = (started.cumsum(-1) - 1).clamp(min=0)
        future_time = past_time.max(-1, keepdim=True).values + 1 + torch.arange(nf, device=x.device)
        target = torch.cat([x, x.new_zeros(B, nf, P)], 1)
        observed = torch.cat([observed, observed.new_ones(B, nf, P)], 1)
        time_id = torch.cat([past_time, future_time], 1)
        # Leading all-NaN patches are left padding: like the library's own padding of a
        # short series, they form a separate packed sample (id 0) the forecast ignores.
        sample_id = torch.cat([started, started.new_ones(B, nf)], 1)
        variate_id = torch.zeros_like(time_id)
        prediction_mask = torch.arange(nc + nf, device=x.device).expand(B, -1) >= nc
        return target, observed, sample_id, time_id, variate_id, prediction_mask, nc, nf

    def _quantile_steps(self, out: torch.Tensor, pos: int, num: int) -> torch.Tensor:
        """Token ``pos`` of a module output ``[..., N, K*Q*P]`` -> its first ``num`` predict tokens ``[..., num, Q, P]``."""
        m = self.module
        return out[..., pos, :].unflatten(-1, (m.num_predict_token, m.num_quantiles, m.patch_size))[..., :num, :, :]

    @staticmethod
    def _to_output(pred: torch.Tensor, horizon: int) -> torch.Tensor:
        """``[B, nf, Q, P]`` -> ``[B, horizon, Q]``."""
        return pred.transpose(2, 3).flatten(1, 2)[:, :horizon]


class Moirai2Adapter(_MoiraiAdapter):
    """Teacher forcing (``forward_train``): Moirai-2 is a causal decoder, so the whole
    horizon is trained in one forward over context + ground-truth target patches. The
    target tokens carry the true values (``observed`` = not NaN) but keep
    ``prediction_mask``, so the scaler sees the context only (as in the first inference
    pass). The prediction tokens of positions ``nc-1+4k`` (the anchors the inference rollout
    reads) give patches ``4k..4k+3``; block 0 is therefore exactly the ZS single pass.
    Versus the inference rollout for blocks k >= 1: the context there holds the 9 fed-back
    quantile tracks (forecast = quantile of 81 values) and they also enter the scaler; here
    one true track, context-only scaler. Pretraining (decoder-only, every position predicts
    its next ``num_predict_token`` patches under a quantile loss) is the same loss at all
    positions; we keep the anchors the inference path uses.
    """

    name = "moirai2-11m"
    hf_id = "Salesforce/moirai-2.0-R-small"
    head_definition = (
        "out_proj: residual MLP (hidden_layer, output_layer, residual_layer) mapping hidden "
        "states to 4 predict tokens x 9 quantiles x 16 steps"
    )

    teacher_forcing = (
        "causal single forward over context + true target; anchors nc-1+4k predict patches "
        "4k..4k+3; scaler = context only"
    )
    single_pass_horizon = 64

    def _load(self) -> nn.Module:
        return Moirai2Module.from_pretrained(self.hf_id).float()

    def forward_train(self, context: torch.Tensor, target: torch.Tensor, horizon: int) -> torch.Tensor:
        m = self.module
        K, P = m.num_predict_token, m.patch_size
        target_tok, observed, sample_id, time_id, variate_id, prediction_mask, nc, nf = self._pack(context, horizon)
        if nf <= K:
            return self.forward(context, horizon)
        B = context.shape[0]
        y = torch.nn.functional.pad(target[:, :horizon].to(target_tok.dtype), (0, nf * P - horizon), value=math.nan)
        y_obs = ~torch.isnan(y)
        y = torch.where(y_obs, y, torch.zeros_like(y))
        target_tok = torch.cat([target_tok[:, :nc], y.view(B, nf, P)], 1)
        observed = torch.cat([observed[:, :nc], y_obs.view(B, nf, P)], 1)
        out = m(target_tok, observed, sample_id, time_id, variate_id, prediction_mask, training_mode=False)
        chunks, done = [], 0
        while done < nf:
            step = min(K, nf - done)
            chunks.append(self._quantile_steps(out, nc - 1 + done, step))
            done += step
        return self._to_output(torch.cat(chunks, 1), horizon)

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        m = self.module
        K, Q = m.num_predict_token, m.num_quantiles
        target, observed, sample_id, time_id, variate_id, prediction_mask, nc, nf = self._pack(context, horizon)
        out = m(target, observed, sample_id, time_id, variate_id, prediction_mask, training_mode=False)
        pred = self._quantile_steps(out, nc - 1, min(nf, K))
        if nf <= K:
            return self._to_output(pred, horizon)

        def tracks(t: torch.Tensor) -> torch.Tensor:
            return t.unsqueeze(1).expand(-1, Q, *t.shape[1:])

        B, P = target.shape[0], m.patch_size
        levels = torch.tensor(m.quantile_levels, dtype=pred.dtype, device=pred.device)
        observed, sample_id, time_id, variate_id = map(tracks, (observed, sample_id, time_id, variate_id))
        context_tokens = tracks(target[:, :nc])
        filled, chunks, done = pred.transpose(1, 2).detach(), [pred], K
        while done < nf:
            step = min(K, nf - done)
            target = torch.cat([context_tokens, filled, filled.new_zeros(B, Q, nf - done, P)], 2)
            mask = tracks(prediction_mask).clone()
            mask[..., nc : nc + done] = False
            out = m(target, observed, sample_id, time_id, variate_id, mask, training_mode=False)
            samples = self._quantile_steps(out, nc + done - 1, step).transpose(1, 2).flatten(2, 3)
            pred = torch.quantile(samples, levels, dim=2).permute(1, 2, 0, 3)
            chunks.append(pred)
            filled = torch.cat([filled, pred.transpose(1, 2).detach()], 2)
            done += step
        return self._to_output(torch.cat(chunks, 1), horizon)


class MoiraiXAdapter(_MoiraiAdapter):
    name = "moiraix-dec"
    hf_id = (
        "/srv/disk00/ctadler/uni2ts/outputs/pretrain/moiraix/gift_eval_pretrain_weighted/"
        "moiraix_dec_cpm_0/HF_checkpoints/last"
    )
    head_definition = (
        "out_proj: residual MLP (hidden_layer, output_layer, residual_layer) mapping hidden "
        "states to 4 predict tokens x 9 quantiles x 16 steps (only predict-token 0 is used)"
    )

    def _load(self) -> nn.Module:
        module = MoiraiXModule.from_pretrained(self.hf_id).float()
        if module.predict_next or module.num_spread_token:
            raise ValueError(f"{self.name}: only current-token checkpoints without a spread head are supported")
        return module

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        m = self.module
        target, observed, sample_id, time_id, variate_id, prediction_mask, nc, nf = self._pack(context, horizon)
        out = m(target, observed, sample_id, time_id, variate_id, prediction_mask, training_mode=False)
        pred = out[:, nc:].unflatten(-1, (m.num_predict_token, m.num_quantiles, m.patch_size))[:, :, 0]
        return self._to_output(pred, horizon)
