"""Kairos adapter (authors' code: github.com/foundation-model-research/Kairos @ 16eb4b9,
weights ``mldi-lab/Kairos_{10m,23m,50m}``, Apache-2.0).

The authors' code pins ``transformers~=4.56``; this venv has transformers 5. Their
vendored T5 stack is imported unchanged (clone at ``$KAIROS_SRC``,
on the path via a ``.pth`` file) behind a few shims for names transformers 5 removed
(``find_pruneable_heads_and_indices``/``prune_linear_layer``/``model_parallel_utils``,
``get_head_mask``, ``invert_attention_mask``) and list-valued ``_tied_weights_keys``. The
model is built directly (eager attention, no meta-device init) and the safetensors loaded
with ``strict=False``: the only missing keys are ``{encoder,decoder}.embed_tokens``, which
are the same tensor as ``shared`` by construction. Checked on CPU against the authors'
code under transformers 4.56.2 (separate venv ``kairos-ref``, markov-2 only):
max abs diff 7.6e-6 on values ~50 (see gate C4).

``forward`` replicates the GIFT-Eval replication notebook (``gift-eval/notebooks/kairos.ipynb``):
context left-padded with NaN / truncated to 2048, ``generation=True``,
``infer_is_positive=True``, ``force_flip_invariance=True``. One pass emits
``num_decoder_segments x prediction_length`` steps (128 for 23m); longer horizons roll out
with the median appended to the context (``_autoregressive_generate``), each flip branch
with its own median. Per the shared protocol the fed-back median is detached.

The MoE router's load-balancing bias update (applied by the authors' code on every
forward call, including inference) is disabled, so inference is stateless; see C4 for its
effect on the published GIFT numbers.

Teacher forcing (``forward_train``): Kairos is an encoder-decoder with a bidirectional
encoder, so there is no single causal forward; block k is forecast from the context
extended by the true first ``k*128`` target steps (the flip branch gets the negated truth),
one batched forward per block. For horizons <= 128 this is the ZS path. The pretraining
objective is the same per-pass quantile loss on contexts of real data, so each block's
loss is a pretraining-style loss.

Head: ``output_patch_embedding`` (ResidualBlock d_model -> 9 quantiles x 64 steps per
decoder segment). LoRA: q/k/v/o of encoder self-attention, decoder self- and
cross-attention, and the FFN ``wi``/``wo`` of every block. Excluded: the mixture-of-size
input embedding and router, the instance-wise RoPE parameter nets, FFT norm and the head.
"""

from __future__ import annotations

import glob
import os
import sys
import types

import torch
from torch import nn
from torch.nn import functional as F

from tsfm_adapt.models.base import ForecastAdapter, block_teacher_forcing
from tsfm_adapt.settings import get_settings

KAIROS_CONTEXT = 2048
HF_HOME = str(get_settings().hf_home)  # $HF_HOME still overrides (docs/CONTRACTS.md §1)


def _shim_transformers() -> None:
    import transformers.pytorch_utils as pu

    def _unsupported(*a, **k):
        raise NotImplementedError("head pruning is not supported")

    for name in ("find_pruneable_heads_and_indices", "prune_linear_layer"):
        if not hasattr(pu, name):
            setattr(pu, name, _unsupported)
    if not hasattr(pu, "ALL_LAYERNORM_LAYERS"):
        pu.ALL_LAYERNORM_LAYERS = [nn.LayerNorm]
    try:
        import transformers.utils.model_parallel_utils  # noqa: F401
    except ImportError:
        m = types.ModuleType("transformers.utils.model_parallel_utils")
        m.assert_device_map = lambda *a, **k: None
        m.get_device_map = lambda *a, **k: None
        sys.modules["transformers.utils.model_parallel_utils"] = m


def _kairos_classes():
    _shim_transformers()
    from tsfm.model.kairos import KairosConfig, KairosModel
    from tsfm.model.kairos import modeling_t5_instance_rope as mt

    KairosModel._tied_weights_keys = None
    for c in vars(mt).values():
        if isinstance(c, type) and isinstance(getattr(c, "_tied_weights_keys", None), list):
            c._tied_weights_keys = None

    def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
        if head_mask is not None:
            raise NotImplementedError
        return [None] * num_hidden_layers

    def invert_attention_mask(self, m):
        ext = m[:, None, :, :] if m.dim() == 3 else m[:, None, None, :]
        ext = ext.to(dtype=self.dtype)
        return (1.0 - ext) * torch.finfo(self.dtype).min

    if not hasattr(mt.T5Stack, "get_head_mask"):
        mt.T5Stack.get_head_mask = get_head_mask
    if not hasattr(mt.T5Stack, "invert_attention_mask"):
        mt.T5Stack.invert_attention_mask = invert_attention_mask
    return KairosConfig, KairosModel


def _snapshot(repo: str) -> str:
    hits = glob.glob(f"{HF_HOME}/models--{repo.replace('/', '--')}/snapshots/*/")
    if not hits:
        from huggingface_hub import snapshot_download

        return snapshot_download(repo)
    return hits[0]


class KairosAdapter(ForecastAdapter):
    # The decoder starts from identical placeholder tokens, which stay identical through
    # every block, so decoder self-attention weights (q, k, the instance-wise RoPE net) cannot
    # change the output at any horizon (grads ~1e-16).
    structural_zero_grad = (r"decoder\.block\.\d+\.layer\.0\.SelfAttention\.(q|k|rotary_emb)\.",)
    patch_size = 128
    quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    head_definition = (
        "output_patch_embedding: ResidualBlock (hidden/output/residual Linear) mapping each "
        "decoder segment's final hidden state to 9 quantiles x 64 steps"
    )
    teacher_forcing = (
        "block: pass k (128 steps) forecast from context + true target[:128k] "
        "(flip branch: negated truth); independent batched passes"
    )

    def _load(self) -> nn.Module:
        from safetensors.torch import load_file

        KairosConfig, KairosModel = _kairos_classes()
        path = _snapshot(self.hf_id)
        cfg = KairosConfig.from_pretrained(path)
        cfg._attn_implementation = "eager"
        model = KairosModel(cfg)
        res = model.load_state_dict(load_file(os.path.join(path, "model.safetensors")), strict=False)
        tied = {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}
        if set(res.missing_keys) - tied or res.unexpected_keys:
            raise RuntimeError(f"{self.name}: unexpected state-dict mismatch {res}")
        assert model.encoder.embed_tokens is model.shared and model.decoder.embed_tokens is model.shared
        # The MoE router's Gate adds ``update_bias_rate * load_error`` to its ``bias`` buffer
        # on every forward call, in eval mode and under no_grad too, so the authors' forecasts
        # depend on call history and the router would drift during FT whatever the method.
        # Frozen here (rate 0): stateless, order-independent inference (DECISIONS.md).
        from tsfm.model.kairos.moe import Gate

        for mod in model.modules():
            if isinstance(mod, Gate):
                mod.update_bias_rate = 0.0
        model.encoder.config.use_cache = False
        model.decoder.config.use_cache = False
        self.single_pass_horizon = model.num_segments * cfg.prediction_length
        return model.float().eval()

    @property
    def head_prefixes(self) -> list[str]:
        return ["output_patch_embedding."]

    @property
    def lora_targets(self) -> str:
        return (
            r"(encoder|decoder)\.block\.\d+\.layer\.\d+\."
            r"((SelfAttention|EncDecAttention)\.[qkvo]|DenseReluDense\.w[io])"
        )

    @staticmethod
    def _pad_or_truncate(x: torch.Tensor) -> torch.Tensor:
        """gift-eval notebook ``pad_or_truncate(max_length=2048, pad_value=nan)``."""
        if x.shape[-1] >= KAIROS_CONTEXT:
            return x[:, -KAIROS_CONTEXT:]
        return F.pad(x, (KAIROS_CONTEXT - x.shape[-1], 0), value=float("nan"))

    def _pass(self, ctx: torch.Tensor, step: int) -> torch.Tensor:
        """One ``self(past_target, prediction_length)`` call -> [B, Q, step]."""
        try:
            out = self.module(past_target=ctx, prediction_length=step)
        except AssertionError:
            # The library asserts its quantile output is NaN-free. That only fires once
            # fine-tuned weights have blown up: return NaN so the loop records divergence.
            return ctx.new_full((len(ctx), len(self.quantile_levels), step), float("nan"))
        return out.prediction_outputs[..., :step]

    def _branch(self, ctx: torch.Tensor, horizon: int, target: torch.Tensor | None) -> torch.Tensor:
        """``_autoregressive_generate`` for one flip branch -> [B, horizon, Q]."""
        block = self.single_pass_horizon
        if target is not None and horizon > block:
            return block_teacher_forcing(
                lambda c, h: self._pass(c, h).transpose(1, 2), ctx, target, horizon, block)
        mid = self.quantile_levels.index(0.5)
        outs, done = [], 0
        while done < horizon:
            step = min(block, horizon - done)
            q = self._pass(ctx, step)
            outs.append(q)
            done += step
            if done < horizon:
                ctx = torch.cat([ctx, q[:, mid].detach()], dim=-1)
        return torch.cat(outs, dim=-1).transpose(1, 2)

    def _forward(self, context: torch.Tensor, horizon: int, target: torch.Tensor | None) -> torch.Tensor:
        x = self._pad_or_truncate(context)
        positive = ~(x < 0).any(dim=1)  # infer_is_positive: NaN compares False
        pred = self._branch(x, horizon, target)
        flipped = self._branch(-x, horizon, None if target is None else -target)
        pred = (pred - flipped.flip(-1)) / 2
        return torch.where(positive[:, None, None], pred.clamp_min(0.0), pred)

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        return self._forward(context, horizon, None)

    def forward_train(self, context: torch.Tensor, target: torch.Tensor, horizon: int) -> torch.Tensor:
        return self._forward(context, horizon, target)


class Kairos10M(KairosAdapter):
    name = "kairos-10m"
    hf_id = "mldi-lab/Kairos_10m"


class Kairos23M(KairosAdapter):
    name = "kairos-23m"
    hf_id = "mldi-lab/Kairos_23m"


class Kairos50M(KairosAdapter):
    name = "kairos-50m"
    hf_id = "mldi-lab/Kairos_50m"
