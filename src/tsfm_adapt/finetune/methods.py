"""FT methods differ only in which parameters are trainable.

* ``head``: everything frozen except the adapter's pretrained output head.
* ``lora``: everything frozen; LoRA adapters (rank ``r``, alpha ``2r``, no dropout) are
  injected into the body's attention/MLP linears named by ``adapter.lora_targets``.
* ``full``: every parameter trainable.
"""

from __future__ import annotations

import re

from dataclasses import dataclass

from peft import LoraConfig, inject_adapter_in_model

from tsfm_adapt.models.base import ForecastAdapter

METHODS = ("head", "lora", "full")


@dataclass(frozen=True)
class ParamCount:
    trainable: int
    total: int
    head: int = 0  # trainable parameters that belong to the pretrained head
    lora_modules: tuple[str, ...] = ()  # modules that received LoRA adapters

    @property
    def head_share(self) -> float:
        return self.head / self.trainable if self.trainable else 0.0


def apply_method(adapter: ForecastAdapter, method: str, lora_rank: int = 8) -> ParamCount:
    module = adapter.module
    if method == "full":
        module.requires_grad_(True)
    elif method == "head":
        module.requires_grad_(False)
        matched = False
        for name, p in module.named_parameters():
            if any(name.startswith(pre) for pre in adapter.head_prefixes):
                p.requires_grad_(True)
                matched = True
        if not matched:
            raise ValueError(f"{adapter.name}: head prefixes matched no parameters")
    elif method == "lora":
        module.requires_grad_(False)
        cfg = LoraConfig(
            r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.0,
            target_modules=adapter.lora_targets,
        )
        inject_adapter_in_model(cfg, module)
        for name, p in module.named_parameters():
            p.requires_grad_("lora_" in name)
        module.to(adapter.device)
    else:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    if adapter.outside_forecast_graph:
        pat = re.compile("|".join(adapter.outside_forecast_graph))
        for name, p in module.named_parameters():
            if pat.search(name):
                p.requires_grad_(False)
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for n, p in module.named_parameters() if "lora_" not in n)
    head = sum(p.numel() for n, p in module.named_parameters()
               if p.requires_grad and any(n.startswith(pre) for pre in adapter.head_prefixes))
    lora_modules = tuple(sorted({n.rsplit(".lora_", 1)[0] for n, _ in module.named_parameters() if ".lora_" in n}))
    return ParamCount(trainable, total, head, lora_modules)
