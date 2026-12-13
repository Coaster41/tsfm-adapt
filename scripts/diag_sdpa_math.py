"""Diagnostic: does forcing the SDPA math backend make Chronos-3 training deterministic, and what
does it cost? 2 x 5 AdamW steps per backend from the same weights/seed, plus ms/step over 30 steps."""
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tsfm_adapt.finetune.methods import apply_method
from tsfm_adapt.models import load_adapter

name = sys.argv[1]
dev = torch.device("cuda")
torch.manual_seed(0)
ctx = torch.randn(32, 512, device=dev).cumsum(-1) + 50
y = torch.randn(32, 48, device=dev).cumsum(-1) + ctx[:, -1:]


def train(backends, steps, method="full"):
    a = load_adapter(name, dev, context_length=512, horizon=48)
    a.set_task(freq="H", domain=None)
    torch.manual_seed(0)
    apply_method(a, method)
    opt = torch.optim.AdamW([p for p in a.module.parameters() if p.requires_grad], lr=1e-4)
    a.module.train()
    torch.cuda.synchronize(); t = time.time()
    for i in range(steps):
        if i == 5:
            torch.cuda.synchronize(); t = time.time()
        opt.zero_grad()
        with sdpa_kernel(backends), torch.autocast("cuda", torch.bfloat16):
            loss = (a.forward_train(ctx, y, 48).float() - y[..., None]).abs().mean()
        loss.backward()
        opt.step()
    torch.cuda.synchronize(); ms = (time.time() - t) / max(steps - 5, 1) * 1e3
    a.module.eval()
    with torch.no_grad():
        return a.forward(ctx, 48), ms, torch.cuda.max_memory_allocated() / 2**30


ALL = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION]
for label, be in [("default", ALL), ("math", [SDPBackend.MATH])]:
    for method in ("full", "lora"):
        o1, ms, mem = train(be, 30, method)
        o2, _, _ = train(be, 30, method)
        print(name, label, method, "rel diff after 30 steps", ((o1 - o2).abs().max() / o1.abs().max()).item(),
              f"ms/step {ms:.1f} peak GiB {mem:.2f}", flush=True)
