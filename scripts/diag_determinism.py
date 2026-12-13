"""Diagnostic: is a model's GPU forward/backward deterministic? Same input twice, fp32 eval
forward; then 2 x (5 AdamW steps from the same weights, same seed) and compare."""
import sys

import torch

from tsfm_adapt.finetune.methods import apply_method
from tsfm_adapt.models import load_adapter

name = sys.argv[1]
det = len(sys.argv) > 2 and sys.argv[2] == "det"
if det:
    torch.use_deterministic_algorithms(True, warn_only=True)
dev = torch.device("cuda")
torch.manual_seed(0)
ctx = torch.randn(32, 512, device=dev).cumsum(-1) + 50
y = torch.randn(32, 48, device=dev).cumsum(-1) + ctx[:, -1:]


def fresh():
    a = load_adapter(name, dev, context_length=512, horizon=48)
    a.set_task(freq="H", domain=None)
    return a


a = fresh()
a.module.eval()
with torch.no_grad():
    o1, o2 = a.forward(ctx, 48), a.forward(ctx, 48)
    with torch.autocast("cuda", torch.bfloat16):
        b1, b2 = a.forward(ctx, 48), a.forward(ctx, 48)
print(name, "det" if det else "default", "fp32 fwd max rel diff", ((o1 - o2).abs().max() / o1.abs().max()).item(),
      "| bf16 fwd", ((b1 - b2).abs().max() / b1.abs().max()).item(), flush=True)
outs = []
for rep in range(2):
    a = fresh()
    torch.manual_seed(0)
    apply_method(a, "full")
    opt = torch.optim.AdamW([p for p in a.module.parameters() if p.requires_grad], lr=1e-4)
    a.module.train()
    for _ in range(5):
        opt.zero_grad()
        with torch.autocast("cuda", torch.bfloat16):
            loss = (a.forward_train(ctx, y, 48).float() - y[..., None]).abs().mean()
        loss.backward()
        opt.step()
    a.module.eval()
    with torch.no_grad():
        outs.append(a.forward(ctx, 48))
print(name, "after 5 steps, 2 identical runs: max rel diff", ((outs[0] - outs[1]).abs().max() / outs[0].abs().max()).item(), flush=True)
