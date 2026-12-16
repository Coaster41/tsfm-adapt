"""C2 environment check, run inside the image by denali_check_env.sbatch (also works on markov-2).

Prints and writes JSON: torch/CUDA/cuDNN, arch list and device capability (sm_120 on the Pro 6000), a GPU
matmul in fp32 and bf16 checked against the CPU, and one ZS forward per model (chronos2-28m, kairos-23m,
moirai2-11m) on the fixed inputs of the markov-2 image test, compared with the A5000 reference outputs
($NAS_ROOT/envs/checkenv_ref/). Also a small inference timing (s/window) for those models.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

MODELS = ("chronos2-28m", "kairos-23m", "moirai2-11m")


def inputs():
    rng = np.random.default_rng(0)
    B, C = 16, 512
    t = np.arange(C)
    x = np.stack([10 + np.cumsum(rng.normal(size=C)) * 0.3 + 3 * np.sin(2 * np.pi * t / (24 if i % 2 else 7))
                  for i in range(B)]).astype(np.float32)
    x[2, :100] = np.nan
    x[3, :300] = np.nan
    x[5, 200:210] = np.nan
    return x


def main(out: str) -> int:
    res = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "arch_list": torch.cuda.get_arch_list(),
           "cuda_available": torch.cuda.is_available(), "host": os.uname().nodename, "ok": True, "errors": []}
    if not torch.cuda.is_available():
        res.update(ok=False, errors=["CUDA not available"])
    else:
        cap = torch.cuda.get_device_capability(0)
        res.update(gpu=torch.cuda.get_device_name(0), capability=f"sm_{cap[0]}{cap[1]}",
                   gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
        res["arch_supported"] = f"sm_{cap[0]}{cap[1]}" in res["arch_list"]
        g = torch.Generator().manual_seed(0)
        a, b = torch.randn(4096, 4096, generator=g), torch.randn(4096, 4096, generator=g)
        ref = (a.double() @ b.double())
        for dt in (torch.float32, torch.bfloat16):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c = (a.cuda().to(dt) @ b.cuda().to(dt)).float().cpu()
            torch.cuda.synchronize()
            rel = float(((c.double() - ref).norm() / ref.norm()).item())
            res[f"matmul_{str(dt).split('.')[-1]}"] = {"rel_err": rel, "seconds": time.perf_counter() - t0}
            if rel > (1e-3 if dt == torch.float32 else 2e-2):
                res["ok"] = False
                res["errors"].append(f"matmul {dt} rel_err {rel}")
        from tsfm_adapt.models import load_adapter
        x = inputs()
        refdir = Path(os.environ["NAS_ROOT"]) / "envs" / "checkenv_ref"
        res["zs"] = {}
        for m in MODELS:
            try:
                ad = load_adapter(m, device="cuda")
                ad.module.eval()
                with torch.no_grad():
                    y = ad.forward(torch.tensor(x, device="cuda"), 48).float().cpu().numpy()
                r = {"finite": bool(np.isfinite(y).all()), "shape": list(y.shape)}
                rp = refdir / f"a5000_gpu_{m}.npy"
                if rp.exists():
                    yr = np.load(rp)
                    r["max_rel_vs_a5000"] = float(np.nanmax(np.abs(y - yr) / (np.abs(yr) + 1e-6)))
                    r["bit_identical_vs_a5000"] = bool(np.array_equal(y, yr, equal_nan=True))
                xb = torch.randn(1024, 512).cumsum(1)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=m != "flowstate-r1.1"):
                    for i in range(0, 1024, 128):
                        ad.forward(xb[i:i + 128].cuda(), 48).float().cpu()
                torch.cuda.synchronize()
                r["s_per_window_c512_h48"] = (time.perf_counter() - t0) / 1024
                res["zs"][m] = r
                if not r["finite"]:
                    res["ok"] = False
                    res["errors"].append(f"{m}: non-finite forecast")
            except Exception as e:  # noqa: BLE001
                res["ok"] = False
                res["errors"].append(f"{m}: {type(e).__name__}: {e}"[:400])
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
