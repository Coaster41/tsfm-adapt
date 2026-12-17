"""A7 input: inference seconds per window for every roster model (eval batch 128, bf16 autocast except
FlowState fp32, as train's ``runloop.predict``), at C in {512, 2048} and H in {12, 60}. GPU, no data:
random contexts (inference cost does not depend on values). Writes one JSON row per (model, C, H).

    apptainer exec --nv ... python scripts/slurm/measure_inference.py --out <file.jsonl> [--models a,b]
"""

from __future__ import annotations

import argparse
import json
import socket
import time
import traceback

import numpy as np
import torch

from tsfm_adapt.models import load_adapter
from tsfm_adapt.runner.hfcache import ROSTER

FP32_ZS = {"flowstate-r1.1"}
ALIAS = {"chronos2-synth": "chronos2-120m"}  # no adapter yet (train); same architecture as chronos2-120m


def time_one(ad, C: int, H: int, bf16: bool, n: int, batch: int) -> dict:
    x = torch.randn(n, C).cumsum(1).float()
    dev = ad.device

    def run(k):
        for i in range(0, k, batch):
            with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=bf16):
                ad.forward(x[i:i + batch].to(dev), H).float().cpu()

    run(batch)  # warm-up (allocations, kernels, compile)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    run(n)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"s_per_window": dt / n, "seconds": dt, "n": n, "peak_gb": torch.cuda.max_memory_allocated() / 2**30}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=",".join(ROSTER))
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    gpu = torch.cuda.get_device_name(0)
    for m in a.models.split(","):
        try:
            ad = load_adapter(ALIAS.get(m, m), device="cuda")
            ad.module.eval()
        except Exception as e:  # noqa: BLE001
            row = {"model": m, "error": f"load: {type(e).__name__}: {e}"[:500]}
            print(json.dumps(row), flush=True)
            open(a.out, "a").write(json.dumps(row) + "\n")
            continue
        for C in (512, 2048):
            for H in (12, 60):
                row = {"model": m, "as": ALIAS.get(m, m), "C": C, "H": H, "batch": a.batch, "bf16": m not in FP32_ZS,
                       "gpu": gpu, "host": socket.gethostname(), "torch": torch.__version__}
                try:
                    row.update(time_one(ad, C, H, m not in FP32_ZS, a.n, a.batch))
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    row["error"] = f"{type(e).__name__}: {e}"[:500]
                    torch.cuda.empty_cache()
                print(json.dumps(row), flush=True)
                open(a.out, "a").write(json.dumps(row) + "\n")
        del ad
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
