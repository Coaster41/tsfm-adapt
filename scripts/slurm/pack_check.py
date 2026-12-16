"""GPU packing check (markov-2): do k runner processes sharing one GPU give bit-identical results to one
process alone, and how much slower is each? Inside the image, one GPU, writes only under --out (local disk).

    python scripts/slurm/pack_check.py --out DIR [--models chronos2-28m,toto2-22m] [--ks 2,3,4] [--steps 40]

Each worker (same seed, same synthetic data) runs, per model: a ZS forward at eval batch 128 (bf16 autocast),
then ``--steps`` optimizer steps of full fine-tuning and of LoRA (AdamW, batch 32, bf16 autocast,
scaled pinball on ``forward_train``, the settings of train's loop: deterministic cuBLAS workspace,
cudnn.deterministic, no cudnn autotune). It records sha256 of the ZS output, of every step's loss and of
the trained parameters, plus wall time. The driver runs one worker alone twice (repeatability), then k
identical workers at once for each k, and compares every hash with the solo run. Result: DIR/pack_check.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # as train's run.py, before CUDA init

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def _sha(t) -> str:
    import torch
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def worker(models: list[str], steps: int, out: Path) -> None:
    import numpy as np
    import torch

    from tsfm_adapt.finetune.loop import scaled_pinball
    from tsfm_adapt.finetune.methods import apply_method
    from tsfm_adapt.models import load_adapter

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dev = "cuda"
    rng = np.random.default_rng(0)
    C, H = 512, 48
    t = np.arange(C + H)
    base = np.stack([10 + np.cumsum(rng.normal(size=C + H)) * 0.3 + 3 * np.sin(2 * np.pi * t / (24 if i % 2 else 7))
                     for i in range(256)]).astype(np.float32)
    ctx_all, tgt_all = torch.tensor(base[:, :C]), torch.tensor(base[:, C:])
    res = {"pid": os.getpid(), "models": {}}
    t_all = time.time()
    for m in models:
        r = {}
        torch.manual_seed(0)
        ad = load_adapter(m, device=dev)
        ad.module.eval()
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            y = ad.forward(ctx_all[:128].to(dev), H)
        torch.cuda.synchronize()
        r["zs_sha"], r["zs_s"] = _sha(y), time.time() - t0
        del ad
        for method in ("full", "lora"):
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            ad = load_adapter(m, device=dev)
            apply_method(ad, method)
            ad.module.train()
            trainable = [p for p in ad.module.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=1e-4)
            levels = torch.tensor(ad.quantile_levels, device=dev)
            g = torch.Generator().manual_seed(0)
            losses = []
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(steps):
                idx = torch.randint(0, len(base), (32,), generator=g)
                c, y_ = ctx_all[idx].to(dev), tgt_all[idx].to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", torch.bfloat16):
                    q = ad.forward_train(c, y_, H)
                loss = scaled_pinball(q, y_, c, levels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                losses.append(loss.detach())
            torch.cuda.synchronize()
            r[f"{method}_s"] = time.time() - t0
            r[f"{method}_loss_sha"] = _sha(torch.stack(losses))
            r[f"{method}_param_sha"] = hashlib.sha256(b"".join(
                _sha(p).encode() for p in trainable)).hexdigest()
            r[f"{method}_last_loss"] = float(losses[-1])
            del ad, opt
            torch.cuda.empty_cache()
        res["models"][m] = r
    res["wall_s"] = time.time() - t_all
    res["max_mem_gb"] = torch.cuda.max_memory_reserved() / 1e9
    out.write_text(json.dumps(res, indent=1))


def driver(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def run(tag: str, k: int) -> list[dict]:
        procs = [subprocess.Popen([sys.executable, __file__, "--worker", "--models", a.models, "--steps", str(a.steps),
                                   "--out", str(out / f"{tag}_{i}.json")]) for i in range(k)]
        t0 = time.time()
        rcs = [p.wait() for p in procs]
        if any(rcs):
            raise SystemExit(f"{tag}: worker exit codes {rcs}")
        res = [json.loads((out / f"{tag}_{i}.json").read_text()) for i in range(k)]
        print(f"[pack_check] {tag}: k={k} wall {time.time() - t0:.0f} s", flush=True)
        return res

    keys = ("zs_sha", "full_loss_sha", "full_param_sha", "lora_loss_sha", "lora_param_sha")
    solo = run("solo_a", 1)[0]
    solo_b = run("solo_b", 1)[0]
    summary = {"gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
                                     capture_output=True, text=True).stdout.strip(),
               "models": a.models, "steps": a.steps, "solo_wall_s": solo["wall_s"],
               "solo_repeatable": all(solo["models"][m][k] == solo_b["models"][m][k]
                                      for m in solo["models"] for k in keys),
               "solo_mismatch": [f"{m}:{k}" for m in solo["models"] for k in keys
                                 if solo["models"][m][k] != solo_b["models"][m][k]],
               "packed": {}}
    for k in [int(x) for x in a.ks.split(",")]:
        rs = run(f"pack{k}", k)
        mism = [f"slot{i}:{m}:{key}" for i, r in enumerate(rs) for m in r["models"] for key in keys
                if r["models"][m][key] != solo["models"][m][key]]
        walls = [r["wall_s"] for r in rs]
        train_slow = {m: max(r["models"][m]["full_s"] + r["models"][m]["lora_s"] for r in rs)
                      / (solo["models"][m]["full_s"] + solo["models"][m]["lora_s"]) for m in solo["models"]}
        summary["packed"][k] = {"bit_identical": not mism, "mismatch": mism[:20],
                                "slowdown_wall": max(walls) / solo["wall_s"], "slowdown_train": train_slow,
                                "throughput_gain": k * solo["wall_s"] / max(walls),
                                "max_mem_gb": max(r["max_mem_gb"] for r in rs)}
    (out / "pack_check.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    ok = summary["solo_repeatable"] and all(v["bit_identical"] for v in summary["packed"].values())
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="chronos2-28m,toto2-22m")
    ap.add_argument("--ks", default="2,3,4")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--worker", action="store_true")
    a = ap.parse_args()
    if a.worker:
        worker(a.models.split(","), a.steps, Path(a.out))
        return 0
    return driver(a)


if __name__ == "__main__":
    sys.exit(main())
