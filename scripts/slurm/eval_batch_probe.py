"""Evaluation-batch OOM probe (M10): per model, the largest evaluation batch at C 2048 / H 60 that fits on
this GPU **inside one packed slot** (memory fraction 1/k, default k = 4) **with the training state of a
full-FT run still resident** (weights, AdamW moments, one bf16 training step at micro-batch 32 done):
that is the memory a validation pass sees in the middle of a run. Random contexts (memory depends only on
shapes). Probes bf16 autocast and fp32 (fp32 follow-ups). Writes one JSON file; `--yaml` turns a set of
probe files into configs/protocol_microbatch.yaml.

    apptainer exec --nv ... python scripts/slurm/eval_batch_probe.py --models a,b --out probe.json [--pack 4]
    python scripts/slurm/eval_batch_probe.py --yaml probe.json [...] > configs/protocol_microbatch.yaml

Frozen value = half of the largest passing power of two (headroom for fragmentation over a long run),
at least 32, at most 1024 (larger batches do not speed up evaluation on an A5000).
"""

from __future__ import annotations

import argparse
import gc
import json
import socket
import sys
import time
from pathlib import Path

C, H, TRAIN_MB = 2048, 60, 32
BATCHES = [32, 64, 128, 256, 512, 1024, 2048, 4096]
FREEZE_MIN, FREEZE_MAX = 32, 1024
# Models whose adapter is not on this branch yet: probe the same architecture (memory depends only on shapes).
ALIAS = {"chronos2-synth": "chronos2-120m"}


def _free():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def probe_model(name: str, fp32: bool, frac: float) -> dict:
    import torch

    from tsfm_adapt.finetune.loop import scaled_pinball
    from tsfm_adapt.finetune.methods import apply_method
    from tsfm_adapt.models import load_adapter

    from tsfm_adapt.models import REGISTRY
    torch.manual_seed(0)
    use = name if name in REGISTRY else ALIAS[name]
    ad = load_adapter(use, device="cuda")
    apply_method(ad, "full")
    ad.module.train()
    params = [p for p in ad.module.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5)
    levels = torch.tensor(ad.quantile_levels, device="cuda")
    ac = dict(device_type="cuda", dtype=torch.bfloat16, enabled=not fp32)
    out = {"model": name, "probed_as": use, "precision": "fp32" if fp32 else "bf16", "memory_fraction": frac}
    torch.cuda.reset_peak_memory_stats()
    try:  # one training step: optimizer state allocated, as during a run
        x = torch.randn(TRAIN_MB, C + H, device="cuda").cumsum(1)
        with torch.autocast(**ac):
            q = ad.forward_train(x[:, :C], x[:, C:], H)
        loss = scaled_pinball(q.float(), x[:, C:], x[:, :C], levels)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        out["train_ok"] = True
    except torch.cuda.OutOfMemoryError:
        out["train_ok"] = False
    out["train_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    del x
    _free()
    out["resident_gb"] = torch.cuda.memory_allocated() / 1e9
    ad.module.eval()
    ok, peaks = [], {}
    for b in BATCHES if out["train_ok"] else []:
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.no_grad(), torch.autocast(**ac):
                for _ in range(2):
                    xb = torch.randn(b, C, device="cuda").cumsum(1)
                    ad.forward(xb, H).float().cpu()
                    del xb
            torch.cuda.synchronize()
            ok.append(b)
            peaks[b] = torch.cuda.max_memory_allocated() / 1e9
        except torch.cuda.OutOfMemoryError:
            break
        finally:
            _free()
    out["eval_ok"], out["eval_peak_gb"] = ok, peaks
    out["max_ok"] = max(ok) if ok else None
    del ad, opt, params
    _free()
    return out


def run(a) -> int:
    import torch
    frac = 1.0 / a.pack
    torch.cuda.set_per_process_memory_fraction(frac)
    res = {"host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0),
           "gpu_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9, "C": C, "H": H,
           "train_micro_batch": TRAIN_MB, "pack": a.pack, "torch": torch.__version__,
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": []}
    for m in a.models.split(","):
        for fp32 in (False, True):
            t0 = time.time()
            try:
                r = probe_model(m, fp32, frac)
            except Exception as e:  # a broken backend must not hide the others
                r = {"model": m, "precision": "fp32" if fp32 else "bf16", "error": repr(e)[:500]}
            r["wall_s"] = round(time.time() - t0, 1)
            print(json.dumps(r), flush=True)
            res["rows"].append(r)
            Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


def freeze(max_ok: int | None) -> int | None:
    if not max_ok:
        return None
    return max(FREEZE_MIN, min(FREEZE_MAX, max_ok // 2))


def to_yaml(files: list[str]) -> int:
    """Per model: the largest probed k at which the bf16 and fp32 training steps fit and some evaluation
    batch passes gives ``max_pack`` and the frozen evaluation batches (a run with fewer processes on the
    GPU has more memory, so the batch stays safe)."""
    rows, meta = {}, []
    for f in files:
        d = json.loads(Path(f).read_text())
        meta.append(f"{d['gpu']} ({d['host']}), k = {d['pack']} (memory fraction {1 / d['pack']:.2f}), {d['utc']}")
        for r in d["rows"]:
            rows.setdefault(r["model"], {}).setdefault(int(d["pack"]), {})[r["precision"]] = r
    print("# Micro-batch and evaluation batch (protocol v6.2 M10). Written by scripts/slurm/eval_batch_probe.py --yaml.")
    print("# Training micro-batch 32 everywhere. Evaluation batch per model from an OOM probe at C 2048 / H 60 on the")
    print("# model's cluster, inside one packed slot (memory 1/k of the GPU) with a full-FT run's training state resident")
    print("# (weights, AdamW moments, one training step at micro-batch 32); frozen = half the largest passing power of")
    print("# two, in [32, 1024]. max_pack = the largest probed k at which that fits (runner/submit.py caps k with it).")
    print("# FlowState evaluation batch 32 (M10).")
    for m in meta:
        print(f"# probe: {m}")
    print(f"train_micro_batch: {TRAIN_MB}")
    print("probe: {C: %d, H: %d}" % (C, H))
    print("eval_batch:")
    for m in sorted(rows):
        ok = [k for k, pr in rows[m].items()
              if all(pr.get(x, {}).get("train_ok") and pr.get(x, {}).get("max_ok") for x in ("bf16", "fp32"))]
        if not ok:
            print(f"  {m}: {{bf16: null, fp32: null, max_pack: 0}}  # PROBE FAILED at every k {sorted(rows[m])}")
            continue
        k = max(ok)
        b, f = rows[m][k]["bf16"], rows[m][k]["fp32"]
        fails = sorted(x for x in rows[m] if x > k)
        note = (f"k {k}: max ok bf16 {b['max_ok']} / fp32 {f['max_ok']}, train peak {b['train_peak_gb']:.1f} / "
                f"{f['train_peak_gb']:.1f} GB" + (f"; full-FT training step OOM at k {fails}" if fails else "")
                + (f"; probed as {b['probed_as']}" if b.get("probed_as", m) != m else ""))
        print(f"  {m}: {{bf16: {freeze(b['max_ok'])}, fp32: {freeze(f['max_ok'])}, max_pack: {k}}}  # {note}")
    print("  flowstate-r1.1: {bf16: 32, fp32: 32, max_pack: 1}  # M10: fixed (FlowState evaluates in fp32); Denali")
    print("# Other Denali models: probed on the Pro 6000 after its speed check (pending).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--pack", type=int, default=4)
    ap.add_argument("--yaml", nargs="*", default=None)
    a = ap.parse_args()
    if a.yaml is not None:
        return to_yaml(a.yaml)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
