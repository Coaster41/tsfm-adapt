"""A4 summary: k concurrent FT runs per GPU (plain / MPS) -> results/r3/packing/summary.md.

Per (model, method, mode, k): per-run slowdown = mean wall time / plain k=1 wall time;
aggregate throughput gain = k / slowdown (runs per hour relative to one run per GPU);
GPU utilisation and CPU cores used per run (each run is one Python process, num_workers=0).
Every packed run (k>1) is a shared-GPU run by construction and is flagged as such.
"""
from pathlib import Path

import pandas as pd

src = Path("results/r3/packing/rows.jsonl")
d = pd.read_json(src, lines=True)
d = d[d.status == "ok"].drop_duplicates(["model", "method", "k", "mode"], keep="last")
base = d[(d.k == 1) & (d["mode"] == "plain")].set_index(["model", "method"]).wall_s_mean
d["slowdown"] = [r.wall_s_mean / base[(r.model, r.method)] for _, r in d.iterrows()]
d["gain"] = d.k / d.slowdown
d["runs_per_h"] = d.k * 3600 / d.wall_s_mean * (2000 / d.steps)  # at 2000 steps per run, FT steps only
d["gpu_shared"] = d.k > 1


def piv(col, fmt):
    p = d.pivot_table(index=["model", "method"], columns=["mode", "k"], values=col)
    p.columns = [f"{m} k={k}" for m, k in p.columns]
    return p.map(lambda v: fmt.format(v) if pd.notna(v) else "")


out = ["# A4: packing k concurrent FT runs per GPU", "",
       f"Source: `{src}` (job 43500, `scripts/packing_bench.py`; 300 FT steps per run, batch 32, ctx 512/H 48, "
       "bf16, num_workers 0, 4 pinned cores per run, 16 cores total; MPS k=1 = plain k=1). "
       "Every k>1 run shares its GPU and is flagged `gpu_shared`.", "",
       "## Aggregate throughput gain (k / per-run slowdown; 1.00 = one run per GPU)", "",
       piv("gain", "{:.2f}").to_markdown(), "",
       "## Per-run slowdown (wall time vs one run alone)", "", piv("slowdown", "{:.2f}").to_markdown(), "",
       "## GPU utilisation (%, mean over the group)", "", piv("gpu_util_mean", "{:.0f}").to_markdown(), "",
       "## CPU cores used per run (mean)", "", piv("cpu_cores_used_mean", "{:.2f}").to_markdown(), "",
       "## Single-run wall time and memory (k=1)", "",
       d[(d.k == 1)][["model", "method", "wall_s_mean", "gpu_mem_max_mib"]].round(1).to_markdown(index=False), ""]
g = d.groupby(["mode", "k"]).gain.median().round(2)
out += ["## Reading", "",
        "- Median aggregate gain over models × methods: " + ", ".join(f"{m} k={k}: ×{v}" for (m, k), v in g.items()) + ".",
        "- One run alone keeps the GPU 14–35% busy and one CPU core at ~100%. Small-model FT is bound by "
        "Python and kernel-launch overhead, not by GPU compute, which is why packing pays.",
        "- CPU bottleneck point: every run saturates exactly one core and no more (data loading is in-process). "
        "k runs per GPU therefore need k cores: k=4 on 8 GPUs = 32 of markov-2's 64 cores. The CPU binds only above "
        "~8 runs per GPU (or above the 6 cores per GPU job that `timing.sbatch` requests, so jobs must ask for ≥k+1 cores).",
        "- The GPU saturates first: plain mode reaches 70–98% utilisation at k=2–4. FlowState (fp32 FFT path, "
        "~0.9 s/step, 5.5–6.8 GB) reads >=93% from k=2 yet still gains x2.4-3.3 at k=4 (utilisation counts busy time, not SM occupancy). MPS beats plain at k=3–4 for every model (fewer context switches).",
        "- Caveat: FT steps only, with no validation passes. Eval is also launch-bound, so the gain should carry over, "
        "but the grid cost model applies the measured gain (best over k and mode, min over methods) only to models "
        "that were measured; unmeasured models get ×1.", ""]
Path("results/r3/packing/summary.md").write_text("\n".join(out))
print("\n".join(out[-8:]))
