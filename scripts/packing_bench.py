"""A4: throughput of k concurrent FT runs on one GPU (plain multi-process, optionally NVIDIA MPS).

Run inside ONE single-GPU Slurm allocation with >= 16 CPUs:
    srun ... --gres=gpu:1 --cpus-per-task=16 python scripts/packing_bench.py --out results/r3/packing
Each worker = one fixed-length FT run (no early stopping; ``steps`` AdamW steps + one val pass
at the end), num_workers=0, pinned to its own slice of the allocation's cores (taskset).
Per (model, method, k, mode) the parent records every worker's wall time, steps/s, CPU
utilisation (process CPU time / wall, in cores) and samples GPU utilisation.
Aggregate throughput = k / mean worker wall (runs/hour, at this run length); slowdown =
mean wall_k / wall_1.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

MODELS = ["chronos2-28m", "toto2-22m", "timestral-5m", "moirai2-11m", "flowstate-r1.1"]


def worker(model: str, method: str, steps: int, out: str) -> None:
    import torch

    from tsfm_adapt.finetune.loop import FTConfig, finetune
    from tsfm_adapt.protocol.common import Data, Task, grid_for, make_adapter

    dev = torch.device("cuda")
    data = Data(Task("m4_hourly", "short", 512, max_val_windows=128, max_test_windows=128))
    a = make_adapter(model, dev, data)
    lr = grid_for(model, method)[1]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c0 = resource.getrusage(resource.RUSAGE_SELF)
    res = finetune(a, data.train(4096), data.val,
                   FTConfig(method=method, lr=lr, max_steps=steps, eval_every=steps, early_stopping=False,
                            max_val_windows=128, num_workers=0))
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    c1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (c1.ru_utime - c0.ru_utime) + (c1.ru_stime - c0.ru_stime)
    Path(out).write_text(json.dumps({"wall_s": wall, "steps": res.steps, "cpu_s": cpu,
                                     "cpu_cores_used": cpu / wall, "torch_threads": torch.get_num_threads()}))


def gpu_sampler(stop: threading.Event, samples: list) -> None:
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits",
                                  "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
                                 capture_output=True, text=True, timeout=10).stdout.strip().split(", ")
            samples.append((float(out[0]), float(out[1])))
        except Exception:  # noqa: BLE001
            pass
        stop.wait(1.0)


def run_group(model: str, method: str, k: int, steps: int, cores: list[int], tmp: Path, env: dict) -> dict:
    per = max(1, len(cores) // 4)  # fixed core slice per worker, independent of k
    procs, outs = [], []
    for i in range(k):
        mine = cores[i * per:(i + 1) * per]
        out = tmp / f"{model}_{method}_{k}_{i}.json"
        out.unlink(missing_ok=True)
        e = {**env, "OMP_NUM_THREADS": str(len(mine))}
        cmd = ["taskset", "-c", ",".join(map(str, mine)), sys.executable, __file__, "--worker", model, method,
               str(steps), str(out)]
        procs.append(subprocess.Popen(cmd, env=e, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True))
        outs.append(out)
    stop, samples = threading.Event(), []
    th = threading.Thread(target=gpu_sampler, args=(stop, samples), daemon=True)
    th.start()
    errs = [p.communicate()[1] for p in procs]
    stop.set()
    th.join()
    res = []
    for o, p, err in zip(outs, procs, errs):
        if p.returncode != 0 or not o.exists():
            return {"status": f"error: {err.strip().splitlines()[-1] if err.strip() else p.returncode}"}
        res.append(json.loads(o.read_text()))
    walls = [r["wall_s"] for r in res]
    util = [s[0] for s in samples]
    return {"status": "ok", "wall_s_mean": sum(walls) / k, "wall_s_max": max(walls),
            "steps": res[0]["steps"], "cores_per_worker": per,
            "cpu_cores_used_mean": sum(r["cpu_cores_used"] for r in res) / k,
            "gpu_util_mean": sum(util) / len(util) if util else None,
            "gpu_mem_max_mib": max((s[1] for s in samples), default=None)}


def start_mps(d: Path) -> dict | None:
    """User-level MPS daemon for this job's GPU; None if it cannot start (no root needed normally)."""
    env = {**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(d / "pipe"), "CUDA_MPS_LOG_DIRECTORY": str(d / "log")}
    (d / "pipe").mkdir(parents=True, exist_ok=True)
    (d / "log").mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        print("MPS unavailable:", e, flush=True)
        return None
    if r.returncode != 0:
        print("MPS failed to start:", r.stderr, flush=True)
        return None
    time.sleep(2)
    return env


def stop_mps(env: dict) -> None:
    subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", env=env, text=True, capture_output=True, timeout=30)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/r3/packing")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--methods", default="lora,full")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--ks", default="1,2,3,4")
    ap.add_argument("--no-mps", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "tmp"
    tmp.mkdir(exist_ok=True)
    cores = sorted(os.sched_getaffinity(0))
    rows_f = out / "rows.jsonl"
    done = set()
    if rows_f.exists():
        for line in rows_f.read_text().splitlines():
            r = json.loads(line)
            done.add((r["model"], r["method"], r["k"], r["mode"]))
    modes = [("plain", dict(os.environ))]
    mps_env = None
    if not args.no_mps:
        mps_env = start_mps(Path(f"/tmp/mps_{os.getpid()}"))
        if mps_env:
            modes.append(("mps", mps_env))
        else:
            modes.append(("mps_unavailable", None))
    try:
        for model in args.models.split(","):
            for method in args.methods.split(","):
                for k in map(int, args.ks.split(",")):
                    for mode, env in modes:
                        if env is None or (model, method, k, mode) in done or (mode == "mps" and k == 1):
                            continue
                        # plain runs must not attach to the MPS daemon
                        e = {kk: v for kk, v in env.items() if mode == "mps" or not kk.startswith("CUDA_MPS")}
                        t0 = time.time()
                        r = run_group(model, method, k, args.steps, cores, tmp, e)
                        row = {"model": model, "method": method, "k": k, "mode": mode, "n_cores": len(cores),
                               "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
                                                     capture_output=True, text=True).stdout.strip(),
                               "group_wall_s": time.time() - t0, **r}
                        print(json.dumps(row), flush=True)
                        with rows_f.open("a") as f:
                            f.write(json.dumps(row) + "\n")
    finally:
        if mps_env:
            stop_mps(mps_env)
    print("mps:", "ok" if mps_env else "unavailable", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(*sys.argv[2:4], int(sys.argv[4]), sys.argv[5])
    else:
        main()
