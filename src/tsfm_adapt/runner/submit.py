"""Submission commands for Coen (D6): one copy-paste ``sbatch`` line per submission or resubmission.

    python -m tsfm_adapt.runner.submit make <name> --cluster denali --models a,b --time 23 --throttle 8 [...]
    python -m tsfm_adapt.runner.submit cmd <name>          # the line for the whole array
    python -m tsfm_adapt.runner.submit resubmit <name>     # the line naming only unfinished array indices
    python -m tsfm_adapt.runner.submit status <name>       # per-task state from job events (NAS only)
    python -m tsfm_adapt.runner.submit followup <name>     # new submission <name>-fp32-<k> from its fp32 follow-ups
    python -m tsfm_adapt.runner.submit checkenv --release <sha>   # C2: the Denali environment-check line

Each line is also written to jobs/<name>/{submit,resubmit-<k>}.txt. The line ends with
``| tee -a jobs/<name>/jobids.txt`` so job IDs land on the NAS (denali-submit has no Python; it has tee).

A task is **finished** when one of its end events says ``completed`` and every run outcome in it is final
(done, skipped_done, diverged, fp32_fallback, attempts_exhausted). Anything else (no start, no end,
sigterm/time_limit/error, a failed or not_started run) is unfinished and goes into the resubmission.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from tsfm_adapt.contracts import status as st
from tsfm_adapt.runner import bundles as bd
from tsfm_adapt.runner import costmodel as cm

FINAL_OUTCOMES = {"done", "skipped_done", "diverged", "fp32_fallback", "attempts_exhausted"}

SBATCH_FLAGS = {
    "denali": lambda v: [f"--partition={v['TSFM_SLURM_PARTITION']}", f"--qos={v['TSFM_SLURM_QOS']}",
                         f"--account={v['TSFM_SLURM_ACCOUNT']}", f"--exclude={v['TSFM_SLURM_EXCLUDE']}",
                         "--gres=gpu:1", f"--cpus-per-task={v['TSFM_SLURM_CPUS']}", f"--mem={v['TSFM_SLURM_MEM']}",
                         "--requeue"],
    # packed (k runner processes on one GPU): 4 CPUs and 24 GB host memory per process, at least 8 / 48G
    "markov2": lambda v: [f"--partition={v.get('_partition') or v['TSFM_SLURM_PARTITION']}",
                          f"--nodelist={v['TSFM_SLURM_NODELIST']}", "--gres=gpu:1",
                          f"--cpus-per-task={max(8, 4 * v.get('_pack', 1))}", f"--mem={max(48, 24 * v.get('_pack', 1))}G",
                          "--requeue"],
}
# Per-task wall-time factor with k runner processes on one A5000, used to size tasks against the time limit.
# Measured 12-16 by scripts/slurm/pack_check.py (runner/tables/pack_check_a5000.json: chronos2-28m, toto2-22m,
# chronos2-120m; full + LoRA, batch 32): worst training slowdown 1.12 / 1.45 / 2.00 at k = 2 / 3 / 4
# (chronos2-120m), with margin. Bit-identical to one process alone at every k. Unmeasured k falls back to k.
PACK_SLOWDOWN: dict[int, float] = {1: 1.0, 2: 1.25, 3: 1.6, 4: 2.2}
TEMPLATE = {"denali": "grid_denali.sbatch", "markov2": "grid_markov2.sbatch"}


def hms(s: int) -> str:
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def array_spec(indices: list[int], throttle: int) -> str:
    """Compact Slurm --array value: '0-9,12,15-16%4'."""
    idx = sorted(set(indices))
    parts, i = [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        parts.append(str(idx[i]) if i == j else f"{idx[i]}-{idx[j]}")
        i = j + 1
    return ",".join(parts) + (f"%{throttle}" if throttle else "")


def elements(sub: dict, task_indices: list[int]) -> list[int]:
    """Array elements that run these tasks (pack > 1: element e runs tasks e*pack .. e*pack+pack-1)."""
    k = int(sub.get("pack", 1))
    return sorted({int(t) // k for t in task_indices})


def sbatch_line(sub: dict, nas_root: Path, settings_values: dict, indices: list[int], partition: str | None = None) -> str:
    """indices are task indices; the --array value names the elements that run them."""
    name, cluster, rel = sub["submission"], sub["cluster"], sub["release"]
    jobs = nas_root / "jobs" / name
    rel_dir = nas_root / "releases" / rel
    k = int(sub.get("pack", 1))
    v = dict(settings_values, _partition=partition, _pack=k)
    exports = ",".join([
        "ALL", f"TSFM_CLUSTER={cluster}", f"TSFM_SUBMISSION={name}", f"TSFM_RELEASE={rel}",
        f"TSFM_RELEASE_DIR={rel_dir}", f"TSFM_IMAGE={sub['image']}", f"TSFM_IMAGE_SHA256={sub['image_sha256']}",
        f"TSFM_PACK={k}"])
    args = ["sbatch", "--parsable", f"--job-name=tsfm-{name}", *SBATCH_FLAGS[cluster](v),
            f"--time={hms(sub['time_limit_s'])}", f"--array={array_spec(elements(sub, indices), sub['throttle'])}",
            f"--output={jobs}/logs/%A_%a.out", "--open-mode=append", f"--export={exports}",
            str(rel_dir / "scripts" / "slurm" / TEMPLATE[cluster])]
    return " ".join(shlex.quote(a) for a in args) + f" | tee -a {shlex.quote(str(jobs / 'jobids.txt'))}"


# ------------------------------------------------------------------------------------------- state
def task_states(nas_root: Path, sub: dict, tasks: list[dict]) -> dict[int, dict]:
    """Per task: {'state': finished|running|ended_unfinished|not_started, 'events': n, 'runs': {...}}."""
    root = nas_root / "status" / "jobs" / sub["cluster"]
    by_task: dict[int, list[dict]] = {t["task"]: [] for t in tasks}
    if root.exists():
        for jd in root.iterdir():
            for p in jd.glob("*.json"):
                ev = st.read_json_tolerant(p)
                if ev and ev.get("submission") == sub["submission"] and str(ev.get("bundle", "")) != "":
                    try:
                        by_task.setdefault(int(ev["bundle"]), []).append(ev)
                    except ValueError:
                        pass
    out = {}
    for t, evs in by_task.items():
        ends = [e for e in evs if e["event"] == "end"]
        starts = [e for e in evs if e["event"] == "start"]
        done = any(e.get("exit_reason") == "completed" and e.get("runs") and
                   all(o in FINAL_OUTCOMES for o in e["runs"].values()) for e in ends)
        started_keys = {(e["job_key"], e["restart_count"]) for e in starts}
        ended_keys = {(e["job_key"], e["restart_count"]) for e in ends}
        if done:
            s = "finished"
        elif started_keys - ended_keys:
            s = "running"
        elif ends:
            s = "ended_unfinished"
        else:
            s = "not_started"
        runs = {}
        for e in sorted(ends, key=lambda e: e["utc"]):
            runs.update(e.get("runs") or {})
        out[t] = {"state": s, "events": len(evs), "runs": runs}
    return out


def unfinished(states: dict[int, dict], include_running: bool = False) -> list[int]:
    bad = {"ended_unfinished", "not_started"} | ({"running"} if include_running else set())
    return sorted(t for t, s in states.items() if s["state"] in bad)


def _next_file(d: Path, stem: str) -> Path:
    k = 1
    while (d / f"{stem}-{k}.txt").exists():
        k += 1
    return d / f"{stem}-{k}.txt"


def describe(sub: dict, tasks: list[dict], indices: list[int]) -> str:
    k = int(sub.get("pack", 1))
    if k > 1:  # an element reruns all its slots (finished runs are skipped by their DONE)
        indices = [t for e in elements(sub, indices) for t in range(e * k, e * k + k)]
    sel = [t for t in tasks if t["task"] in set(indices)]
    g = float(sub.get("pack_slowdown", 1.0)) / k
    w = sum(t["worst_s"] for t in sel) / 3600 * g
    e = sum(t["expected_s"] for t in sel) / 3600 * g
    usd = sub.get("usd_per_gpu_h")
    money = f", ≈ ${e * usd:,.0f} expected (worst ${w * usd:,.0f})" if usd else " ($/GPU-h not set)"
    packed = f" packed {k} per GPU in {len(elements(sub, indices))} elements (slowdown {sub.get('pack_slowdown', 1.0):g})," if k > 1 else ""
    return (f"# {sub['submission']}: {len(sel)} array tasks{packed} on {sub['cluster']}, {sum(len(t['cells']) for t in sel)} cells, "
            f"release {sub['release'][:10]}, image {sub['image']}; expected {e:,.1f} GPU-h, worst {w:,.1f} GPU-h{money}")


def make_followup(nas, sub: dict, settings_values: dict) -> int:
    """fp32 follow-up cells (§4.3) written by the runner -> a new submission (same release and image)."""
    from tsfm_adapt.contracts.runspec import CellSpec
    src = nas.jobs / sub["submission"] / "followups"
    done_marker = src / "SUBMITTED.json"
    seen = set(json.loads(done_marker.read_text())) if done_marker.exists() else set()
    files = [p for p in sorted(src.glob("*.json")) if p.name != "SUBMITTED.json" and p.stem not in seen]
    if not files:
        print(f"# {sub['submission']}: no new follow-up cells")
        return 0
    cells = [CellSpec.from_dict(json.loads(p.read_text())["cell"]) for p in files]
    rel = nas.release(sub["release"])
    dcsv = rel / "data" / "datasets.csv"
    ds = cm.load_datasets(dcsv)
    tasks = bd.pack(cells, ds, sub["cluster"], sub["time_limit_s"], slowdown=float(sub.get("pack_slowdown", 1.0)))
    k = 1
    while (nas.jobs / f"{sub['submission']}-fp32-{k}").exists():
        k += 1
    name = f"{sub['submission']}-fp32-{k}"
    bd.write_submission(nas.jobs, name, cluster=sub["cluster"], tasks=tasks, release=sub["release"],
                        image=sub["image"], image_sha256=sub["image_sha256"], time_limit_s=sub["time_limit_s"],
                        throttle=sub["throttle"], usd_per_gpu_h=sub.get("usd_per_gpu_h"),
                        note=f"fp32 follow-ups of {sub['submission']}", pack=int(sub.get("pack", 1)),
                        pack_slowdown=float(sub.get("pack_slowdown", 1.0)))
    done_marker.write_text(json.dumps(sorted(seen | {p.stem for p in files})))
    nsub, ntl = bd.read_submission(nas.jobs, name)
    idx = [t["task"] for t in ntl]
    text = describe(nsub, ntl, idx) + "\n" + sbatch_line(nsub, nas.root, settings_values, idx) + "\n"
    (nas.jobs / name / "submit.txt").write_text(text)
    print(text, end="")
    return 0


def main(argv=None) -> int:
    from tsfm_adapt.settings import get_settings, load_settings
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    mk = sp.add_parser("make")
    mk.add_argument("name")
    mk.add_argument("--cluster", required=True, choices=("denali", "markov2"))
    mk.add_argument("--models", required=True)
    mk.add_argument("--datasets", default="", help="comma list; default: every development + hold-out dataset")
    mk.add_argument("--methods", default="head,lora,full")
    mk.add_argument("--budgets", default="64,512,4096,32768")
    mk.add_argument("--precision", default="bf16")
    mk.add_argument("--time", type=float, default=23.0, help="hours (< 24 on spot.p)")
    mk.add_argument("--throttle", type=int, default=8)
    mk.add_argument("--release", required=True)
    mk.add_argument("--image", default="", help="envs/<name>.sif; default envs/CURRENT")
    mk.add_argument("--datasets-csv", default="")
    mk.add_argument("--usd-per-gpu-h", type=float, default=None, help="default: TSFM_USD_PER_GPU_H of the cluster")
    mk.add_argument("--note", default="")
    mk.add_argument("--pack", type=int, default=1, help="runner processes per GPU (markov-2 GPU packing)")
    mk.add_argument("--pack-slowdown", type=float, default=None,
                    help="per-task wall-time factor when packed (default: PACK_SLOWDOWN[pack], measured on an A5000)")
    ce = sp.add_parser("checkenv")
    ce.add_argument("--release", required=True)
    for name in ("cmd", "resubmit", "status", "followup"):
        p = sp.add_parser(name)
        p.add_argument("name")
        p.add_argument("--partition", default=None, help="markov2: datalab.p (default) or low.p")
        p.add_argument("--include-running", action="store_true")
    a = ap.parse_args(argv)

    s = get_settings()
    nas = s.nas
    if a.cmd == "make":
        cs = load_settings(a.cluster)
        rel_dir = nas.release(a.release)
        if not (rel_dir / "RELEASE.json").exists():
            raise SystemExit(f"no release {rel_dir} (run scripts/slurm/release.sh)")
        image = a.image or (nas.envs / "CURRENT").read_text().strip()
        meta = json.loads((nas.envs / image.replace(".sif", ".json")).read_text())
        dcsv = Path(a.datasets_csv) if a.datasets_csv else rel_dir / "data" / "datasets.csv"
        ds_all = cm.load_datasets(dcsv)
        if a.datasets:
            ds = {d: ds_all[d] for d in a.datasets.split(",")}
        else:
            ds = {d: i for d, i in ds_all.items() if i.role in ("development", "holdout")}
        cells = bd.build_cells(a.models.split(","), ds, a.methods.split(","),
                               tuple(int(b) for b in a.budgets.split(",")), a.precision)
        slow = a.pack_slowdown or PACK_SLOWDOWN.get(a.pack, float(a.pack))
        if a.pack > 1 and a.cluster != "markov2":
            print(f"# warning: GPU packing on {a.cluster} is not validated (lead: only after the Pro 6000 speed is measured)",
                  file=sys.stderr)
        tasks = bd.pack(cells, ds, a.cluster, a.time * 3600, slowdown=slow)
        d = bd.write_submission(nas.jobs, a.name, cluster=a.cluster, tasks=tasks, release=a.release, image=image,
                                image_sha256=meta["sha256"], time_limit_s=int(a.time * 3600), throttle=a.throttle,
                                usd_per_gpu_h=a.usd_per_gpu_h if a.usd_per_gpu_h is not None else
                                (float(cs.get("TSFM_USD_PER_GPU_H")) if cs.get("TSFM_USD_PER_GPU_H") else None),
                                note=a.note, pack=a.pack, pack_slowdown=slow)
        sub, tl = bd.read_submission(nas.jobs, a.name)
        line = sbatch_line(sub, nas.root, cs.values, [t["task"] for t in tl])
        (d / "submit.txt").write_text(describe(sub, tl, [t["task"] for t in tl]) + "\n" + line + "\n")
        print(describe(sub, tl, [t["task"] for t in tl]))
        print(line)
        return 0

    if a.cmd == "checkenv":
        v = load_settings("denali").values
        rel_dir = nas.release(a.release)
        if not (rel_dir / "RELEASE.json").exists():
            raise SystemExit(f"no release {rel_dir}")
        image = (nas.envs / "CURRENT").read_text().strip()
        sha = json.loads((nas.envs / image.replace(".sif", ".json")).read_text())["sha256"]
        out_dir = nas.status / "checkenv"
        args = ["sbatch", "--parsable", "--job-name=tsfm-checkenv", *SBATCH_FLAGS["denali"](v)[:-1], "--time=00:30:00",
                f"--output={out_dir}/%j.out",
                f"--export=ALL,TSFM_RELEASE_DIR={rel_dir},TSFM_IMAGE={image},TSFM_IMAGE_SHA256={sha}",
                str(rel_dir / "scripts" / "slurm" / "denali_check_env.sbatch")]
        line = " ".join(shlex.quote(x) for x in args) + f" | tee -a {shlex.quote(str(out_dir / 'jobids.txt'))}"
        (nas.jobs / "checkenv").mkdir(parents=True, exist_ok=True)
        text = ("# C2 Denali environment check: 1 GPU, <= 30 min (~0.5 GPU-h). Output: "
                f"{out_dir}/<jobid>.out and .json\n{line}\n")
        (nas.jobs / "checkenv" / "submit.txt").write_text(text)
        out_dir.mkdir(parents=True, exist_ok=True)
        print(text, end="")
        return 0
    sub, tl = bd.read_submission(nas.jobs, a.name)
    cs = load_settings(sub["cluster"])
    if a.cmd == "followup":
        return make_followup(nas, sub, cs.values)
    states = task_states(nas.root, sub, tl)
    if a.cmd == "status":
        from collections import Counter
        print(dict(Counter(v["state"] for v in states.values())))
        for t, v in sorted(states.items()):
            if v["state"] != "finished":
                print(t, v["state"], {o: n for o, n in Counter(v["runs"].values()).items()})
        return 0
    idx = [t["task"] for t in tl] if a.cmd == "cmd" else unfinished(states, a.include_running)
    if not idx:
        print(f"# {a.name}: nothing to resubmit ({sum(v['state'] == 'running' for v in states.values())} running)")
        return 0
    line = sbatch_line(sub, nas.root, cs.values, idx, a.partition)
    text = describe(sub, tl, idx) + "\n" + line + "\n"
    if a.cmd == "resubmit":
        _next_file(nas.jobs / a.name, "resubmit").write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
