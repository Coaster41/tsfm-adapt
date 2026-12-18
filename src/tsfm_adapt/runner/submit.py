"""Submission commands for Coen (D6): one copy-paste ``sbatch`` line per submission or resubmission.

    python -m tsfm_adapt.runner.submit make <name> --cluster denali --models a,b --time 23 --throttle 8 [...]
    python -m tsfm_adapt.runner.submit cmd <name>          # the line for the whole array
    python -m tsfm_adapt.runner.submit resubmit <name>     # the line naming only unfinished array indices
    python -m tsfm_adapt.runner.submit status <name>       # per-task state from job events (NAS only)
    python -m tsfm_adapt.runner.submit followup <name>     # new submission <name>-fp32-<k> from its fp32 follow-ups
                                                           # (executor records + supersession markers, M10)

markov-2 (lead 12-16): packed k = 4 runner processes per GPU by default; each line set is a datalab.p line
(at most TSFM_MAX_GPUS_DATALAB = 4 GPUs at once) plus a low.p line (preemptible, --requeue) for the rest.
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
                         "--requeue", "--chdir=/tmp"],
    # --chdir=/tmp: 214204 (12-17) submitted from /home/ctadler was held "user env retrieval failed" on every
    # task while the same flags from /tmp ran (214233/4); the scripts use absolute paths only.
    # One GPU's share of markov-2 is 8 CPUs / 62 GB (64 CPUs, 500 GB, 8 A5000): packed k runner processes
    # get 2 CPUs and 14 GB host memory each, at least 8 CPUs / 48G. low.p is preemptible (PreemptMode=REQUEUE).
    "markov2": lambda v: [f"--partition={v.get('_partition') or v['TSFM_SLURM_PARTITION']}",
                          f"--nodelist={v['TSFM_SLURM_NODELIST']}", "--gres=gpu:1",
                          f"--cpus-per-task={max(8, 2 * v.get('_pack', 1))}", f"--mem={max(48, 14 * v.get('_pack', 1))}G",
                          "--requeue"],
}
def command_line(cluster: str, args: list[str], env: list[str], jobids: Path) -> str:
    """One paste line `sbatch ... <script> | tee -a <jobids>`; args ends with the script, env is VAR=value.
    Denali: env as assignments before sbatch (sbatch's default --export=ALL passes them). An explicit
    --export=ALL,VAR=value gets every task held "user env retrieval failed requeued held" there (12-17: test
    214266 held, 214264 without --export ran). markov-2 keeps --export=ALL,...."""
    q = lambda xs: " ".join(shlex.quote(x) for x in xs)
    if cluster == "denali":
        bad = [e for e in env if shlex.quote(e) != e or "=" not in e]
        if bad:  # a quoted 'VAR=value' would be run as a command, not an assignment
            raise ValueError(f"env assignments must be shell-safe: {bad}")
        line = " ".join(env) + " " + q(args)
    else:
        line = q([*args[:-1], f"--export={','.join(['ALL', *env])}", args[-1]])
    return line + f" | tee -a {shlex.quote(str(jobids))}"


# Runner processes per GPU by default (lead 12-16: markov-2 packed k = 4; Denali k = 1 until the Pro 6000 is measured).
DEFAULT_PACK = {"markov2": 4, "denali": 1}
PACK_CLUSTERS = {"markov2"}
DEFAULT_LOW_THROTTLE = {"markov2": 4, "denali": 0}  # low.p array elements running at once (0 = datalab.p only)
# Per-task wall-time factor with k runner processes on one A5000, used to size tasks against the time limit.
# k = 4: train's F10 check in the real cell loop (13 markov-2 models, full FT b4096, job 43855): 91/91 runs
# bit-identical, throughput x1.6 => 4 / 1.6 = 2.5 per task. k = 2, 3: scripts/slurm/pack_check.py
# (runner/tables/pack_check_a5000.json, training only: worst 1.12 / 1.45 / 2.00 at k = 2 / 3 / 4), scaled by the
# same real-loop/training ratio (2.5 / 2.0) and rounded up. Unmeasured k falls back to k.
PACK_SLOWDOWN: dict[int, float] = {1: 1.0, 2: 1.4, 3: 1.85, 4: 2.5}
TEMPLATE = {"denali": "grid_denali.sbatch", "markov2": "grid_markov2.sbatch"}


def template(sub: dict, jobs: Path) -> str:
    """The submission's sbatch script: its "template" field; gates submissions planned before that field
    existed (gates.tsv present) run denali_gates.sbatch; otherwise the cluster's grid script."""
    if sub.get("template"):
        return sub["template"]
    return "denali_gates.sbatch" if (jobs / "gates.tsv").exists() else TEMPLATE[sub["cluster"]]


def model_max_pack(models: list[str], microbatch_yaml: Path) -> dict[str, int]:
    """max_pack per model from configs/protocol_microbatch.yaml (the A5000 OOM probe, M10); models absent
    from it are not limited here."""
    if not Path(microbatch_yaml).exists():
        return {}
    import yaml
    eb = (yaml.safe_load(Path(microbatch_yaml).read_text()) or {}).get("eval_batch") or {}
    return {m: int(eb[m]["max_pack"]) for m in models if isinstance(eb.get(m), dict) and "max_pack" in eb[m]}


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


def split_partitions(sub: dict, settings_values: dict, elems: list[int]) -> list[tuple[str, list[int], int]]:
    """markov-2: [(datalab.p, elements, throttle), (low.p, elements, throttle)]. datalab.p takes at most
    TSFM_MAX_GPUS_DATALAB GPUs (4) at once; the remaining elements go to low.p (preemptible, requeued), in
    proportion to the two throttles so both halves finish about together. Other clusters: one line."""
    if sub["cluster"] != "markov2":
        return [(None, elems, int(sub["throttle"]))]
    cap = int(settings_values.get("TSFM_MAX_GPUS_DATALAB", 4))
    d = min(int(sub["throttle"]) or cap, cap)
    low = int(sub.get("low_throttle", 0))
    if low <= 0 or len(elems) <= d:
        return [(settings_values["TSFM_SLURM_PARTITION"], elems, d)]
    n_d = -(-len(elems) * d // (d + low))
    return [(settings_values["TSFM_SLURM_PARTITION"], elems[:n_d], d),
            (settings_values["TSFM_SLURM_PARTITION_PREEMPTIBLE"], elems[n_d:], low)]


def sbatch_lines(sub: dict, nas_root: Path, settings_values: dict, indices: list[int],
                 partition: str | None = None) -> str:
    """All lines for these task indices: one per partition (markov-2: datalab.p + low.p unless one is named)."""
    if partition:
        return sbatch_line(sub, nas_root, settings_values, indices, partition)
    elems = elements(sub, indices)
    k = int(sub.get("pack", 1))
    out = []
    for part, el, thr in split_partitions(sub, settings_values, elems):
        tasks = [t for e in el for t in range(e * k, e * k + k)]
        out.append(sbatch_line(sub, nas_root, settings_values, tasks, part, throttle=thr))
    return "\n".join(out)


def sbatch_line(sub: dict, nas_root: Path, settings_values: dict, indices: list[int], partition: str | None = None,
                throttle: int | None = None, extra_env: tuple[str, ...] = ()) -> str:
    """indices are task indices; the --array value names the elements that run them. extra_env: more VAR=value
    in front of sbatch (debug knobs, e.g. CUDA_LAUNCH_BLOCKING=1; the gates script passes CUDA_LAUNCH_BLOCKING,
    TORCH_SHOW_CPP_STACKTRACES and TSFM_GATES_* into the container)."""
    name, cluster, rel = sub["submission"], sub["cluster"], sub["release"]
    jobs = nas_root / "jobs" / name
    rel_dir = nas_root / "releases" / rel
    k = int(sub.get("pack", 1))
    v = dict(settings_values, _partition=partition, _pack=k)
    env = [f"TSFM_CLUSTER={cluster}", f"TSFM_SUBMISSION={name}", f"TSFM_RELEASE={rel}",
           f"TSFM_RELEASE_DIR={rel_dir}", f"TSFM_IMAGE={sub['image']}", f"TSFM_IMAGE_SHA256={sub['image_sha256']}",
           f"TSFM_PACK={k}"] + ([f"TSFM_EXECUTOR_MODULE={sub['executor_module']}"] if sub.get("executor_module") else []) \
        + list(extra_env)
    args = ["sbatch", "--parsable", f"--job-name=tsfm-{name}", *SBATCH_FLAGS[cluster](v),
            f"--time={hms(sub['time_limit_s'])}", f"--array={array_spec(elements(sub, indices), sub['throttle'] if throttle is None else throttle)}",
            f"--output={jobs}/logs/%A_%a.out", "--open-mode=append",
            str(rel_dir / "scripts" / "slurm" / template(sub, jobs))]
    return command_line(cluster, args, env, jobs / "jobids.txt")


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


def followup_cells(nas, sub: dict) -> dict:
    """fp32 cells owed by this submission (§4.3, M10), by cell_id: the executor's follow-up records in
    jobs/<sub>/followups/ plus, from the supersession markers (results/superseded/), every budget of a
    marked (model, dataset, method) triple this submission ran in bf16 (covers a task killed between
    mark_fp32 and its follow-up record). Already-finished bf16 budgets are included (M10)."""
    from tsfm_adapt.contracts import sidecar as sc
    from tsfm_adapt.contracts.runspec import CellSpec
    out = {}
    src = nas.jobs / sub["submission"] / "followups"
    for p in sorted(src.glob("*.json")):
        if p.name == "SUBMITTED.json":
            continue
        c = CellSpec.from_dict(json.loads(p.read_text())["cell"])
        out[c.cell_id] = c
    triples = sc.fp32_triples(nas.results)
    if triples:
        _, tl = bd.read_submission(nas.jobs, sub["submission"])
        for t in tl:
            for cd in t["cells"]:
                c = CellSpec.from_dict(cd)
                if c.precision == "bf16" and (c.model, c.dataset, c.method) in triples:
                    f = c.as_fp32()
                    out.setdefault(f.cell_id, f)
        for m, d, meth in triples:  # budgets the marker names that this submission never had
            mk = json.loads(sc.superseded_path(nas.results, m, d, meth).read_text())
            variants = {c.variant for c in out.values() if (c.model, c.dataset, c.method) == (m, d, meth)}
            for v in variants:
                for b in mk.get("budgets_affected", []):
                    f = CellSpec(m, d, meth, int(b), "fp32", v)
                    out.setdefault(f.cell_id, f)
    return out


def make_followup(nas, sub: dict, settings_values: dict) -> int:
    """fp32 follow-up cells (§4.3) written by the runner -> a new submission (same release and image)."""
    src = nas.jobs / sub["submission"] / "followups"
    done_marker = src / "SUBMITTED.json"
    seen = set(json.loads(done_marker.read_text())) if done_marker.exists() else set()
    found = followup_cells(nas, sub)
    new = {cid: c for cid, c in found.items() if cid not in seen}
    if not new:
        print(f"# {sub['submission']}: no new follow-up cells ({len(found)} already submitted)")
        return 0
    cells = [new[cid] for cid in sorted(new)]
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
                        pack_slowdown=float(sub.get("pack_slowdown", 1.0)), low_throttle=int(sub.get("low_throttle", 0)),
                        executor_module=sub.get("executor_module", ""))
    done_marker.write_text(json.dumps(sorted(seen | set(new))))
    nsub, ntl = bd.read_submission(nas.jobs, name)
    idx = [t["task"] for t in ntl]
    text = describe(nsub, ntl, idx) + "\n" + sbatch_lines(nsub, nas.root, settings_values, idx) + "\n"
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
    mk.add_argument("--pack", type=int, default=None, help="runner processes per GPU (default: markov2 4, denali 1)")
    mk.add_argument("--low-throttle", type=int, default=None,
                    help="markov2: low.p elements at once besides datalab.p (default 4; 0 = datalab.p only)")
    mk.add_argument("--pack-slowdown", type=float, default=None,
                    help="per-task wall-time factor when packed (default: PACK_SLOWDOWN[pack], measured on an A5000)")
    ce = sp.add_parser("checkenv")
    ce.add_argument("--release", required=True)
    for name in ("cmd", "resubmit", "status", "followup"):
        p = sp.add_parser(name)
        p.add_argument("name")
        p.add_argument("--partition", default=None,
                       help="markov2: one line on this partition (default: datalab.p and low.p lines)")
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
        mp = model_max_pack(a.models.split(","), rel_dir / "configs" / "protocol_microbatch.yaml")
        if a.pack is None:
            a.pack = min([DEFAULT_PACK[a.cluster], *[v for v in mp.values() if v > 0]])
            if a.pack < DEFAULT_PACK[a.cluster]:
                print(f"# pack {a.pack}: limited by max_pack {mp} (configs/protocol_microbatch.yaml); "
                      "submit those models separately to pack the others at the default", file=sys.stderr)
        over = {m: v for m, v in mp.items() if a.pack > v}
        if over:
            raise SystemExit(f"--pack {a.pack} exceeds max_pack {over} (full-FT step OOM in a 1/k GPU share)")
        if a.pack > 1 and a.cluster not in PACK_CLUSTERS:
            raise SystemExit(f"GPU packing on {a.cluster} is off (lead 12-16: k = 1 until the Pro 6000 speed is measured)")
        low = DEFAULT_LOW_THROTTLE[a.cluster] if a.low_throttle is None else a.low_throttle
        if a.cluster == "markov2":
            cap = int(cs.get("TSFM_MAX_GPUS_DATALAB") or 4)
            if a.throttle > cap:
                print(f"# datalab.p throttle {a.throttle} -> {cap} (TSFM_MAX_GPUS_DATALAB)", file=sys.stderr)
                a.throttle = cap
        slow = a.pack_slowdown or PACK_SLOWDOWN.get(a.pack, float(a.pack))
        tasks = bd.pack(cells, ds, a.cluster, a.time * 3600, slowdown=slow)
        d = bd.write_submission(nas.jobs, a.name, cluster=a.cluster, tasks=tasks, release=a.release, image=image,
                                image_sha256=meta["sha256"], time_limit_s=int(a.time * 3600), throttle=a.throttle,
                                usd_per_gpu_h=a.usd_per_gpu_h if a.usd_per_gpu_h is not None else
                                (float(cs.get("TSFM_USD_PER_GPU_H")) if cs.get("TSFM_USD_PER_GPU_H") else None),
                                note=a.note, pack=a.pack, pack_slowdown=slow, low_throttle=low)
        sub, tl = bd.read_submission(nas.jobs, a.name)
        line = sbatch_lines(sub, nas.root, cs.values, [t["task"] for t in tl])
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
        args = ["sbatch", "--parsable", "--job-name=tsfm-checkenv",
                *[f for f in SBATCH_FLAGS["denali"](v) if f != "--requeue"], "--time=00:30:00",
                f"--output={out_dir}/%j.out", str(rel_dir / "scripts" / "slurm" / "denali_check_env.sbatch")]
        line = command_line("denali", args, [f"TSFM_RELEASE_DIR={rel_dir}", f"TSFM_IMAGE={image}",
                                             f"TSFM_IMAGE_SHA256={sha}"], out_dir / "jobids.txt")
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
    line = sbatch_lines(sub, nas.root, cs.values, idx, a.partition)
    text = describe(sub, tl, idx) + "\n" + line + "\n"
    if a.cmd == "resubmit":
        _next_file(nas.jobs / a.name, "resubmit").write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
