"""One run, end to end (F2-F6): resolved config -> skip if DONE -> attempt -> train (fp32 restart once)
-> forecasts on the test sample -> run record -> DONE -> publish; adapter / ΔW staged on node-local
disk (``contracts.sidecar``, M10) and moved to the NAS by the cell executor after LR selection.

Also the two zero-shot run kinds (CONTRACTS §3-§4):
* ``zs``    once per (model, dataset, precision): step-0 validation loss, forecasts ``<group>__zs``;
* ``zs_l1`` once per (model, dataset): forecasts ``draws__zs`` on the union of the main seeds' draws
  (``FrozenDataset.zs_l1_ids``), the 9 common decile levels.

Forecasts (M10): float16 q / s_w plus float32 s_w per window (``contracts.outputs.write_forecast``).

Nothing here reads a test target: test windows are forecast from their contexts only.
"""

from __future__ import annotations

import datetime as dt
import gc
import json
import math
import os
import platform
import re
import socket
import subprocess
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS; before CUDA init
import torch  # noqa: E402

from tsfm_adapt.contracts import SCHEMA_VERSION
from tsfm_adapt.contracts import outputs as out
from tsfm_adapt.contracts import sidecar as sc
from tsfm_adapt.contracts import seeding as sk
from tsfm_adapt.contracts import status as st
from tsfm_adapt.contracts.hashing import config_hash, sha256_file
from tsfm_adapt.contracts.runspec import BATCH_SIZE, ZS, RunSpec
from tsfm_adapt.contracts.tables import FrozenDataset
from tsfm_adapt.finetune import protocol as P
from tsfm_adapt.finetune.frozen_windows import KeyedSampler, WindowSource, ids_sha256
from tsfm_adapt.finetune.heartbeat import Heartbeat
from tsfm_adapt.finetune.loop import _collapse
from tsfm_adapt.finetune.methods import apply_method
from tsfm_adapt.finetune.runloop import LoopResult, predict, setup_determinism, train_loop, val_loss
from tsfm_adapt.settings import REPO_ROOT, get_settings


# ---------------------------------------------------------------------------------------- context
@dataclass
class ExecContext:
    """Everything a run needs from the job (infra's runner fills it; tests use defaults)."""

    results_root: Path
    device: str = "cuda"
    status_root: Path | None = None
    nas_root: Path | None = None           # FrozenDataset.open(nas_root=...); None = settings
    datasets_csv: Path | None = None
    cluster: str = "local"
    code_hash: str = ""
    image_hash: str = ""
    packed: bool = False
    local_root: Path | None = None         # node-local staging for ΔW/adapters (M10); None = LOCAL_SCRATCH
    accept_tables_schema1: bool = False    # TEMPORARY (lead bug): frozen tables built under schema 1; see open_dataset
    schedule_override: dict | None = None  # tests / smoke only (enters the config hash)
    heartbeat: Heartbeat = field(default_factory=Heartbeat.null)
    claim_attempts: bool = True            # status/attempts/<run_id>/attempt-k (needs status_root)
    env: dict = field(default_factory=lambda: dict(os.environ))

    def __post_init__(self):
        self.results_root = Path(self.results_root)
        self.local_root = Path(self.local_root) if self.local_root else get_settings().local_scratch
        if not self.code_hash:
            self.code_hash = current_code_hash()

    @property
    def slurm_job_id(self) -> str:
        return self.env.get("SLURM_ARRAY_JOB_ID") or self.env.get("SLURM_JOB_ID", "")

    @property
    def array_task_id(self) -> str:
        return self.env.get("SLURM_ARRAY_TASK_ID", "")

    @property
    def job(self) -> str:
        return st.job_key(self.env)


def current_code_hash() -> str:
    if os.environ.get("TSFM_CODE_HASH"):
        return os.environ["TSFM_CODE_HASH"]
    try:
        sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


_DATASET_CACHE: dict = {}


def _verify_tables_schema1(fd: FrozenDataset) -> None:
    """Every table file's sha256 as ``FrozenDataset.verify``, accepting manifest schema_version 1 or the
    current one. M10 bumped SCHEMA_VERSION for the forecast format only; the tables on the NAS (built
    12-16 under schema 1) are unchanged, but ``tables.verify_manifest`` now rejects them. Opt-in, until
    the lead fixes the contract (TRAIN_REPORT)."""
    for d in (fd.processed, fd.frozen):
        m = json.loads((d / "MANIFEST.json").read_text())
        if m["schema_version"] not in (1, SCHEMA_VERSION):
            raise ValueError(f"{d}: schema_version {m['schema_version']}")
        for rel, h in m["files"].items():
            if sha256_file(d / rel) != h:
                raise ValueError(f"{d}/{rel}: sha256 mismatch")


def open_dataset(ctx: ExecContext, dataset: str) -> FrozenDataset:
    k = (dataset, str(ctx.nas_root), str(ctx.datasets_csv))
    if k not in _DATASET_CACHE:
        fd = FrozenDataset.open(dataset, nas_root=ctx.nas_root, datasets_csv=ctx.datasets_csv, verify=False)
        if ctx.accept_tables_schema1:
            _verify_tables_schema1(fd)
        else:
            fd.verify()
        _DATASET_CACHE[k] = fd
    return _DATASET_CACHE[k]


# --------------------------------------------------------------------------------------- model bits
_FLOWSTATE_DOMAIN = {"retail": "Sales", "transport": "Transport", "health": "Healthcare"}
_FREQ_ALIASES = {"h": "H", "min": "T", "s": "S", "d": "D", "w": "W", "m": "M", "me": "M", "ms": "M",
                 "q": "Q", "qe": "Q", "y": "A", "ye": "A"}
TASKS_FILE = REPO_ROOT / "configs" / "protocol_tasks.yaml"


def _tasks_cfg() -> dict:
    import yaml

    return (yaml.safe_load(TASKS_FILE.read_text()) or {}) if TASKS_FILE.exists() else {}


def task_kwargs(row: dict) -> dict:
    """``set_task`` arguments (only FlowState uses them) for a datasets.csv row. GIFT-style freq and
    domain (``get_fixed_factor``), except the frequencies it does not cover, which get an explicit
    scale factor from ``configs/protocol_tasks.yaml`` (M10: the pilot's rule BASE_SEASON / samples
    per natural cycle; 60 Hz ``S`` = 24/60 as for the pilot's ECG, and the same rule for ``3T`` and
    ``B``); a per-dataset entry there overrides everything."""
    t = _tasks_cfg()
    did = row.get("dataset_id", "")
    if did in (t.get("datasets") or {}):
        return dict(t["datasets"][did])
    raw = str(row.get("freq", ""))
    m = re.fullmatch(r"(\d*)([A-Za-z]+)(-.*)?", raw)
    freq = raw
    if m:
        unit = _FREQ_ALIASES.get(m.group(2).lower(), m.group(2))
        freq = f"{m.group(1)}{unit}{m.group(3) or ''}"
    domain = _FLOWSTATE_DOMAIN.get(str(row.get("domain", "")))
    rule = (t.get("freq_scale_factor") or {}).get(raw)
    if rule is not None:
        if isinstance(rule, dict):  # keyed by the sampling rate in source_config (e.g. '60 Hz')
            hz = re.search(r"(\d+(?:\.\d+)?)\s*Hz", str(row.get("source_config", "")))
            if not hz or hz.group(1) not in {str(k) for k in rule}:
                raise KeyError(f"{did}: freq {raw} needs a sampling rate in {sorted(rule)} (source_config)")
            rule = {str(k): v for k, v in rule.items()}[hz.group(1)]
        return {"freq": freq, "domain": domain, "scale_factor": float(rule)}
    return {"freq": freq, "domain": domain}


def model_revision(adapter) -> str:
    rev = getattr(adapter, "revision", None)
    if rev:
        return str(rev)
    try:
        from huggingface_hub import try_to_load_from_cache

        p = try_to_load_from_cache(adapter.hf_id, "config.json")
        if isinstance(p, str):
            return Path(p).parent.name
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


def max_context(adapter) -> int | None:
    cfg = getattr(getattr(adapter, "module", None), "chronos_config", None)
    if cfg is not None:
        return int(cfg.context_length)
    return getattr(adapter, "max_context", None)


def attention_kernel(adapter, method: str) -> str:
    from tsfm_adapt.models.chronos import Chronos3Adapter

    return "sdpa_math_in_train" if isinstance(adapter, Chronos3Adapter) else "default"


def load(model: str, device: str, fd: FrozenDataset, C: int):
    from tsfm_adapt.models import load_adapter

    a = load_adapter(model, device, context_length=C, horizon=fd.H)
    a.set_task(**task_kwargs(fd.row))
    return a


def head_depth(adapter) -> int:
    return sum(1 for n, m in adapter.module.named_modules()
               if isinstance(m, torch.nn.Linear) and any(f"{n}.".startswith(p) for p in adapter.head_prefixes))


# ------------------------------------------------------------------------------------------- config
def resolve(spec: RunSpec, fd: FrozenDataset, ctx: ExecContext, adapter_cls) -> dict:
    """The fully resolved run config (its hash decides whether a DONE is current)."""
    C = int(fd.C)
    mc = getattr(adapter_cls, "max_context", None)
    cfg = {
        "spec": {k: v for k, v in spec.to_dict().items() if k != "extra"} | {"extra": spec.extra},
        "dataset": {"id": fd.dataset_id, "H": fd.H, "C": C, "role": fd.row["role"],
                    "frozen_manifest_sha256": sha256_file(fd.frozen / "MANIFEST.json"),
                    "processed_manifest_sha256": sha256_file(fd.processed / "MANIFEST.json")},
        "model": {"id": spec.model, "hf_id": getattr(adapter_cls, "hf_id", ""), "max_context": mc},
        "loss": P.LOSS_VERSION,
        "seeding_keys": spec.seeding_keys(),
        "schema_version": SCHEMA_VERSION,
    }
    if spec.method == ZS:
        cfg["eval_batch"] = P.eval_batch(spec.model, C)
        cfg["levels"] = "zs_l1_deciles" if spec.role == "zs_l1" else "model"
        return cfg
    sched = P.Schedule.for_budget(spec.budget, ctx.schedule_override)
    mb, eb = P.micro_batch(spec.model, spec.method, C), P.eval_batch(spec.model, C)
    cfg.update({
        "budget": {"nominal": spec.budget, "b_eff": fd.b_eff(spec.budget)},
        "schedule": sched.__dict__ | {"early_evals": list(sched.early_evals)},
        "lr": P.lr_for(spec.model, spec.method, spec.lr_mult), "lr_centre": P.lr_centre(spec.model, spec.method),
        "optimizer": {"name": "AdamW", "weight_decay": P.WEIGHT_DECAY, "grad_clip": P.GRAD_CLIP, "batch": BATCH_SIZE},
        "micro_batch": mb, "eval_batch": eb,
        "lora": {"r": P.LORA_RANK, "alpha": P.LORA_ALPHA} if spec.method == "lora" else None,
        "divergence": {"factor": P.DIVERGE_FACTOR, "consecutive": P.DIVERGE_CONSECUTIVE, "fp32_restart": True},
        "sampler": "with replacement from train_ids(seed, budget), key train",
        "sidecar": [a for a in sc.AREAS if sc.wants(a, spec, fd.row["role"])],  # M10, staged locally
    })
    return cfg


# ------------------------------------------------------------------------------------------ outcome
@dataclass
class RunOutcome:
    run_id: str
    outcome: str                # contracts.status.RUN_OUTCOMES
    record: dict | None = None  # validation-side record (None if failed / not started)
    error: str = ""


def _record_base(spec: RunSpec, cfg: dict, chash: str, ctx: ExecContext, fd: FrozenDataset, attempt: int) -> dict:
    r = {k: None for k in out.RECORD_REQUIRED}
    dev = torch.device(ctx.device)
    r.update({
        "run_id": spec.run_id, "cell_id": spec.cell_id, "spec": spec.to_dict(),
        "config": cfg, "config_hash": chash, "code_hash": ctx.code_hash, "image_hash": ctx.image_hash,
        "frozen_sha256": cfg["dataset"]["frozen_manifest_sha256"], "precision": spec.precision,
        "fp32_fallback": False, "cluster": ctx.cluster, "host": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor() or "cpu",
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda, "packed": ctx.packed,
        "C_used": cfg["dataset"]["C"], "slurm_job_id": ctx.slurm_job_id, "array_task_id": ctx.array_task_id,
        "attempt": attempt, "val_ids_sha256": None, "test_ids_sha256": None,
    })
    return r


def _test_sets(fd: FrozenDataset) -> dict:
    sets = {}
    for g in ("test", "unseen"):
        df = fd.test_windows(g)
        if len(df):
            sets[g] = df
    return sets


def _write_forecasts(adapter, fd, src, ctx, spec, tmp, ckpt, bf16, eb, levels_idx=None) -> tuple[dict, dict, list]:
    """Forecast every test group of the sample; returns (sealed {abspath: sha}, local {relpath: sha}, names)."""
    sealed, local, names = {}, {}, []
    for g, df in _test_sets(fd).items():
        c, _ = src.frame(df)  # target not used
        q = predict(adapter, c, fd.H, bf16, eb)
        sealed_d, local_d, nm = _store(q, g, ckpt, fd, ctx, spec, tmp, levels_idx)
        sealed.update(sealed_d), local.update(local_d), names.append(nm)
    return sealed, local, names


def _store(q: np.ndarray, group: str, ckpt: str, fd, ctx, spec, tmp, levels_idx=None):
    """q [n, H, Q] float32 in data units -> float16 q / s_w + float32 s_w (M10, CONTRACTS §4)."""
    arr = np.ascontiguousarray(np.transpose(q, (0, 2, 1)), dtype=np.float32)  # [n, H, Q] -> [n, Q, H]
    if levels_idx is not None:
        arr = np.ascontiguousarray(arr[:, levels_idx])
    n_nonfinite = int((~np.isfinite(arr)).sum())
    name = out.forecast_name(group, ckpt)
    root = out.sealed_root_for(fd.row["role"], group)
    info = {"rows": len(arr), "nonfinite": n_nonfinite}
    if root is None:
        h = out.write_forecast(tmp / "forecasts" / name, arr, arr.shape[1], arr.shape[2])
        return {}, {str(Path(k).relative_to(tmp)): v for k, v in h.items()}, {"file": f"forecasts/{name}", **info}
    p = out.sealed_forecast_dir(ctx.results_root, root, spec) / name
    h = out.write_forecast(p, arr, arr.shape[1], arr.shape[2])
    return h, {}, {"file": str(p), **info, "sealed": root}


def _save_tensors(path: Path, state: dict) -> None:
    """Write a safetensors file atomically (temp + os.replace)."""
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    save_file({k: v.detach().contiguous().cpu() for k, v in state.items()}, str(tmp))
    os.replace(tmp, path)


def _finish(spec, rec, tmp, final, sealed) -> str:
    rec = out.write_record(tmp / "record.json", rec)
    out.make_done(tmp, spec, rec, sealed)
    return out.publish(tmp, final)


def _prepare(spec: RunSpec, ctx: ExecContext):
    from tsfm_adapt.models import adapter_class

    fd = open_dataset(ctx, spec.dataset)
    cls = adapter_class(spec.model)
    cfg = resolve(spec, fd, ctx, cls)
    chash = config_hash(cfg)
    final = out.run_dir(ctx.results_root, spec)
    return fd, cfg, chash, final


def finished_record(spec: RunSpec, ctx: ExecContext) -> dict | None:
    """The record of a run with a current DONE (config + code hash), else None."""
    _, _, chash, final = _prepare(spec, ctx)
    if out.is_finished(final, chash, ctx.code_hash):
        return json.loads((final / "record.json").read_text())
    return None


ZS_CLAIM_WAIT_S = 900.0  # shared ZS run: wait this long for a concurrent claimant's DONE
ZS_CLAIM_POLL_S = 30.0


def _claim(spec: RunSpec, ctx: ExecContext) -> int | None:
    if not (ctx.claim_attempts and ctx.status_root):
        return 1
    return st.claim_attempt(ctx.status_root, spec.run_id, {"cluster": ctx.cluster, "host": socket.gethostname(),
                                                           "job_key": ctx.job})


def execute_run(spec: RunSpec, ctx: ExecContext) -> RunOutcome:
    """Run one spec unless it has a current DONE. Never raises for a run-level failure (OOM, missing
    LR, ...): returns outcome 'failed' with the error (the cell decides what to do)."""
    try:
        fd, cfg, chash, final = _prepare(spec, ctx)
        if out.is_finished(final, chash, ctx.code_hash):
            return RunOutcome(spec.run_id, "skipped_done", json.loads((final / "record.json").read_text()))
        attempt = _claim(spec, ctx)
        if attempt is None and spec.method == ZS:
            # Shared ZS runs (one per model x dataset x precision, run by every cell of that dataset): packed and
            # concurrent cells claim attempts at the same time, so "exhausted" can mean "others are running it".
            # Wait for their DONE (NFS lag ~60 s) before flagging (lead, smoke 12-17).
            deadline = time.monotonic() + ZS_CLAIM_WAIT_S
            while time.monotonic() < deadline:
                time.sleep(ZS_CLAIM_POLL_S)
                if out.is_finished(final, chash, ctx.code_hash):
                    return RunOutcome(spec.run_id, "skipped_done", json.loads((final / "record.json").read_text()))
        if attempt is None:
            return RunOutcome(spec.run_id, "attempts_exhausted")
        tmp = out.temp_dir(final, ctx.cluster, ctx.job, attempt)
        if tmp.exists():
            import shutil

            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        rec = _record_base(spec, cfg, chash, ctx, fd, attempt)
        ctx.heartbeat.beat(phase="zs" if spec.method == ZS else "train", run_id=spec.run_id, cell_id=spec.cell_id,
                           step=0, step_cap=cfg.get("schedule", {}).get("step_cap", 0), last_val_loss=None,
                           best_val_loss=None)
        if spec.method == ZS:
            rec = _run_zs(spec, fd, cfg, ctx, tmp, rec)
        else:
            rec = _run_train(spec, fd, cfg, ctx, tmp, rec)
        sealed = rec.pop("_sealed")
        pub = _finish(spec, rec, tmp, final, sealed)
        if pub == "duplicate_mismatch":
            print(f"[alarm] {spec.run_id}: duplicate completion with different outputs (kept as .dup-*)", flush=True)
        oc = "done" if rec["status"] == "ok" else "diverged"
        if rec.get("fp32_fallback"):
            oc = "fp32_fallback" if rec["status"] == "ok" else "diverged"
        return RunOutcome(spec.run_id, oc, rec)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        import shutil

        t = locals().get("tmp")
        if t is not None and Path(t).exists():  # no partial temp dirs left behind (a retry starts from step 0)
            shutil.rmtree(t, ignore_errors=True)
        if locals().get("attempt") is not None:  # nor staged ΔW/adapters of an unpublished run
            sc.discard_staged(ctx.local_root, spec)
        return RunOutcome(spec.run_id, "failed", None, f"{type(e).__name__}: {e}"[:1000])
    finally:
        # Free the run's model/optimizer before the next run in this process: reference cycles keep CUDA
        # tensors alive until Python's cyclic GC runs, and empty_cache() alone cannot release live tensors
        # (grid 12-17: toto2-313m reached 22.5 GiB live across runs and OOMed at k = 1 and k = 2).
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# -------------------------------------------------------------------------------------------- zs runs
def _run_zs(spec, fd, cfg, ctx, tmp, rec) -> dict:
    setup_determinism()
    t0 = time.perf_counter()
    bf16 = spec.precision == "bf16"
    a = load(spec.model, ctx.device, fd, fd.C)
    C = min(fd.C, max_context(a) or fd.C)
    src = WindowSource(fd, C)
    eb = cfg["eval_batch"]
    sealed, files = {}, []
    if spec.role == "zs":
        vdf = fd.val_windows("valsub")
        vc, vy = src.frame(vdf)
        v0 = val_loss(a, vc, vy, bf16, eb)
        sealed, _, files = _write_forecasts(a, fd, src, ctx, spec, tmp, "zs", bf16, eb)
        rec.update(val_loss_step0=v0, val_history=[[0, v0]], val_ids_sha256=ids_sha256(vdf.index.to_numpy()),
                   test_ids_sha256=ids_sha256(np.concatenate([d.index.to_numpy() for d in _test_sets(fd).values()]))
                   if _test_sets(fd) else None)
    else:  # zs_l1: union of the main seeds' draws, 9 decile levels
        ids = fd.zs_l1_ids()
        lv = [list(np.round(a.quantile_levels, 6)).index(q) for q in P.ZS_L1_LEVELS]
        qs = []
        for i in range(0, len(ids), 4096):  # bounded host memory for C = 2048
            c, _ = src.pool(ids[i: i + 4096])
            qs.append(predict(a, c, fd.H, bf16, eb))
        s, _, nm = _store(np.concatenate(qs), "draws", "zs", fd, ctx, spec, tmp, lv)
        sealed, files = s, [nm]
        rec.update(train_ids_sha256=ids_sha256(ids), val_history=[])
    rec.update(status="ok", steps_run=0, wall_s=time.perf_counter() - t0, C_used=C,
               quantile_levels=list(P.ZS_L1_LEVELS) if spec.role == "zs_l1" else list(a.quantile_levels),
               forecast_files=files, model_revision=model_revision(a), attention_kernel="default", micro_batch=None,
               n_params_total=a.num_params(), n_params_trainable=0, trainable_fraction=0.0, _sealed=sealed)
    return rec


# ----------------------------------------------------------------------------------------- train runs
def _train_once(spec, fd, cfg, ctx, precision: str, tmp: Path):
    setup_determinism()
    keys = spec.seeding_keys()
    torch.manual_seed(sk.seed_from_key(keys["init"]))  # LoRA init, dropout, framework RNG (§1.2)
    a = load(spec.model, ctx.device, fd, fd.C)
    C = min(fd.C, max_context(a) or fd.C)
    buffers0 = {n: b.detach().clone() for n, b in a.module.named_buffers()}
    torch.manual_seed(sk.seed_from_key(keys["init"]))
    pc = apply_method(a, spec.method, P.LORA_RANK)
    src = WindowSource(fd, C)
    train_ids = fd.train_ids(spec.seed, spec.budget)
    sampler = KeyedSampler(train_ids, keys["train"], BATCH_SIZE)
    vdf = fd.val_windows("valsub")
    vc, vy = src.frame(vdf)
    sched = P.Schedule.for_budget(spec.budget, ctx.schedule_override)
    def hook(**kw):
        ctx.heartbeat.beat(**kw)

    res, base, ft = train_loop(a, sched, sampler, src, vc, vy, cfg["lr"], precision == "bf16", cfg["micro_batch"],
                               cfg["eval_batch"], hook=hook)
    return a, pc, res, base, ft, buffers0, src, train_ids, vdf, C


def _run_train(spec: RunSpec, fd, cfg, ctx, tmp: Path, rec: dict) -> dict:
    t0 = time.perf_counter()
    precision = spec.precision
    a, pc, res, base, ft, buffers0, src, train_ids, vdf, C = _train_once(spec, fd, cfg, ctx, precision, tmp)
    fallback = False
    first_reason = ""
    if res.nonfinite and precision == "bf16":  # §4.3: restart from step 0 in fp32, once
        first_reason = res.reason
        print(f"[fp32 fallback] {spec.run_id}: {res.reason}", flush=True)
        del a
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        precision, fallback = "fp32", True
        a, pc, res, base, ft, buffers0, src, train_ids, vdf, C = _train_once(spec, fd, cfg, ctx, precision, tmp)
    diverged = res.nonfinite or res.diverged
    reason = res.reason if diverged else ""
    if fallback and res.nonfinite:
        reason = f"non-finite recurred in fp32 ({res.reason}); first: {first_reason}"
    ctx.heartbeat.beat(phase="write", step=res.steps_run)
    sealed, files = {}, []
    bf16 = precision == "bf16"
    if not diverged and res.ft_effect_step:
        s, _, files = _write_forecasts(a, fd, src, ctx, spec, tmp, "ft_effect", bf16, cfg["eval_batch"])
        sealed.update(s)
        # no separate 'deployed' file (M10): deployed is step 0 or the ft_effect checkpoint
    # F6 / M10: adapters (head / LoRA, all models) and ΔW (full FT, Part 2 models, 4096/32768,
    # development) are staged on node-local disk; the cell executor publishes the selected LR's.
    buffers_changed = [n for n, b in a.module.named_buffers() if n in buffers0 and not torch.equal(b, buffers0[n])]
    sc.discard_staged(ctx.local_root, spec)
    staged = []
    if not diverged and res.ft_effect_step:
        for area in cfg["sidecar"]:
            st_ = ft if area == "adapters" else {n: ft[n].float() - base[n].float() for n in ft}
            _save_tensors(sc.staged_file(ctx.local_root, area, spec), st_)
            staged.append(area)
    if res.sampled_idx is not None and len(res.sampled_idx):
        out.write_sampled_idx(tmp / "sampled_idx.npy", res.sampled_idx, BATCH_SIZE)
    total = pc.total
    test_sets = _test_sets(fd)
    rec.update({
        "precision": precision, "fp32_fallback": fallback, "fp32_fallback_reason": first_reason or None,
        "model_revision": model_revision(a),
        "train_ids_sha256": ids_sha256(train_ids), "val_ids_sha256": ids_sha256(vdf.index.to_numpy()),
        "test_ids_sha256": ids_sha256(np.concatenate([d.index.to_numpy() for d in test_sets.values()]))
        if test_sets else None,
        "sampled_idx_sha256": ids_sha256(res.sampled_idx) if res.sampled_idx is not None else None,
        "n_params_total": total, "n_params_trainable": pc.trainable, "trainable_fraction": pc.trainable / total,
        "head_params": pc.head, "head_depth": head_depth(a), "lora_modules": _collapse(pc.lora_modules),
        "n_lora_modules": len(pc.lora_modules), "dead_params": _collapse(res.dead_params),
        "attention_kernel": attention_kernel(a, spec.method), "micro_batch": cfg["micro_batch"], "C_used": C,
        "status": "diverged" if diverged else "ok", "divergence_reason": reason or None,
        "steps_run": res.steps_run, "cap_hit": res.cap_hit, "early_stopped": res.early_stopped,
        "ft_effect_step": res.ft_effect_step, "deployed_step": res.deployed_step,
        "val_loss_step0": res.val0, "ft_effect_val_loss": res.ft_effect_val if res.ft_effect_step else None,
        "deployed_val_loss": res.deployed_val, "val_history": res.history, "wall_s": time.perf_counter() - t0,
        "train_compute_s": res.compute_s, "val_s": res.val_s, "peak_mem_mb": res.peak_mem_mb,
        "lr": cfg["lr"], "lr_mult": spec.lr_mult,
        "quantile_levels": list(a.quantile_levels), "forecast_files": files,
        "buffers_changed": buffers_changed, "buffers_equal_base": not buffers_changed, "sidecar_staged": staged,
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "_sealed": sealed,
    })
    for k in ("val_loss_step0", "deployed_val_loss"):
        if rec[k] is not None and not math.isfinite(rec[k]):
            rec[k] = None  # JSON has no NaN; the reason says why
    rec["val_history"] = [[s, v if math.isfinite(v) else None] for s, v in rec["val_history"]]
    del a
    return rec


# ------------------------------------------------------------------------- ΔW / adapter sidecars (M10)
def publish_sidecars(spec: RunSpec, ctx: ExecContext, selected_lr: str) -> dict[str, str]:
    """Publish a selected-LR training run's staged ΔW/adapter files to the NAS areas (§4a).

    Returns {area: 'published' | 'duplicate_identical' | 'duplicate_mismatch' | 'already_published' |
    'rerun_mismatch' | 'no_done'}. If the staged file is missing (the task restarted on another node
    after the sweep), the run is rerun deterministically into a scratch results root, its outputs are
    compared with the published DONE (as for a duplicate) and only the sidecar file is published."""
    import shutil
    import uuid
    from dataclasses import replace

    from tsfm_adapt.finetune.packing import _norm_done

    fd, _, chash, final = _prepare(spec, ctx)
    role = fd.row["role"]
    areas = [a for a in sc.AREAS if sc.wants(a, spec, role)]
    res: dict[str, str] = {}
    todo = [a for a in areas if not sc.is_published(ctx.results_root, a, spec, chash, ctx.code_hash)]
    res.update({a: "already_published" for a in areas if a not in todo})
    if not todo:
        sc.discard_staged(ctx.local_root, spec)
        return res
    if not out.is_finished(final, chash, ctx.code_hash):
        return {**res, **{a: "no_done" for a in todo}}
    done = json.loads((final / "DONE.json").read_text())
    if done["status"] != "ok":
        sc.discard_staged(ctx.local_root, spec)
        return res
    missing = [a for a in todo if not sc.staged_file(ctx.local_root, a, spec).exists()]
    if missing:  # lost staging: deterministic rerun into a scratch root, outputs checked against DONE
        scratch = ctx.local_root / "rerun" / f"{spec.run_id}-{uuid.uuid4().hex[:8]}"
        try:
            o = execute_run(spec, replace(ctx, results_root=scratch, claim_attempts=False,
                                          heartbeat=Heartbeat.null()))
            ok = o.outcome in ("done", "fp32_fallback") and o.record is not None
            if ok:
                again = json.loads((out.run_dir(scratch, spec) / "DONE.json").read_text())
                ok = _norm_done(again, scratch) == _norm_done(done, ctx.results_root)
            if not ok:
                print(f"[alarm] {spec.run_id}: rerun for lost ΔW/adapter staging differs from the published run",
                      flush=True)
                sc.discard_staged(ctx.local_root, spec)
                return {**res, **{a: "rerun_mismatch" for a in todo}}
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    for a in todo:
        res[a] = sc.publish_sidecar(ctx.local_root, ctx.results_root, a, spec, role, selected_lr, done,
                                    ctx.cluster, ctx.job or "local", int(done.get("attempt") or 1))
        if res[a] == "duplicate_mismatch":
            print(f"[alarm] {spec.run_id}: {a} duplicate with different contents (kept as .dup-*)", flush=True)
    sc.discard_staged(ctx.local_root, spec)
    return res
