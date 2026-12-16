"""One run, end to end (F2-F6): resolved config -> skip if DONE -> attempt -> train (fp32 restart once)
-> forecasts on the test sample -> adapter / ΔW / D14 checkpoints -> run record -> DONE -> publish.

Also the two zero-shot run kinds (CONTRACTS §3-§4):
* ``zs``    once per (model, dataset, precision): step-0 validation loss, forecasts ``<group>__zs``;
* ``zs_l1`` once per (model, dataset): forecasts ``draws__zs`` on the union of the main seeds' draws
  (``frozen_windows.zs_l1_ids``), the 9 common decile levels, float16.

Nothing here reads a test target: test windows are forecast from their contexts only.
"""

from __future__ import annotations

import datetime as dt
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
from tsfm_adapt.contracts import seeding as sk
from tsfm_adapt.contracts import status as st
from tsfm_adapt.contracts.hashing import config_hash, sha256_file
from tsfm_adapt.contracts.runspec import BATCH_SIZE, ZS, RunSpec
from tsfm_adapt.contracts.tables import FrozenDataset
from tsfm_adapt.finetune import protocol as P
from tsfm_adapt.finetune.frozen_windows import KeyedSampler, WindowSource, ids_sha256, zs_l1_ids
from tsfm_adapt.finetune.heartbeat import Heartbeat
from tsfm_adapt.finetune.loop import _collapse
from tsfm_adapt.finetune.methods import apply_method
from tsfm_adapt.finetune.runloop import LoopResult, predict, setup_determinism, train_loop, val_loss
from tsfm_adapt.settings import REPO_ROOT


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
    save_d14: bool = False                 # D14 intermediate checkpoints (off until infra's A7 table)
    schedule_override: dict | None = None  # tests / smoke only (enters the config hash)
    heartbeat: Heartbeat = field(default_factory=Heartbeat.null)
    claim_attempts: bool = True            # status/attempts/<run_id>/attempt-k (needs status_root)
    env: dict = field(default_factory=lambda: dict(os.environ))

    def __post_init__(self):
        self.results_root = Path(self.results_root)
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


def open_dataset(ctx: ExecContext, dataset: str) -> FrozenDataset:
    k = (dataset, str(ctx.nas_root), str(ctx.datasets_csv))
    if k not in _DATASET_CACHE:
        _DATASET_CACHE[k] = FrozenDataset.open(dataset, nas_root=ctx.nas_root, datasets_csv=ctx.datasets_csv,
                                               verify=True)
    return _DATASET_CACHE[k]


# --------------------------------------------------------------------------------------- model bits
_FLOWSTATE_DOMAIN = {"retail": "Sales", "transport": "Transport", "health": "Healthcare"}
_FREQ_ALIASES = {"h": "H", "min": "T", "s": "S", "d": "D", "b": "D", "w": "W", "m": "M", "me": "M", "ms": "M",
                 "q": "Q", "qe": "Q", "y": "A", "ye": "A"}


def task_kwargs(fd: FrozenDataset) -> dict:
    """``set_task`` arguments (only FlowState uses them): GIFT-style freq and domain, or an explicit
    scale factor from ``configs/protocol_tasks.yaml`` (physiological / unusual frequencies)."""
    import yaml

    f = REPO_ROOT / "configs" / "protocol_tasks.yaml"
    over = (yaml.safe_load(f.read_text()) or {}).get(fd.dataset_id, {}) if f.exists() else {}
    m = re.fullmatch(r"(\d*)([A-Za-z]+)(-.*)?", str(fd.row.get("freq", "")))
    freq = str(fd.row.get("freq", ""))
    if m:
        unit = _FREQ_ALIASES.get(m.group(2).lower(), m.group(2))
        freq = f"{m.group(1)}{unit}{m.group(3) or ''}"
    return {"freq": freq, "domain": _FLOWSTATE_DOMAIN.get(str(fd.row.get("domain", ""))), **over}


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
    a.set_task(**task_kwargs(fd))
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
        mb, eb = P.micro_batch(spec.model, "zs", C)
        cfg["eval_batch"] = eb
        cfg["levels"] = "zs_l1_deciles" if spec.role == "zs_l1" else "model"
        return cfg
    sched = P.Schedule.for_budget(spec.budget, ctx.schedule_override)
    mb, eb = P.micro_batch(spec.model, spec.method, C)
    cfg.update({
        "budget": {"nominal": spec.budget, "b_eff": fd.b_eff(spec.budget)},
        "schedule": sched.__dict__ | {"early_evals": list(sched.early_evals)},
        "lr": P.lr_for(spec.model, spec.method, spec.lr_mult), "lr_centre": P.lr_centre(spec.model, spec.method),
        "optimizer": {"name": "AdamW", "weight_decay": P.WEIGHT_DECAY, "grad_clip": P.GRAD_CLIP, "batch": BATCH_SIZE},
        "micro_batch": mb, "eval_batch": eb,
        "lora": {"r": P.LORA_RANK, "alpha": P.LORA_ALPHA} if spec.method == "lora" else None,
        "divergence": {"factor": P.DIVERGE_FACTOR, "consecutive": P.DIVERGE_CONSECUTIVE, "fp32_restart": True},
        "sampler": "with replacement from train_ids(seed, budget), key train",
        "outputs": {"delta_w": P.wants_delta_w(spec.model, spec.budget, fd.row["role"]),
                    "adapter": spec.method in ("head", "lora"),
                    "d14": P.wants_d14(spec.model, spec.budget, ctx.save_d14)},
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
        "schema_version": SCHEMA_VERSION, "run_id": spec.run_id, "cell_id": spec.cell_id, "spec": spec.to_dict(),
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
    arr = np.transpose(q, (0, 2, 1))  # [n, H, Q] -> [n, Q, H]
    if levels_idx is not None:
        arr = arr[:, levels_idx]
    a16 = arr.astype(np.float16)
    n_overflow = int((~np.isfinite(a16) & np.isfinite(arr)).sum())
    if n_overflow:
        print(f"[warn] {spec.run_id} {group}__{ckpt}: {n_overflow} values overflow float16", flush=True)
    name = out.forecast_name(group, ckpt)
    root = out.sealed_root_for(fd.row["role"], group)
    if root is None:
        h = out.write_forecast(tmp / "forecasts" / name, a16, a16.shape[1], a16.shape[2])
        return {}, {f"forecasts/{name}": h}, {"file": f"forecasts/{name}", "rows": len(a16), "f16_overflow": n_overflow}
    p = out.sealed_forecast_dir(ctx.results_root, root, spec) / name
    h = out.write_forecast(p, a16, a16.shape[1], a16.shape[2])
    return {str(p): h}, {}, {"file": str(p), "rows": len(a16), "f16_overflow": n_overflow, "sealed": root}


def _save_tensors(path: Path, state: dict) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(path))


def _finish(spec, rec, tmp, final, sealed) -> str:
    out.check_record(rec)
    out.write_json(tmp / "record.json", rec)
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
        t = locals().get("tmp")
        if t is not None and Path(t).exists():  # no partial temp dirs left behind (a retry starts from step 0)
            import shutil

            shutil.rmtree(t, ignore_errors=True)
        return RunOutcome(spec.run_id, "failed", None, f"{type(e).__name__}: {e}"[:1000])
    finally:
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
        ids = zs_l1_ids(fd)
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
    ckpt_dir = tmp / "ckpts"
    d14 = cfg["outputs"]["d14"]

    def on_ckpt(step, state):
        _save_tensors(ckpt_dir / f"step{step}.safetensors", state)

    def hook(**kw):
        ctx.heartbeat.beat(**kw)

    res, base, ft = train_loop(a, sched, sampler, src, vc, vy, cfg["lr"], precision == "bf16", cfg["micro_batch"],
                               cfg["eval_batch"], hook=hook, ckpt_steps=P.D14_STEPS if d14 else (),
                               on_ckpt=on_ckpt if d14 else None)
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
        import shutil

        shutil.rmtree(tmp / "ckpts", ignore_errors=True)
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
        # 'deployed' is either step 0 or the ft_effect checkpoint, so it never needs its own file (§5.3)
    # F6: adapters (head / LoRA, all models), ΔW (Part 2 models, 4096/32768, development), buffer check
    buffers_changed = [n for n, b in a.module.named_buffers() if n in buffers0 and not torch.equal(b, buffers0[n])]
    if not diverged and res.ft_effect_step:
        if cfg["outputs"]["adapter"]:
            _save_tensors(tmp / "adapter.safetensors", ft)
        if cfg["outputs"]["delta_w"] and spec.method != "lora":
            _save_tensors(tmp / "delta_w.safetensors", {n: ft[n] - base[n] for n in ft})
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
        "buffers_changed": buffers_changed, "buffers_equal_base": not buffers_changed,
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "_sealed": sealed,
    })
    for k in ("val_loss_step0", "deployed_val_loss"):
        if rec[k] is not None and not math.isfinite(rec[k]):
            rec[k] = None  # JSON has no NaN; the reason says why
    rec["val_history"] = [[s, v if math.isfinite(v) else None] for s, v in rec["val_history"]]
    del a
    return rec
