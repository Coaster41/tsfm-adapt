"""Round-3 phases: LR range test (B2), correctness gates (C1-C3, C5, C6), eval-cadence study
(A5) and pilot cells (D). Each phase is (expand(cfg) -> tasks, execute(task, cfg, device) ->
rows) and runs through ``tsfm_adapt.timing.cli`` like the timing phases.
"""

from __future__ import annotations

import itertools
import math
import re
import time
from types import SimpleNamespace

import numpy as np
import torch

from tsfm_adapt.finetune.loop import Chunker, _loader, _train_step, finetune, scaled_pinball, val_loss
from tsfm_adapt.finetune.lr_range import RangeTestConfig, lr_range_test
from tsfm_adapt.finetune.methods import apply_method
from tsfm_adapt.protocol.common import (
    MODELS_R3, Data, Task, free, ft_config, grid_for, is_task_shaped, load_lr_grid, make_adapter, test_metrics,
)
from tsfm_adapt.timing.env import SharingMonitor


def _methods(model: str, cfg: dict) -> list[str]:
    return ["full"] if is_task_shaped(model) else cfg.get("methods", ["head", "lora", "full"])


def _model_method_tasks(prefix: str, cfg: dict) -> list[dict]:
    return [{"id": f"{prefix}__{m}__{meth}", "model": m, "method": meth}
            for m in cfg.get("models", MODELS_R3) for meth in _methods(m, cfg)]


def _run_row(res, data: Data, metrics: dict | None, zs: dict | None) -> dict:
    """Flat row for one FT run: loop fields + ft_effect/deployed/ZS test metrics."""
    row = res.as_row()
    if metrics is not None:
        row.update({f"ft_{k}": v for k, v in metrics.items()})
    if zs is not None:
        row.update({f"zs_{k}": v for k, v in zs.items()})
        dep = zs if res.deployed_step == 0 or metrics is None else metrics
        row.update({f"dep_{k}": v for k, v in dep.items()})
    row.update({"dataset": data.task.name, "term": data.task.term, "context_length": data.task.context_length,
                "horizon": data.horizon, "n_val_windows": len(data.val), "n_test_windows": len(data.test)})
    return row


# ---------------------------------------------------------------- B2: LR range test

def lrrange_tasks(cfg: dict) -> list[dict]:
    return _model_method_tasks("R", cfg)


def run_lrrange(task: dict, cfg: dict, device) -> list[dict]:
    data = Data(Task.from_dict(cfg["dataset"]))
    train = data.train(cfg.get("budget", 4096))
    a = make_adapter(task["model"], device, data)
    rc = RangeTestConfig(method=task["method"], **cfg.get("range", {}))
    t0 = time.perf_counter()
    with SharingMonitor(a.device) as mon:
        out = lr_range_test(a, train, rc)
    return [{"model": task["model"], **out, "gpu_s": time.perf_counter() - t0, "dataset": data.task.name,
             "horizon": data.horizon, **mon.fields()}]


# ---------------------------------------------------------------- C1: gradient / parameter audit

def audit_tasks(cfg: dict) -> list[dict]:
    return _model_method_tasks("C1", cfg)


def _batch(data: Data, n: int, budget: int = 4096, offset: int = 0):
    w = data.train(budget)
    pairs = [w.get(i) for i in range(offset, offset + n)]
    return (torch.stack([torch.from_numpy(c) for c, _ in pairs]), torch.stack([torch.from_numpy(t) for _, t in pairs]))


# A tensor "has no gradient" if its max |grad| over the audit batches and steps is at most
# this fraction of the model's largest: a softmax over one unmasked key leaves fp32 residue of
# 1e-11 (Chronos-2) to 6e-8 (TimesFM-3 last layers); real gradients are >= ~1e-4 relative.
ZERO_GRAD_REL = 1e-6


@torch.no_grad()
def _merge_lora(m) -> float:
    """Fold a LoRA layer's delta into its base weight, then zero lora_B. Returns the base
    layer's forward scale k (y = k x W^T + b): u-muP layers (``unit_scaling.Linear``, Toto-2)
    have k = 1/sqrt(fan_in), so the delta is added as dW / k; peft's own merge assumes k = 1."""
    base = m.get_base_layer()
    W = base.weight
    k = 1.0
    if W.dim() == 2:
        eye = torch.eye(W.shape[1], device=W.device, dtype=W.dtype)
        y = base(eye) - base(torch.zeros_like(eye[:1]))  # [in, out] = k * W^T
        k = float((y * W.T).sum() / (W.T * W.T).sum())
    for name in m.active_adapters:
        if name in m.lora_A:
            W += (m.get_delta_weight(name) / k).to(W.dtype)
            m.lora_B[name].weight.zero_()
    return k


def run_audit(task: dict, cfg: dict, device) -> list[dict]:
    """Every intended trainable param gets a nonzero grad (except declared structural
    zeros, which must be exactly zero); frozen params and buffers are bit-identical after
    ``steps`` optimizer steps; trainable params with grads move; head-only moves only the
    head; merged LoRA weights reproduce the adapter forward."""
    from peft.tuners.lora import LoraLayer

    data = Data(Task.from_dict(cfg["dataset"]))
    model, method = task["model"], task["method"]
    a = make_adapter(model, device, data)
    torch.manual_seed(0)
    pc = apply_method(a, method, 8)
    named = dict(a.module.named_parameters())
    trainable = {n: p for n, p in named.items() if p.requires_grad}
    frozen0 = {n: p.detach().clone() for n, p in named.items() if not p.requires_grad}
    buffers0 = {n: b.detach().clone() for n, b in a.module.named_buffers()}
    train0 = {n: p.detach().clone() for n, p in trainable.items()}
    levels = torch.tensor(a.quantile_levels, device=a.device)
    h = data.horizon

    # gradients: fp32, eval mode (no dropout), summed |grad| over 3 batches
    a.module.eval()
    gsum = {n: torch.zeros((), device=a.device) for n in trainable}
    for k in range(3):
        ctx, y = (t.to(a.device) for t in _batch(data, 16, offset=16 * k))
        for p in trainable.values():
            p.grad = None
        scaled_pinball(a.forward_train(ctx, y, h).float(), y, ctx, levels).backward()
        for n, p in trainable.items():
            if p.grad is not None:
                gsum[n] = torch.maximum(gsum[n], p.grad.detach().float().abs().max())
    # structural-zero claims are judged on these fp32 eval-mode grads (bf16 training steps
    # leave larger rounding residue in a softmax over one key)
    g_eval = {n: float(g) for n, g in gsum.items()}
    zero_at_init = {n for n, g in gsum.items() if float(g) <= ZERO_GRAD_REL * max(float(v) for v in gsum.values())}
    structural = [re.compile(r) for r in a.structural_zero_grad]
    nonfinite = [n for n, g in gsum.items() if not math.isfinite(float(g))]

    # 20 optimizer steps in train mode at the grid centre
    try:
        lr = load_lr_grid()[model][method]["centre"]
    except KeyError:
        lr = 1e-4
    opt = torch.optim.AdamW(list(trainable.values()), lr=lr)
    a.module.train()
    step_cfg = SimpleNamespace(bf16=True, grad_clip=1.0)
    for k in range(cfg.get("steps", 20)):
        ctx, y = (t.to(a.device) for t in _batch(data, 32, offset=(32 * k) % 2048))
        _train_step(a, opt, list(trainable.values()), ctx, y, levels, h, step_cfg, Chunker(32))
        # grads stay on the params after the step: accumulate them too (LoRA A gets zero
        # grad while B is still exactly zero, i.e. before the first step)
        for n, p in trainable.items():
            if p.grad is not None:
                gsum[n] = torch.maximum(gsum[n], p.grad.detach().float().abs().max())
    gmax = max(float(v) for v in gsum.values())
    zero = [n for n, g in gsum.items() if float(g) <= ZERO_GRAD_REL * gmax]
    geval_max = max(g_eval.values())
    is_struct = {n: any(r.search(n) for r in structural) for n in trainable}
    expected_zero = [n for n in trainable if is_struct[n] and g_eval[n] <= ZERO_GRAD_REL * geval_max]
    structural_nonzero = [n for n in trainable if is_struct[n] and n not in expected_zero]
    # "dead" = exactly zero gradient everywhere (u-muP models have legitimately tiny grads on
    # some tensors, so a relative tolerance would flag live parameters)
    unexpected_zero = [n for n in trainable if not is_struct[n] and float(gsum[n]) == 0.0]
    zero = sorted(set(zero) | set(expected_zero))
    frozen_changed = [n for n, p in named.items() if not p.requires_grad and not torch.equal(p, frozen0[n])]
    buffers_changed = [n for n, b in a.module.named_buffers() if n in buffers0 and not torch.equal(b, buffers0[n])]
    with_grad = [n for n in trainable if n not in zero]
    not_moved = [n for n in with_grad if torch.equal(trainable[n], train0[n])]
    head_violation = []
    if method == "head":
        head_violation = [n for n in trainable if not any(n.startswith(p) for p in a.head_prefixes)]

    merge_diff, nonunit = math.nan, []
    if method == "lora":
        a.module.eval()
        ctx, _ = _batch(data, 16, offset=4000 - 16)
        ctx = ctx.to(a.device)
        with torch.no_grad():
            before = a.forward(ctx, h).float()
            base_scales = [_merge_lora(m) for m in a.module.modules() if isinstance(m, LoraLayer)]
            after = a.forward(ctx, h).float()
        merge_diff = float((before - after).abs().max() / before.abs().max().clamp(min=1.0))
        nonunit = sorted({round(k, 6) for k in base_scales if abs(k - 1) > 1e-6})

    ok = (not unexpected_zero and not nonfinite and not frozen_changed and not not_moved
          and not head_violation and not structural_nonzero and (method != "lora" or merge_diff < 1e-3))
    return [{
        "model": model, "method": method, "trainable_params": pc.trainable, "total_params": pc.total,
        "head_share": pc.head_share, "n_lora_modules": len(pc.lora_modules),
        "n_trainable_tensors": len(trainable), "n_zero_grad": len(zero),
        "expected_zero_grad": ";".join(expected_zero)[:2000],
        "structural_eval_grad_rel_max": max((g_eval[n] / geval_max for n in trainable if is_struct[n]), default=math.nan), "unexpected_zero_grad": ";".join(unexpected_zero)[:2000],
        "unexpected_zero_grad_numel": sum(trainable[n].numel() for n in unexpected_zero),
        "structural_but_nonzero": ";".join(structural_nonzero), "nonfinite_grad": ";".join(nonfinite),
        "frozen_changed": ";".join(frozen_changed)[:2000], "buffers_changed": ";".join(buffers_changed)[:2000],
        "trainable_not_moved": ";".join(not_moved)[:2000], "head_violation": ";".join(head_violation)[:2000],
        "lora_merge_rel_diff": merge_diff, "lora_base_forward_scales": str(nonunit), "n_zero_grad_at_init": len(zero_at_init),
        "audit_lr": lr, "pass": ok,
    }]


# ---------------------------------------------------------------- C2: overfit 32 windows

def overfit_tasks(cfg: dict) -> list[dict]:
    tasks = []
    for s in cfg["settings"]:
        models = s.get("models", cfg.get("models", MODELS_R3))
        for m in models:
            for meth in _methods(m, cfg):
                tasks.append({"id": f"C2__{s['name']}__{m}__{meth}", "model": m, "method": meth, "setting": s})
    return tasks


def _overfit_once(model: str, method: str, data: Data, w, lr: float, cfg: dict, device) -> dict:
    a = make_adapter(model, device, data)
    pairs = [w.get(i) for i in range(32)]
    ctx = torch.stack([torch.from_numpy(c) for c, _ in pairs]).to(a.device)
    y = torch.stack([torch.from_numpy(t) for _, t in pairs]).to(a.device)
    levels = torch.tensor(a.quantile_levels, device=a.device)
    h = data.horizon
    torch.manual_seed(0)
    apply_method(a, method, 8)
    trainable = [p for p in a.module.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    step_cfg = SimpleNamespace(bf16=True, grad_clip=1.0)

    @torch.no_grad()
    def losses() -> tuple[float, float]:
        a.module.eval()
        with torch.autocast(a.device.type, torch.bfloat16):
            tf = scaled_pinball(a.forward_train(ctx, y, h).float(), y, ctx, levels).item()
            inf = scaled_pinball(a.forward(ctx, h).float(), y, ctx, levels).item()
        a.module.train()
        return tf, inf

    tf0, inf0 = losses()
    curve = [(0, tf0, inf0)]
    step, t0 = 0, time.perf_counter()
    max_steps, check = cfg.get("max_steps", 2000), cfg.get("check_every", 100)
    a.module.train()
    diverged = False
    while step < max_steps:
        loss, norm = _train_step(a, opt, trainable, ctx, y, levels, h, step_cfg, Chunker(32))
        step += 1
        if not (math.isfinite(loss) and math.isfinite(norm)):
            diverged = True
            break
        if step % check == 0 or step == max_steps:
            tf, inf = losses()
            curve.append((step, tf, inf))
            if tf < cfg.get("stop_at", 0.02) * tf0:
                break
    tf1, inf1 = losses()
    if not (math.isfinite(tf1) and math.isfinite(inf1)):
        diverged = True
    tf_drop, inf_drop = 1 - tf1 / tf0, 1 - inf1 / inf0
    transfer = inf_drop / tf_drop if tf_drop > 0 else math.nan
    passed = tf_drop >= 0.9 and transfer >= cfg.get("min_transfer", 0.8) and not diverged
    row = {
        "model": model, "method": method, "horizon": h, "lr": lr, "steps": step,
        "tf_loss_0": tf0, "tf_loss_end": tf1, "inf_loss_0": inf0, "inf_loss_end": inf1,
        "tf_drop": tf_drop, "inf_drop": inf_drop, "transfer": transfer, "diverged": diverged,
        "teacher_forcing": a.teacher_forcing, "uses_tf": a.teacher_forcing != "none" and h > (a.single_pass_horizon or 10**9),
        "pass": passed, "pass_loss_only": tf_drop >= 0.9 and not diverged, "gpu_s": time.perf_counter() - t0,
        "curve": ";".join(f"{st}:{x:.4g}:{z:.4g}" for st, x, z in curve),
    }
    del a
    free(device)
    return row


def run_overfit(task: dict, cfg: dict, device) -> list[dict]:
    """Memorise 32 fixed windows. LR: top of the (model, method) grid; if that diverges or
    does not reach a 90% TF-loss drop, retry from the pretrained weights at the grid centre,
    then the grid bottom (a 2000-step run on 32 windows is harsher than the 100-step range
    ramp). The first LR that memorises is reported; every attempt is listed."""
    s = task["setting"]
    data = Data(Task.from_dict(s["dataset"]))
    model, method = task["model"], task["method"]
    w = data.train(4096)
    g = load_lr_grid()[model][method]["grid"]
    attempts = []
    for lr in (g[-1], g[1], g[0]):
        row = _overfit_once(model, method, data, w, lr * cfg.get("lr_mult", 1.0), cfg, device)
        attempts.append(row)
        if row["pass_loss_only"]:
            break
    row = dict(attempts[-1])
    row.update(setting=s["name"], n_attempts=len(attempts),
               attempts=" | ".join(f"lr {r['lr']:.3g}: TF -{r['tf_drop']:.0%}, inf -{r['inf_drop']:.0%}"
                                   f"{' DIV' if r['diverged'] else ''}" for r in attempts))
    return [row]


# ---------------------------------------------------------------- C3: objective consistency

def consist_tasks(cfg: dict) -> list[dict]:
    return _model_method_tasks("C3", cfg)


def run_consist(task: dict, cfg: dict, device) -> list[dict]:
    data = Data(Task.from_dict(cfg["dataset"]))
    model, method = task["model"], task["method"]
    a = make_adapter(model, device, data)
    lr = grid_for(model, method)[1]
    fc = ft_config(method, lr, track_tf_val=True, early_stopping=False, **cfg.get("ft", {}))
    res = finetune(a, data.train(cfg.get("budget", 4096)), data.val, fc)
    tf = np.array([hh["tf_val"] for hh in res.history])
    inf = np.array([hh["val"] for hh in res.history])
    ok = np.isfinite(tf) & np.isfinite(inf)
    pear = float(np.corrcoef(tf[ok], inf[ok])[0, 1]) if ok.sum() > 2 else math.nan
    from scipy.stats import spearmanr

    spear = float(spearmanr(tf[ok], inf[ok]).statistic) if ok.sum() > 2 else math.nan
    return [{
        "model": model, "method": method, "lr": lr, "horizon": data.horizon,
        "single_pass_horizon": a.single_pass_horizon, "teacher_forcing": a.teacher_forcing,
        "pearson": pear, "spearman": spear, "n_checkpoints": int(ok.sum()),
        "tf_val": ";".join(f"{x:.5f}" for x in tf), "inf_val": ";".join(f"{x:.5f}" for x in inf),
        "steps": res.steps, "diverged": res.diverged,
    }]


# ---------------------------------------------------------------- C5: determinism

def determ_tasks(cfg: dict) -> list[dict]:
    return _model_method_tasks("C5", cfg)


def run_determ(task: dict, cfg: dict, device) -> list[dict]:
    data = Data(Task.from_dict(cfg["dataset"]))
    model, method = task["model"], task["method"]
    lr = grid_for(model, method)[1]
    rows = []
    for rep, seed in (("a", 0), ("b", 0), ("c", 1)):
        a = make_adapter(model, device, data)
        fc = ft_config(method, lr, seed=seed, early_stopping=False, **cfg.get("ft", {}))
        res = finetune(a, data.train(cfg.get("budget", 512)), data.val, fc)
        m = test_metrics(a, data)
        rows.append({"model": model, "method": method, "rep": rep, "seed": seed, "lr": lr,
                     "val_history": res.as_row()["val_history"], "best_val_loss": res.best_val_loss,
                     **{f"ft_{k}": v for k, v in m.items()}})
        del a
        free(device)
    return rows


# ---------------------------------------------------------------- C6: LR sweep

def lrsweep_tasks(cfg: dict) -> list[dict]:
    return _model_method_tasks("C6", cfg)


def run_lrsweep(task: dict, cfg: dict, device) -> list[dict]:
    data = Data(Task.from_dict(cfg["dataset"]))
    model, method = task["model"], task["method"]
    g = load_lr_grid()[model][method]
    rows = []
    for mult in cfg.get("multipliers", [1 / 16, 1 / 4, 1, 4, 16]):
        lr = g["centre"] * mult
        a = make_adapter(model, device, data)
        t0 = time.perf_counter()
        res = finetune(a, data.train(cfg.get("budget", 4096)), data.val, ft_config(method, lr, **cfg.get("ft", {})))
        rows.append({"model": model, "method": method, "lr": lr, "mult": mult, "in_grid": mult in (0.25, 1, 4),
                     "gpu_s": time.perf_counter() - t0, **_run_row(res, data, None, None)})
        del a
        free(device)
    return rows


# ---------------------------------------------------------------- A5: eval cadence

def cadence_tasks(cfg: dict) -> list[dict]:
    tasks = []
    for d in cfg["datasets"]:
        t = Task.from_dict(d)
        for m, meth, cad in itertools.product(cfg["models"], cfg.get("methods", ["head", "lora", "full"]), cfg["cadences"]):
            tid = f"A5__{t.slug}__{m}__{meth}__e{cad['eval_every']}p{cad['patience']}"
            tasks.append({"id": tid, "model": m, "method": meth, "dataset": d, "cadence": cad})
    return tasks


def run_cadence(task: dict, cfg: dict, device) -> list[dict]:
    data = Data(Task.from_dict(task["dataset"]))
    model, method = task["model"], task["method"]
    lr = grid_for(model, method)[1]
    a = make_adapter(model, device, data)
    zs = test_metrics(a, data)
    t0 = time.perf_counter()
    with SharingMonitor(a.device) as mon:
        res = finetune(a, data.train(cfg.get("budget", 4096), min_pool=0), data.val,
                       ft_config(method, lr, **task["cadence"]))
        m = test_metrics(a, data)
    return [{"model": model, "method": method, "lr": lr, **task["cadence"], "budget": cfg.get("budget", 4096),
             "gpu_s": time.perf_counter() - t0, **_run_row(res, data, m, zs), **mon.fields()}]


# ---------------------------------------------------------------- D: pilot cells

def pilot_tasks(cfg: dict) -> list[dict]:
    """Dataset-major: every (model, method, budget) of dataset 1 before dataset 2."""
    tasks = []
    for d in cfg["datasets"]:
        t = Task.from_dict(d)
        for budget, m in itertools.product(cfg["budgets"], cfg.get("models", MODELS_R3)):
            for meth in _methods(m, cfg):
                tasks.append({"id": f"D__{t.slug}__{budget}__{m}__{meth}", "model": m, "method": meth,
                              "dataset": d, "budget": budget})
    return tasks


def run_pilot_cell(task: dict, cfg: dict, device) -> list[dict]:
    """3 LRs at seed 0 -> LR with the best ft_effect val among non-diverged runs ->
    2 more seeds at that LR. One row per run; ZS test metrics on every row."""
    data = Data(Task.from_dict(task["dataset"]))
    model, method, budget = task["model"], task["method"], task["budget"]
    train = data.train(budget)
    lrs = grid_for(model, method)
    ft_kw = cfg.get("ft", {})
    zs = None
    rows = []

    def one(lr: float, seed: int, stage: str) -> dict:
        nonlocal zs
        t0 = time.perf_counter()
        a = make_adapter(model, device, data)
        if zs is None:
            zs = test_metrics(a, data)
        with SharingMonitor(a.device) as mon:
            res = finetune(a, train, data.val, ft_config(method, lr, seed=seed, **ft_kw))
            m = test_metrics(a, data) if res.best_step > 0 else None
        row = {"model": model, "method": method, "budget": budget, "budget_effective": len(train),
               "lr": lr, "seed": seed, "data_seed": data.data_seed, "stage": stage,
               "device_name": torch.cuda.get_device_name(a.device) if a.device.type == "cuda" else "cpu",
               "teacher_forcing": a.teacher_forcing, **_run_row(res, data, m, zs),
               "gpu_s": time.perf_counter() - t0, **mon.fields()}
        del a
        free(device)
        return row

    for lr in lrs:
        rows.append(one(lr, 0, "lr"))
    valid = [r for r in rows if not r["diverged"] and r["best_step"] > 0 and math.isfinite(r["best_val_loss"])]
    if not valid:
        for r in rows:
            r["selection"] = "all_diverged"
        return rows
    sel = min(valid, key=lambda r: r["best_val_loss"])
    for r in rows:
        r["selected_lr"] = sel["lr"]
        r["selection"] = "ok"
    for seed in cfg.get("extra_seeds", [1, 2]):
        r = one(sel["lr"], seed, "seed")
        r["selected_lr"], r["selection"] = sel["lr"], "ok"
        rows.append(r)
    return rows


# ---------------------------------------------------------------- D diagnostic: positive control, longer

def pctrl_tasks(cfg: dict) -> list[dict]:
    """Positive-control diagnostic: does the gap to the oracle close with more steps / a higher LR?
    One seed-0 run per (model, method, LR multiplier of the grid top)."""
    d = cfg["dataset"]
    t = Task.from_dict(d)
    return [{"id": f"P__{t.slug}__{cfg['budget']}__{m}__{meth}__x{k:g}", "model": m, "method": meth,
             "dataset": d, "budget": cfg["budget"], "lr_mult": k}
            for m in cfg["models"] for meth in _methods(m, cfg) for k in cfg["lr_mults"]]


def run_pctrl(task: dict, cfg: dict, device) -> list[dict]:
    data = Data(Task.from_dict(task["dataset"]))
    model, method = task["model"], task["method"]
    lr = grid_for(model, method)[-1] * task["lr_mult"]
    a = make_adapter(model, device, data)
    zs = test_metrics(a, data)
    t0 = time.perf_counter()
    with SharingMonitor(a.device) as mon:
        res = finetune(a, data.train(task["budget"]), data.val, ft_config(method, lr, **cfg.get("ft", {})))
        m = test_metrics(a, data) if res.best_step > 0 else None
    return [{"model": model, "method": method, "budget": task["budget"], "lr": lr, "lr_mult": task["lr_mult"],
             "seed": 0, **_run_row(res, data, m, zs), "gpu_s": time.perf_counter() - t0, **mon.fields()}]


PHASES = {
    "lrrange": (lrrange_tasks, run_lrrange),
    "audit": (audit_tasks, run_audit),
    "overfit": (overfit_tasks, run_overfit),
    "consist": (consist_tasks, run_consist),
    "determ": (determ_tasks, run_determ),
    "lrsweep": (lrsweep_tasks, run_lrsweep),
    "cadence": (cadence_tasks, run_cadence),
    "pilot": (pilot_tasks, run_pilot_cell),
    "pctrl": (pctrl_tasks, run_pctrl),
}
