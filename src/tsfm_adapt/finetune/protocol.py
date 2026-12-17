"""F1: the v6.2 training protocol, resolved per run (spec §5.2-§5.3, amendment M1).

The budget rows come from ``contracts.runspec.PROTOCOL_ROWS`` (imported, never copied). This module
turns a row into the concrete schedule a run follows and resolves everything else a run's config
needs: the LR (centre x multiplier label), precision, micro-batch, eval batch, context length.

Schedule (``Schedule``):
* evaluations (validation, valsub, inference path) at step 0, at every ``eval_every`` steps up to the
  cap, at the cap, and at the row's unconditional early steps (64: 2,5,10,15,20; 512: 5,10,15,20);
* ``patience`` counts only the evaluations on the ``eval_every`` grid (G5): an early evaluation can
  improve the best post-step-0 loss (and so reset the counter) but never adds to it;
* stop after ``patience`` grid evaluations without improving the best post-step-0 loss, or at the cap.

LR: ``centre x LABEL_TO_MULT[label]``; centre = lr_div / 100 per (model, method) from the LR range
test, read from ``configs/lr_grid.yaml`` (the roster's grid, round-3 rule) overlaid with
``configs/protocol_lr_extra.yaml`` (models added later, e.g. chronos2-synth).

Precision (§5.2, §4.3): bf16 autocast with fp32 master weights, except FlowState (always fp32) and
Kairos full FT (fp32). ``cell_precision`` is what a scheduler should put in a CellSpec; the executor
upgrades a bf16 cell of a forced-fp32 pair to fp32 itself (run IDs then say fp32).

Micro-batch (§5.2, M10): training 32 everywhere; evaluation batch per (model, C) from
``configs/protocol_microbatch.yaml`` (infra's OOM probe; FlowState 32). An OOM fails the run; nothing
adapts. ΔW/adapter eligibility lives in ``contracts.sidecar.wants`` (M10); D14 checkpoints are off.
"""

from __future__ import annotations

import functools
from dataclasses import asdict, dataclass

import yaml

from tsfm_adapt.contracts import runspec as rs
from tsfm_adapt.contracts import seeding as sk
from tsfm_adapt.settings import REPO_ROOT

LR_GRID_FILES = (REPO_ROOT / "configs" / "lr_grid.yaml", REPO_ROOT / "configs" / "protocol_lr_extra.yaml")
MICROBATCH_FILE = REPO_ROOT / "configs" / "protocol_microbatch.yaml"

LORA_RANK, LORA_ALPHA = 8, 16
WEIGHT_DECAY, GRAD_CLIP = 0.0, 1.0
DIVERGE_FACTOR, DIVERGE_CONSECUTIVE = 1.5, 3  # §4.3: val loss > 1.5 x step 0 for 3 consecutive evals
ZS_L1_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # §5.5 L1 ZS forecasts: 9 common levels
LOSS_VERSION = "M2: pinball(model levels)/max(nanmean|ctx|, 0.1*mean|y|), clamp 1e-6, 0 if no observed ctx"

# §5.2 / §4.2 (M8): pairs that train in fp32 regardless of the cell's precision
FP32_ALWAYS = {"flowstate-r1.1": ("head", "lora", "full", "zs")}
FP32_METHODS = {("kairos-23m", "full"), ("kairos-10m", "full"), ("kairos-50m", "full")}

@dataclass(frozen=True)
class Schedule:
    step_cap: int
    eval_every: int
    early_evals: tuple[int, ...]
    patience: int

    @classmethod
    def for_budget(cls, budget: int, override: dict | None = None) -> "Schedule":
        r = rs.PROTOCOL_ROWS[budget]
        s = cls(r["step_cap"], r["eval_every"], tuple(r["early_evals"]), r["patience"])
        if override:  # tests and smoke only; changes the config hash
            s = cls(**{**asdict(s), **override})
        return s

    def is_eval(self, step: int) -> bool:
        return step == 0 or step in self.early_evals or step % self.eval_every == 0 or step == self.step_cap

    def counts_for_patience(self, step: int) -> bool:
        return step > 0 and (step % self.eval_every == 0 or step == self.step_cap)

    def eval_steps(self) -> list[int]:
        return [s for s in range(self.step_cap + 1) if self.is_eval(s)]


@functools.lru_cache(maxsize=1)
def lr_table() -> dict:
    out: dict = {}
    for f in LR_GRID_FILES:
        if f.exists():
            for model, d in (yaml.safe_load(f.read_text()) or {}).items():
                if not model.startswith("_"):
                    out.setdefault(model, {}).update(d)
    return out


def lr_centre(model: str, method: str) -> float:
    try:
        return float(lr_table()[model][method]["centre"])
    except KeyError as e:
        raise KeyError(f"no LR centre for {model}/{method} in {[str(f) for f in LR_GRID_FILES]}") from e


def lr_for(model: str, method: str, lr_mult: str) -> float:
    return lr_centre(model, method) * sk.LABEL_TO_MULT[lr_mult]


def forced_fp32(model: str, method: str) -> bool:
    return method in FP32_ALWAYS.get(model, ()) or (model, method) in FP32_METHODS


def cell_precision(model: str, method: str) -> str:
    """Precision a scheduler should give a fresh cell (before any §4.3 fallback)."""
    return "fp32" if forced_fp32(model, method) else "bf16"


@functools.lru_cache(maxsize=1)
def _microbatch_table() -> dict:
    return (yaml.safe_load(MICROBATCH_FILE.read_text()) or {}) if MICROBATCH_FILE.exists() else {}


def micro_batch(model: str, method: str, C: int) -> int:
    """Training micro-batch (M10: 32 everywhere, i.e. no accumulation). Fixed; never adapted on OOM."""
    mb = int(_microbatch_table().get("train", rs.BATCH_SIZE))
    if rs.BATCH_SIZE % mb:
        raise ValueError(f"micro-batch {mb} does not divide the batch {rs.BATCH_SIZE}")
    return mb


def eval_batch(model: str, C: int) -> int:
    """Evaluation (validation / forecast) batch per (model, C) (M10): frozen in config from infra's OOM
    probe at C 2048 / H 60 on the model's cluster; FlowState 32. ``eval.<model>`` is either one int
    (all C) or {C: int, default: int}; missing models use ``eval.default``."""
    e = _microbatch_table().get("eval", {}) or {}
    v = e.get(model, e.get("default", 128))
    if isinstance(v, dict):
        v = v.get(int(C), v.get(str(C), v.get("default", e.get("default", 128))))
    return int(v)
