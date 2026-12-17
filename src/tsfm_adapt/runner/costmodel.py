"""Cost model for bundling (D1/D2) and the A7 cost table: GPU-seconds per cell, worst case and expected.

Inputs (all A5000; Denali is scaled by ``CLUSTER_SPEED`` until C5 measures the Pro 6000):
* training s/step: p90 over pilot + diag4096 runs (ctx 512, batch 32, bf16; FlowState fp32), inventory §6.1;
  ctx-2048 factor from Phase A (2048 / 512, LoRA/full), floored at 1;
* expected steps per run: inventory §6.2 (accepted rules, LR-stage mean, per model and budget);
* inference s/window per (model, C, H): measured on markov-2 (``tables/inference_a5000.jsonl``,
  scripts/slurm/measure_inference.py), linear in H between the measured H = 12 and 60;
* per dataset: H, C, n_valsub, n_test_windows_sampled (M3 sample), n_pool_windows from data/datasets.csv.

A cell = ZS (once per (model, dataset) per task) + seed-0 sweep + seeds 1-2 (spec §5, M1). Per run:
  steps x s/step  +  evals x n_valsub x s/window  +  forecasts (ft_effect + deployed) x n_test x s/window
  + RUN_OVERHEAD_S.  Worst case: every run hits its step cap, evaluates at every slot, writes both forecasts.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from tsfm_adapt.contracts.runspec import MAIN_SEEDS, PROTOCOL_ROWS, CellSpec

TABLES = Path(__file__).resolve().parent / "tables"

# inventory §6.1, p90 s/step (pilot + diag4096 Arm A, ctx 512), A5000; (head, lora, full)
STEP_S_P90 = {
    "chronos2-28m": (0.018, 0.054, 0.040), "chronos2-120m": (0.030, 0.105, 0.084),
    "chronos3-25m": (0.049, 0.125, 0.115), "chronos3-46m": (0.070, 0.188, 0.171),
    "chronos3-156m": (0.190, 0.533, 0.502), "toto2-4m": (0.025, 0.044, 0.043),
    "toto2-22m": (0.032, 0.063, 0.060), "toto2-313m": (0.099, 0.197, 0.216),
    "timestral-5m": (0.045, 0.127, 0.087), "timestral-28m": (0.049, 0.160, 0.111),
    "timestral-123m": (0.070, 0.272, 0.181), "timestral-209m": (0.078, 0.295, 0.228),
    "flowstate-r1.1": (0.226, 0.397, 0.469), "moirai2-11m": (0.017, 0.051, 0.041),
    "kairos-23m": (0.091, 0.194, 0.200), "tirex2-83m": (0.218, 0.724, 0.773),
    "timesfm25-200m": (0.047, 0.125, 0.129), "timesfm3-331m": (0.119, 0.246, 0.290),
}
STEP_S_P90["chronos2-synth"] = STEP_S_P90["chronos2-120m"]  # same architecture; not measured
# Phase A ctx 2048 / ctx 512 (max of LoRA, full where measured), floored at 1; unmeasured -> DEFAULT_CTX_FACTOR
CTX2048_FACTOR = {
    "chronos2-28m": 1.11, "chronos2-120m": 1.92, "chronos2-synth": 1.92, "chronos3-25m": 1.0, "chronos3-46m": 1.07,
    "chronos3-156m": 1.09, "toto2-4m": 1.13, "toto2-22m": 1.02, "toto2-313m": 1.12, "timestral-5m": 1.36,
    "timestral-28m": 1.31, "timestral-123m": 1.21, "timestral-209m": 1.53, "tirex2-83m": 2.34,
    "timesfm25-200m": 8.2, "timesfm3-331m": 4.31, "moirai2-11m": 60.0,
}
DEFAULT_CTX_FACTOR = 2.0  # FlowState, Kairos: no ctx-2048 measurement
# Phase A has moirai2/timesfm25 head at ctx 2048 only (0.912 / 0.402 s vs 0.015 / 0.049): the factor above is
# the head ratio, a gross over-estimate for LoRA/full; capped below at the model level.
CTX_FACTOR_CAP = {"moirai2-11m": 4.0, "timesfm25-200m": 4.0}
FP32_FACTOR = 2.0  # bf16 -> fp32 cells (FlowState is fp32 already)

# inventory §6.2: expected steps per run (head, lora, full) at 64 / 512 / 4096 / 32768
EXPECTED_STEPS = {
    "chronos2-28m": ((240, 240, 240), (242, 287, 337), (1033, 1292, 1129), (933, 1237, 2621)),
    "chronos2-120m": ((240, 240, 240), (240, 283, 245), (850, 1192, 829), (835, 1094, 1917)),
    "chronos3-25m": ((268, 240, 240), (473, 301, 306), (1275, 1175, 838), (1414, 1278, 2187)),
    "chronos3-46m": ((240, 240, 240), (351, 240, 253), (1021, 858, 646), (996, 801, 1493)),
    "chronos3-156m": ((240, 240, 240), (294, 240, 240), (1029, 796, 479), (1380, 718, 1108)),
    "toto2-4m": ((255, 240, 240), (334, 363, 406), (1104, 1038, 1262), (1275, 1357, 4490)),
    "toto2-22m": ((287, 240, 289), (447, 356, 545), (1296, 1038, 1279), (1327, 1158, 4182)),
    "toto2-313m": ((245, 245, 240), (450, 308, 280), (925, 592, 608), (966, 534, 1407)),
    "timestral-5m": ((284, 240, 240), (345, 357, 308), (1212, 1058, 667), (1380, 1098, 1542)),
    "timestral-28m": ((240, 240, 240), (251, 281, 272), (1217, 838, 529), (1617, 760, 1224)),
    "timestral-123m": ((240, 240, 240), (299, 275, 294), (1083, 638, 333), (1553, 575, 771)),
    "timestral-209m": ((240, 240, 240), (240, 257, 240), (1238, 550, 308), (1530, 496, 713)),
    "flowstate-r1.1": ((283, 285, 516), (335, 338, 419), (1350, 1271, 812), (1775, 1463, 1879)),
    "moirai2-11m": ((386, 266, 246), (515, 310, 275), (1417, 1029, 679), (1797, 1090, 1571)),
    "kairos-23m": ((285, 273, 240), (495, 436, 365), (967, 1525, 1204), (933, 1786, 3546)),
    "tirex2-83m": ((316, 245, 240), (430, 275, 272), (1350, 821, 517), (1380, 741, 1195)),
    "timesfm25-200m": ((242, 245, 240), (328, 259, 270), (1112, 688, 371), (1301, 620, 858)),
    "timesfm3-331m": ((240, 240, 240), (242, 279, 240), (1054, 804, 538), (951, 726, 1243)),
}
EXPECTED_STEPS["chronos2-synth"] = EXPECTED_STEPS["chronos2-120m"]
METHOD_IX = {"head": 0, "lora": 1, "full": 2}
BUDGET_IX = {64: 0, 512: 1, 4096: 2, 32768: 3}

CLUSTER_SPEED = {"markov2": 1.0, "denali": 1.0}  # A5000 = 1; Denali placeholder until C5 (Pro 6000 timing)
# Measured per-cluster tables (Denali gates, STEP 2 = runner/denali_report.py) replace the A5000 numbers and
# CLUSTER_SPEED for the models they cover:
#   tables/step_<cluster>.json        {model: {"<method>|<C>|<precision>": s_per_step_p90}} (100 real steps,
#                                      p90 of per-step times x STEP_P90_MARGIN applied by the writer)
#   tables/inference_<cluster>.jsonl  same rows as inference_a5000.jsonl (model, C, H, s_per_window)
# $TSFM_COST_TABLES overrides the directory (tests, provisional reports).


def _tables_dir() -> Path:
    import os
    return Path(os.environ.get("TSFM_COST_TABLES") or TABLES)


@lru_cache(maxsize=8)
def _step_table(cluster: str, d: str) -> dict:
    p = Path(d) / f"step_{cluster}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def measured_step_s(model: str, method: str, C: int, precision: str, cluster: str) -> float | None:
    t = _step_table(cluster, str(_tables_dir())).get(model) or {}
    c = 2048 if C > 512 else 512
    v = t.get(f"{method}|{c}|{precision}")
    if v is None and precision == "fp32" and model != "flowstate-r1.1":
        b = t.get(f"{method}|{c}|bf16")
        v = None if b is None else b * FP32_FACTOR
    return v


def cluster_inference_table(cluster: str) -> dict | None:
    p = _tables_dir() / f"inference_{cluster}.jsonl"
    return inference_table(str(p)) if p.exists() else None


def speed(cluster: str, model: str) -> float:
    """Divisor for A5000 seconds: 1 when the cluster's measured tables cover the model."""
    return 1.0 if _step_table(cluster, str(_tables_dir())).get(model) else CLUSTER_SPEED[cluster]
RUN_OVERHEAD_S = 45.0     # model load, dataset slice, writes (per run)
TASK_OVERHEAD_S = 300.0   # node staging (image + models + data) and start-up, per array task
DEFAULT_S_PER_WINDOW = 0.004
L1_LEVELS_FACTOR = 1.0    # zs_l1 forecasts: same forward, fewer stored levels


@dataclass(frozen=True)
class DatasetInfo:
    dataset_id: str
    role: str
    H: int
    C: int
    n_valsub: int
    n_test: int            # M3 test-entity sample
    n_pool: int
    budgets: tuple[int, ...]

    @property
    def n_l1(self) -> int:
        """L1 ZS rows (M10): union of the seeds 0-2 draws at the dataset's largest run budget (<= pool)."""
        b = max(self.budgets) if self.budgets else 32768
        return min(self.n_pool, len(MAIN_SEEDS) * min(b, self.n_pool))


def load_datasets(path: Path) -> dict[str, DatasetInfo]:
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            def i(k, d=0):
                v = r.get(k, "")
                return int(float(v)) if v not in ("", "None", "nan") else d
            out[r["dataset_id"]] = DatasetInfo(
                r["dataset_id"], r["role"], i("H", 48), i("C", 2048), i("n_valsub", 512),
                i("n_test_windows_sampled", i("n_test_windows", 10000)), i("n_pool_windows", 10**6),
                tuple(int(b) for b in str(r.get("budgets_run", "")).split(";") if b))
    return out


@lru_cache(maxsize=4)
def inference_table(path: str | None = None) -> dict:
    """{(model, C, H): s_per_window} from the measured JSONL (rows with errors skipped)."""
    p = Path(path) if path else TABLES / "inference_a5000.jsonl"
    t = {}
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if "s_per_window" in r:
                t[(r["model"], r["C"], r["H"])] = r["s_per_window"]
    return t


def s_per_window(model: str, C: int, H: int, table: dict | None = None) -> float:
    t = inference_table() if table is None else table
    c = 2048 if C > 512 else 512
    lo, hi = t.get((model, c, 12)), t.get((model, c, 60))
    if lo is None and hi is None:
        return DEFAULT_S_PER_WINDOW * (2 if c == 2048 else 1)
    if lo is None or hi is None:  # one point failed (e.g. FlowState C=2048 H=60 OOM at batch 128 on 24 GB)
        return lo if hi is None else hi
    return max(lo + (hi - lo) * (H - 12) / 48, min(lo, hi))


def step_s(model: str, method: str, C: int, precision: str = "bf16", cluster: str | None = None) -> float:
    """A5000 p90 s/step, or the cluster's measured value (already in that cluster's seconds) if present."""
    if cluster is not None:
        m = measured_step_s(model, method, C, precision, cluster)
        if m is not None:
            return m
    s = STEP_S_P90[model][METHOD_IX[method]]
    if C > 512:
        s *= min(max(CTX2048_FACTOR.get(model, DEFAULT_CTX_FACTOR), 1.0), CTX_FACTOR_CAP.get(model, 1e9))
    if precision == "fp32" and model != "flowstate-r1.1":
        s *= FP32_FACTOR
    return s


def zs_seconds(model: str, ds: DatasetInfo, cluster: str = "markov2") -> float:
    """ZS once per (model, dataset): step-0 validation + test-sample forecasts + L1 forecasts on the draws union."""
    w = _window_s(model, ds, cluster)
    return (ds.n_valsub + ds.n_test + ds.n_l1 * L1_LEVELS_FACTOR) * w + 2 * RUN_OVERHEAD_S


def _window_s(model: str, ds: DatasetInfo, cluster: str) -> float:
    """s/window in the cluster's seconds (measured table if it has the model, else A5000 / CLUSTER_SPEED)."""
    t = cluster_inference_table(cluster)
    if t and any(k[0] == model for k in t):
        return s_per_window(model, ds.C, ds.H, t)
    return s_per_window(model, ds.C, ds.H) / CLUSTER_SPEED[cluster]


def run_seconds(model: str, method: str, budget: int, ds: DatasetInfo, *, worst: bool, precision: str = "bf16",
                cluster: str = "markov2", steps: int | None = None) -> float:
    row = PROTOCOL_ROWS[budget]
    if steps is None:
        steps = row["step_cap"] if worst else EXPECTED_STEPS[model][BUDGET_IX[budget]][METHOD_IX[method]]
    evals = 1 + math.ceil(steps / row["eval_every"]) + len([e for e in row["early_evals"] if e <= steps])
    w = _window_s(model, ds, cluster)
    n_fc = 2 if worst else 1.3  # ft_effect (+ deployed when it differs)
    st = step_s(model, method, ds.C, precision, cluster)
    if measured_step_s(model, method, ds.C, precision, cluster) is None:
        st /= CLUSTER_SPEED[cluster]
    t = steps * st + evals * ds.n_valsub * w + n_fc * ds.n_test * w
    return t + RUN_OVERHEAD_S


def cell_seconds(cell: CellSpec, ds: DatasetInfo, *, worst: bool, cluster: str = "markov2",
                 include_zs: bool = True) -> float:
    n_runs = PROTOCOL_ROWS[cell.budget]["runs_per_cell"]
    t = n_runs * run_seconds(cell.model, cell.method, cell.budget, ds, worst=worst, precision=cell.precision,
                             cluster=cluster)
    return t + (zs_seconds(cell.model, ds, cluster) if include_zs else 0.0)
