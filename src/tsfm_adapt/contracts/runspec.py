"""Run spec, cell spec, run IDs and the M1 protocol rows (docs/CONTRACTS.md §3).

A **run** is one training (or zero-shot) job with fixed inputs; a **cell** is one
(model, dataset, method, budget, precision) unit executed inside one array task:
seed-0 sweep over the row's LR multipliers -> LR selection from validation tables only ->
seeds 1-2 at the selected LR (-> replacement seeds 3-4 if a selected-LR seed diverges, §4.3).
The cell is the scheduling unit (infra), the run is the output unit (one directory, one DONE).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace

from tsfm_adapt.contracts import seeding as sk

METHODS = ("head", "lora", "full")
ZS = "zs"
PRECISIONS = ("bf16", "fp32")
RUN_ROLES = (
    "sweep",        # seed 0, one per LR multiplier of the protocol row
    "seed",         # seeds 1-2 at the selected LR
    "replacement",  # seeds 3-4 at the selected LR, only if a 'seed' run diverged (§4.3)
    "zs",           # zero-shot forecasts on the test sample, once per (model, dataset, precision)
    "zs_l1",        # L1 zero-shot forecasts on the union of the seeds' draw windows (§5.5, 9 levels)
    "smoke", "bridge", "lrrange",  # gates; never mixed into grid results
)
VARIANTS = ("main", "pooled", "generic", "transplant")  # Part 2 variants may extend this (lead approves)

# Amendment M1 + spec §5.2/§5.3: keyed on the NOMINAL budget. Train's F1 imports this; do not copy it.
PROTOCOL_ROWS: dict[int, dict] = {
    64: {"lr_mults": ("m0.0625", "m0.25", "m1", "m4"), "step_cap": 2000, "eval_every": 25,
         "early_evals": (2, 5, 10, 15, 20), "patience": 6, "runs_per_cell": 6},
    512: {"lr_mults": ("m0.0625", "m0.25", "m1", "m4"), "step_cap": 2000, "eval_every": 25,
          "early_evals": (5, 10, 15, 20), "patience": 6, "runs_per_cell": 6},
    4096: {"lr_mults": ("m0.25", "m1", "m4"), "step_cap": 2000, "eval_every": 25,
           "early_evals": (), "patience": 6, "runs_per_cell": 5},
    32768: {"lr_mults": ("m0.25", "m1", "m4"), "step_cap": 5000, "eval_every": 25,
            "early_evals": (), "patience": 6, "runs_per_cell": 5},
}
MAIN_SEEDS = (0, 1, 2)
REPLACEMENT_SEEDS = (3, 4)
BATCH_SIZE = 32

_TOKEN = re.compile(r"^[A-Za-z0-9.\-]+(?:_[A-Za-z0-9.\-]+)*$")  # no '__', '/', '|' or spaces


def _tok(x: str, what: str) -> str:
    if not _TOKEN.match(str(x)):
        raise ValueError(f"{what} {x!r} is not a valid ID token")
    return str(x)


@dataclass(frozen=True)
class RunSpec:
    model: str        # roster ID, e.g. 'chronos2-28m'
    dataset: str      # dataset_id from data/datasets.csv
    method: str       # head | lora | full | zs
    budget: int       # nominal budget; 0 for zs
    lr_mult: str      # label 'm0.25' ...; 'na' for zs
    seed: int         # 0..4; 0 for zs
    role: str
    precision: str = "bf16"
    variant: str = "main"
    extra: dict = field(default_factory=dict, compare=False, hash=False)  # variant-specific (e.g. donor list)

    def __post_init__(self):
        _tok(self.model, "model"), _tok(self.dataset, "dataset")
        if self.role not in RUN_ROLES:
            raise ValueError(f"role {self.role!r}")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision {self.precision!r}")
        if self.variant not in VARIANTS:
            raise ValueError(f"variant {self.variant!r}")
        if self.method == ZS:
            if (self.budget, self.lr_mult, self.seed) != (0, "na", 0) or self.role not in ("zs", "zs_l1", "smoke"):
                raise ValueError("zs runs have budget 0, lr_mult 'na', seed 0, role zs|zs_l1|smoke")
        else:
            if self.method not in METHODS:
                raise ValueError(f"method {self.method!r}")
            if self.budget not in PROTOCOL_ROWS and self.role not in ("smoke", "lrrange"):
                raise ValueError(f"budget {self.budget}")
            if self.lr_mult not in sk.LABEL_TO_MULT:
                raise ValueError(f"lr_mult {self.lr_mult!r}")
            if self.seed not in MAIN_SEEDS + REPLACEMENT_SEEDS:
                raise ValueError(f"seed {self.seed}")

    @property
    def run_id(self) -> str:
        if self.method == ZS:
            rid = f"{self.model}__{self.dataset}__{self.role}__{self.precision}"
        else:
            rid = (f"{self.model}__{self.dataset}__{self.method}__b{self.budget}__{self.lr_mult}"
                   f"__s{self.seed}__{self.precision}")
            if self.role in ("smoke", "bridge", "lrrange"):
                rid += f"__{self.role}"
        return rid if self.variant == "main" else f"{rid}__{self.variant}"

    @property
    def cell_id(self) -> str | None:
        if self.method == ZS:
            return None
        c = f"{self.model}__{self.dataset}__{self.method}__b{self.budget}__{self.precision}"
        return c if self.variant == "main" else f"{c}__{self.variant}"

    def seeding_keys(self) -> dict[str, str]:
        """Every spec §1.2 key this run may use. ZS runs only carry the dataset-level keys."""
        d = self.dataset
        keys = {"valsub": sk.key_valsub(d), "testsub": sk.key_testsub(d), "unseen": sk.key_unseen(d)}
        if self.method == ZS:
            return keys
        a = (self.model, d, self.method, self.budget, self.lr_mult, self.seed)
        keys.update({
            "budget_draw": sk.key_budget_draw(d, self.seed),
            "train": sk.key_train(*a),
            "init": sk.key_init(*a),
            "setest": sk.key_setest(self.model, d, self.method, self.budget),
            "recal": sk.key_recal(self.model, d, self.seed),
        })
        return keys

    def seeds(self) -> dict[str, int]:
        return {k: sk.seed_from_key(v) for k, v in self.seeding_keys().items()}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["run_id"] = self.run_id
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RunSpec":
        r = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        if "run_id" in d and d["run_id"] != r.run_id:
            raise ValueError(f"run_id mismatch: {d['run_id']} != {r.run_id}")
        return r


@dataclass(frozen=True)
class CellSpec:
    model: str
    dataset: str
    method: str
    budget: int
    precision: str = "bf16"
    variant: str = "main"

    def __post_init__(self):
        if self.method not in METHODS or self.budget not in PROTOCOL_ROWS:
            raise ValueError(f"bad cell {self}")

    @property
    def cell_id(self) -> str:
        return self.sweep_runs()[0].cell_id

    @property
    def row(self) -> dict:
        return PROTOCOL_ROWS[self.budget]

    def _run(self, lr: str, seed: int, role: str) -> RunSpec:
        return RunSpec(self.model, self.dataset, self.method, self.budget, lr, seed, role, self.precision, self.variant)

    def sweep_runs(self) -> list[RunSpec]:
        return [self._run(lr, 0, "sweep") for lr in self.row["lr_mults"]]

    def seed_runs(self, selected_lr: str) -> list[RunSpec]:
        if selected_lr not in self.row["lr_mults"]:
            raise ValueError(f"{selected_lr} not in the {self.budget} grid")
        return [self._run(selected_lr, s, "seed") for s in MAIN_SEEDS[1:]]

    def replacement_runs(self, selected_lr: str, n: int) -> list[RunSpec]:
        return [self._run(selected_lr, s, "replacement") for s in REPLACEMENT_SEEDS[:n]]

    def as_fp32(self) -> "CellSpec":
        """§4.3 model-wide rule: if any seed-0 run fell back to fp32, the whole cell reruns in fp32."""
        return replace(self, precision="fp32")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cell_id"] = self.cell_id
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CellSpec":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def zs_run(model: str, dataset: str, precision: str = "bf16", role: str = "zs") -> RunSpec:
    return RunSpec(model, dataset, ZS, 0, "na", 0, role, precision)


def worst_case_steps(cell: CellSpec, replacements: int = 0) -> int:
    """Upper bound on optimizer steps of a cell (sizing input for infra's bundles; §5.7 / M7)."""
    r = cell.row
    return r["step_cap"] * (len(r["lr_mults"]) + len(MAIN_SEEDS) - 1 + replacements)
