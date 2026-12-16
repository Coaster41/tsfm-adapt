"""Selection on validation tables only (spec §5.4) and the §4.3 failure rules that act across runs.

Inputs are plain validation rows, never run records or forecasts: the functions cannot see a test
quantity because they are never given one (``VAL_FIELDS`` is everything they read).

* LR: lowest ft_effect validation loss among the non-diverged seed-0 runs; ties -> lower LR.
* Method (potential): lowest mean ft_effect validation loss over seeds 1-2 at each method's selected
  LR; ties -> lower LR, then head < LoRA < full.
* Replacements: if the selected LR diverges at seed 1 or 2, replacement seeds (3, then 4; at most 2)
  until two non-diverged non-zero seeds exist or the replacements are used up.
* Failed (model, method) pair: every LR diverged on >= 50% of the datasets it ran on.
"""

from __future__ import annotations

import math

from tsfm_adapt.contracts import seeding as sk
from tsfm_adapt.contracts.runspec import REPLACEMENT_SEEDS

VAL_FIELDS = ("lr_mult", "diverged", "ft_effect_val_loss")
METHOD_ORDER = {"head": 0, "lora": 1, "full": 2}


def val_row(record: dict) -> dict:
    """Project a run record onto the selection inputs (the only fields selection may see)."""
    v = record.get("ft_effect_val_loss")
    return {"lr_mult": record["spec"]["lr_mult"], "diverged": record["status"] == "diverged",
            "ft_effect_val_loss": float(v) if v is not None else math.nan}


def _ok(r: dict) -> bool:
    return not r["diverged"] and math.isfinite(r["ft_effect_val_loss"])


def select_lr(rows: list[dict]) -> str | None:
    """rows: one per seed-0 sweep run, keys VAL_FIELDS. Returns the LR label, or None if all diverged."""
    ok = [r for r in rows if _ok(r)]
    if not ok:
        return None
    return min(ok, key=lambda r: (r["ft_effect_val_loss"], sk.LABEL_TO_MULT[r["lr_mult"]]))["lr_mult"]


def select_method(per_method: dict[str, dict]) -> str | None:
    """per_method: {method: {"lr_mult": selected label, "seed_val_losses": [seeds 1-2 ft_effect val]}}."""
    cand = []
    for m, d in per_method.items():
        v = [x for x in d.get("seed_val_losses", []) if x is not None and math.isfinite(x)]
        if d.get("lr_mult") and v:
            cand.append((sum(v) / len(v), sk.LABEL_TO_MULT[d["lr_mult"]], METHOD_ORDER[m], m))
    return min(cand)[3] if cand else None


def replacements_needed(seed_rows: list[dict]) -> int:
    """Number of replacement seeds to start now, given the selected-LR rows of seeds 1.. (in order)."""
    good = sum(_ok(r) for r in seed_rows)
    used = max(0, len(seed_rows) - 2)
    return max(0, min(2 - good, len(REPLACEMENT_SEEDS) - used))


def failed_pairs(cells: list[dict], threshold: float = 0.5) -> set[tuple[str, str]]:
    """cells: {model, method, dataset, all_lrs_diverged}; a (model, method) fails if every LR diverged
    on >= threshold of its datasets (a dataset counts as all-diverged if any of its cells was)."""
    by: dict = {}
    for c in cells:
        d = by.setdefault((c["model"], c["method"]), {})
        d[c["dataset"]] = d.get(c["dataset"], False) or bool(c["all_lrs_diverged"])
    return {k for k, d in by.items() if d and sum(d.values()) / len(d) >= threshold}
