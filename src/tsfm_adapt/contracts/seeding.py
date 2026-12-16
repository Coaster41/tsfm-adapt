"""Spec §1.2 seeding: one SHA-256 rule, one key per purpose (docs/CONTRACTS.md §3.3).

Every random choice in the project takes its seed from :func:`seed_from_key` on one of the keys
built here. Keys are plain strings; their components are the dataset ID from data/datasets.csv,
the roster model ID, the method (head|lora|full), the **nominal** budget as an integer, the
lr_mult **label** (never a grid index) and the integer seed. Python ``hash()`` is never used.
"""

from __future__ import annotations

import hashlib

import numpy as np

LR_MULT_LABELS = {1 / 16: "m0.0625", 1 / 4: "m0.25", 1.0: "m1", 4.0: "m4", 16.0: "m16"}
LABEL_TO_MULT = {v: k for k, v in LR_MULT_LABELS.items()}


def seed_from_key(key: str) -> int:
    """``int(sha256(key)[:16], 16)``: a 64-bit seed."""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)


def seed32(key: str) -> int:
    """For libraries that need a 32-bit seed (torch.manual_seed is fine with 64; numpy legacy is not)."""
    return seed_from_key(key) % 2**32


def rng(key: str) -> np.random.Generator:
    return np.random.default_rng(seed_from_key(key))


def lr_label(mult: float) -> str:
    for m, lab in LR_MULT_LABELS.items():
        if abs(mult - m) < 1e-12:
            return lab
    raise ValueError(f"lr multiplier {mult} has no label")


def _check(*parts: object) -> None:
    for p in parts:
        if "|" in str(p) or str(p) == "":
            raise ValueError(f"key component {p!r} is empty or contains '|'")


# ---- dataset-level keys (data worktree) ---------------------------------------------------------
def key_budget_draw(dataset: str, seed: int) -> str:
    _check(dataset, seed)
    return f"{dataset}|budget|{seed}"


def key_unseen(dataset: str) -> str:
    _check(dataset)
    return f"{dataset}|unseen"


def key_valsub(dataset: str) -> str:
    _check(dataset)
    return f"{dataset}|valsub"


def key_sigval(dataset: str) -> str:
    _check(dataset)
    return f"{dataset}|sigval"


def key_testsub(dataset: str) -> str:  # amendment M3
    _check(dataset)
    return f"{dataset}|testsub"


def key_split(dataset: str) -> str:  # test halves (§3.7)
    _check(dataset)
    return f"{dataset}|split"


def key_shapley(dataset: str) -> str:
    _check(dataset)
    return f"{dataset}|shapley"


def key_arima(dataset: str) -> str:
    _check(dataset)
    return f"{dataset}|arima"


KEY_REFCORPUS = "refcorpus"


# ---- run-level keys (train worktree) ------------------------------------------------------------
def _run(model: str, dataset: str, method: str, budget: int, lr_mult: str, seed: int) -> str:
    _check(model, dataset, method, budget, lr_mult, seed)
    if lr_mult not in LABEL_TO_MULT:
        raise ValueError(f"lr_mult must be a label like 'm0.25', got {lr_mult!r}")
    return f"{model}|{dataset}|{method}|{int(budget)}|{lr_mult}|{int(seed)}"


def key_train(model, dataset, method, budget, lr_mult, seed) -> str:
    return _run(model, dataset, method, budget, lr_mult, seed) + "|train"


def key_init(model, dataset, method, budget, lr_mult, seed) -> str:
    return _run(model, dataset, method, budget, lr_mult, seed) + "|init"


def key_lrrange(model: str, method: str, dataset: str) -> str:
    _check(model, method, dataset)
    return f"{model}|{method}|{dataset}|lrrange"


def key_setest(model: str, dataset: str, method: str, budget: int) -> str:
    _check(model, dataset, method, budget)
    return f"{model}|{dataset}|{method}|{int(budget)}|setest"


def key_recal(model: str, dataset: str, seed: int) -> str:
    _check(model, dataset, seed)
    return f"{model}|{dataset}|{int(seed)}|recal"


def key_randdir(model: str, dataset: str, k: int) -> str:
    _check(model, dataset, k)
    return f"{model}|{dataset}|randdir|{int(k)}"


def key_pooled(model: str, dataset: str) -> str:
    _check(model, dataset)
    return f"{model}|{dataset}|pooled"


def key_generic(model: str) -> str:
    _check(model)
    return f"{model}|generic"


def key_boot(test_id: str) -> str:
    _check(test_id)
    return f"{test_id}|boot"


def key_perm(test_id: str) -> str:
    _check(test_id)
    return f"{test_id}|perm"
