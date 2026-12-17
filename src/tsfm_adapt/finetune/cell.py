"""Cell executor (M7): ZS -> seed-0 sweep -> LR selection (validation only) -> seeds 1-2 -> replacements.

``execute_cell(cell, ctx)`` is train's entry point for infra's array runner. It runs every run of one
``CellSpec`` that has no current DONE, in order, inside the calling job, and returns a ``CellResult``
whose ``runs`` map is the ``runs`` field of the job's end event (``contracts.status.RUN_OUTCOMES``).

§4.3 rules handled here:
* a non-finite loss/grad restarts that run once in fp32 (``run.execute_run``); its record says
  ``fp32_fallback`` and it is published under its own (bf16) run ID;
* if any **seed-0** run of a bf16 cell fell back, the whole (model, method, dataset) must be fp32: the
  cell stops (seeds 1-2 in bf16 would be discarded) and ``CellResult.fp32_followup`` lists
  ``CellSpec.as_fp32()`` for every budget of that triple. Infra resubmits those (no in-job coupling
  across cells); the fp32 cells redo their ZS at fp32;
* a diverged LR is excluded from selection; all LRs diverged -> ``status='all_diverged'`` (input to
  ``selection.failed_pairs``);
* selected LR diverged at seed 1/2 -> replacement seeds 3, 4 (at most 2).
* M10 fp32 supersession: before returning ``fp32_followup`` the executor writes the triple's marker
  (``sidecar.mark_fp32``); analysis then uses the fp32 cells and treats every bf16 run of the triple
  as superseded (already-finished bf16 budgets are rerun by infra's resubmission).
* M10 ΔW/adapters: runs stage their files on node-local disk; after selection the selected LR's
  seed-0 files and seeds 1-2 (+ replacements) are published to the NAS areas (``run.publish_sidecars``),
  every other staged file is discarded.
A failed run (OOM, exception, attempts exhausted) leaves the cell ``incomplete``; a resubmission
resumes it (finished runs are skipped by their DONE).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tsfm_adapt.contracts import sidecar as sc
from tsfm_adapt.contracts.runspec import CellSpec, zs_run
from tsfm_adapt.finetune import protocol as P
from tsfm_adapt.finetune import selection as S
from tsfm_adapt.finetune.run import ExecContext, RunOutcome, execute_run, open_dataset, publish_sidecars

CELL_STATUSES = ("complete", "incomplete", "fp32_fallback", "all_diverged")


@dataclass
class CellResult:
    cell_id: str
    cell: dict = field(default_factory=dict)          # the CellSpec actually run (after a forced-fp32 upgrade)
    status: str = "incomplete"
    selected_lr: str | None = None
    runs: dict = field(default_factory=dict)          # run_id -> RUN_OUTCOMES
    errors: dict = field(default_factory=dict)        # run_id -> error text (failed runs)
    replacements: int = 0
    fp32_followup: list = field(default_factory=list)  # CellSpec.to_dict() for infra
    sidecars: dict = field(default_factory=dict)       # run_id -> {area: publish result} (M10)
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _do(spec, ctx: ExecContext, res: CellResult) -> RunOutcome:
    o = execute_run(spec, ctx)
    res.runs[spec.run_id] = o.outcome
    if o.error:
        res.errors[spec.run_id] = o.error
    hb = ctx.heartbeat
    hb.beat(force=True, phase="select" if o.record else "idle", runs_done=hb.fields.get("runs_done", 0) + 1)
    return o


def _publish(spec, ctx: ExecContext, res: CellResult, lr: str) -> None:
    """Publish a selected-LR run's staged ΔW/adapter (diverged runs: staged files dropped)."""
    r = publish_sidecars(spec, ctx, lr)
    if r:
        res.sidecars[spec.run_id] = r
        bad = {a: v for a, v in r.items() if v in ("duplicate_mismatch", "rerun_mismatch", "no_done")}
        if bad:
            res.notes.append(f"{spec.run_id}: sidecar {bad}")


def _usable(o: RunOutcome) -> bool:
    return o.record is not None and o.outcome in ("done", "skipped_done", "diverged", "fp32_fallback")


def execute_cell(cell: CellSpec, ctx: ExecContext) -> CellResult:
    if cell.precision == "bf16" and P.forced_fp32(cell.model, cell.method):
        cell = cell.as_fp32()
        note = f"{cell.model}/{cell.method} trains in fp32 (§5.2): cell run as {cell.cell_id}"
    else:
        note = None
    res = CellResult(cell.cell_id, cell.to_dict())
    if note:
        res.notes.append(note)
    fd = open_dataset(ctx, cell.dataset)
    if cell.budget not in fd.budgets:
        res.notes.append(f"budget {cell.budget} not in budgets_run {fd.budgets} of {cell.dataset}")
        res.status = "complete"
        return res
    ctx.heartbeat.beat(phase="zs", cell_id=cell.cell_id)

    # zero-shot at the cell's precision, and the L1 ZS forecasts at the model's native precision
    _do(zs_run(cell.model, cell.dataset, cell.precision), ctx, res)
    _do(zs_run(cell.model, cell.dataset, P.cell_precision(cell.model, "zs"), role="zs_l1"), ctx, res)

    # seed-0 sweep
    sweep = [_do(s, ctx, res) for s in cell.sweep_runs()]
    if any(o.record and o.record.get("fp32_fallback") for o in sweep) and cell.precision == "bf16":
        res.status = "fp32_fallback"
        trigger = next(o.run_id for o in sweep if o.record and o.record.get("fp32_fallback"))
        sc.mark_fp32(ctx.results_root, cell.model, cell.dataset, cell.method, trigger, list(fd.budgets))
        for s in cell.sweep_runs():  # superseded bf16 runs: their ΔW/adapters are never published
            sc.discard_staged(ctx.local_root, s)
        res.fp32_followup = [CellSpec(cell.model, cell.dataset, cell.method, b, "fp32", cell.variant).to_dict()
                             for b in fd.budgets]
        res.notes.append("seed-0 fp32 fallback: the (model, method, dataset) reruns in fp32 at every budget")
        return res
    if not all(_usable(o) for o in sweep):
        return res  # incomplete: a resubmission resumes
    lr = S.select_lr([S.val_row(o.record) for o in sweep])
    for s in cell.sweep_runs():  # unselected LRs (and everything if none is selected) are discarded
        if s.lr_mult != lr:
            sc.discard_staged(ctx.local_root, s)
    if lr is None:
        res.status = "all_diverged"
        return res
    res.selected_lr = lr
    seed0 = next(s for s in cell.sweep_runs() if s.lr_mult == lr)
    _publish(seed0, ctx, res, lr)

    # seeds 1-2 at the selected LR, then replacements
    seed_specs = list(cell.seed_runs(lr))
    seeds = [_do(s, ctx, res) for s in seed_specs]
    for s, o in zip(seed_specs, seeds):
        if _usable(o):
            _publish(s, ctx, res, lr)
    if not all(_usable(o) for o in seeds):
        return res
    rows = [S.val_row(o.record) for o in seeds]
    for spec in cell.replacement_runs(lr, 2):
        if S.replacements_needed(rows) == 0:
            break
        o = _do(spec, ctx, res)
        if not _usable(o):
            return res
        _publish(spec, ctx, res, lr)
        rows.append(S.val_row(o.record))
        res.replacements += 1
        seeds.append(o)

    # a run-level fallback at seeds 1-4 makes that run fp32: its g needs the fp32 ZS (§4.3)
    if cell.precision == "bf16" and any(o.record and o.record.get("fp32_fallback") for o in seeds):
        _do(zs_run(cell.model, cell.dataset, "fp32"), ctx, res)
    res.status = "complete"
    return res
