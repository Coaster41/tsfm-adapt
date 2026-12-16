# Workstreams: worktrees and file ownership (2026-12-16)

From `work-split.md`. Each worktree edits **only** the files it owns. Anything under "lead" (contracts,
docs, shared configs) changes only through the lead session: ask it, don't edit. The lead merges
the branches into `main`. Nobody pushes without Coen.

| Worktree | Branch | Path | Owns (may edit) |
|---|---|---|---|
| lead | `main` | `/srv/disk00/ctadler/tsfm-adapt` | `src/tsfm_adapt/contracts/`, `src/tsfm_adapt/settings.py`, `configs/cluster/`, `docs/`, `tests/test_contracts.py`, `pyproject.toml`, `README.md`, `.gitignore` |
| data | `data` | `/srv/disk00/ctadler/tsfm-adapt-wt/data` | `src/tsfm_adapt/data/`, `scripts/data/`, `data/` (frozen tables, datasets.csv, refcorpus, contamination), `tests/test_data_*.py`; NAS `data/` |
| train | `train` | `/srv/disk00/ctadler/tsfm-adapt-wt/train` | `src/tsfm_adapt/finetune/`, `src/tsfm_adapt/models/`, `src/tsfm_adapt/protocol/`, `src/tsfm_adapt/metrics/`, `configs/roster.yaml`, `configs/protocol*.yaml`, `tests/test_{finetune,teacher_forcing,diag4096,windows}.py`, `tests/test_train_*.py` |
| infra | `infra` | `/srv/disk00/ctadler/tsfm-adapt-wt/infra` | `scripts/slurm/`, `src/tsfm_adapt/runner/`, `src/tsfm_adapt/monitor/`, `container/`, `tests/test_{runner,monitor}_*.py`; NAS `envs/`, `jobs/`, `hf_cache/`, `status/`, `releases/` |

Legacy code nobody owns yet (`src/tsfm_adapt/timing/`, old `scripts/*.py` and `*.sbatch`, old `configs/*.yaml`): read-only; ask the lead before changing it.

## Rules (all sessions)
- **Run Python from your worktree with `PYTHONPATH=src`** (e.g. `PYTHONPATH=src $TSFM_PYTHON -m pytest`). The shared venv's editable install points at `main`'s `src/`; without it you import the lead's copy.
- Interfaces between worktrees are `docs/CONTRACTS.md` + `src/tsfm_adapt/contracts/` only. Import, never copy. To change a contract, message the lead with what you need and why; the lead changes code, doc and tests together and tells the other worktrees to rebase.
- Paths only via `tsfm_adapt.settings` (no literal `/srv`, `/scratch` or `/extra` paths in `src/`; a test enforces it).
- Never read or print test metrics. QA uses validation and status fields only (§9.4, `contracts.status.STATUS_WHITELIST`).
- GPUs on markov-2: at most 4 on `datalab.p` across **all** sessions together; `low.p` (preemptible) is unlimited. Prefer CPU unit tests.
- Local disks (`/srv/disk00`, `/scratch`): keep the footprint small; large files go to the NAS. Delete only inside your own scratch dirs.
- Commit on your own branch freely; no push, no merge into `main` (the lead merges).
- Dates: stage-1 freeze 12-18, launch 12-19.

## Hand-offs between worktrees
| Producer → consumer | What | Where |
|---|---|---|
| data → train | frozen tables + loader | `FrozenDataset` (§2); a toy fixture is in `tests/test_contracts.py::_toy_frozen` until real tables exist |
| train → infra | `execute_cell(CellSpec)` entry point, per-step heartbeat hook, run outputs | §3–§5 |
| infra → train | bundle manifest → list of `CellSpec`, env (`release`, `image_hash`, slurm ids) | §3, §5 |
| everyone → monitor (infra/lead) | heartbeats, job events, DONE, records | §4–§5 |
