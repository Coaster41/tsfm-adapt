# tsfm-adapt

How much do time-series foundation models gain from fine-tuning over zero-shot, and at what cost? This is the main repo for the ICML 2027 TSFM-adaptability project.

It provides:
- one adapter per model (zero-shot forecast plus the head / LoRA / full FT parameter groups)
- GIFT-Eval data with budgeted stride-1 training windows
- one shared FT loop with early stopping
- metrics: MASE, WQL, PCE
- a timing harness

The first deliverable is the FT-cost benchmark (`docs/TIMING_REPORT.md`) used to size the experiment grid.

## Layout
```
src/tsfm_adapt/
  models/     adapters (moirai, chronos, timesfm, toto, tirex, timestral) + baselines (N-BEATS, AutoARIMA); registry in __init__
  data/       gift.py (GIFT-Eval configs read in place), windows.py (temporal splits, budget sampling)
  finetune/   methods.py (head / lora / full param selection), loop.py (shared FT loop + early stopping)
  metrics/    MASE, WQL, PCE (gift-eval definitions)
  timing/     cli.py (single entrypoint), smoke.py (gates 2-3), micro.py (Phase A), realistic.py (Phase B, AutoARIMA), env.py (GPU/env snapshot)
configs/      smoke.yaml, timing_micro.yaml, timing_ft.yaml, grid_scenarios.yaml
scripts/      timing.sbatch (GPU worker pool), arima.sbatch (CPU), estimate_grid_cost.py (Phase C)
docs/         DECISIONS.md, EXISTING_CODE.md, TIMING_REPORT.md, HANDOFF.md
results/timing/   raw/<phase>/rows/*.parquet (gitignored), summary/ (committed)
```

## Setup (markov-2)
```bash
uv venv -p /usr/bin/python3.12 /scratch/ctadler/venvs/tsfm-adapt
VIRTUAL_ENV=/scratch/ctadler/venvs/tsfm-adapt uv pip install -e ".[baselines,dev]"
# Moirai-2 / MoiraiX come from the local uni2ts checkout (not installed, not modified):
echo /srv/disk00/ctadler/uni2ts/src > /scratch/ctadler/venvs/tsfm-adapt/lib/python3.12/site-packages/zz_uni2ts_local.pth
# uni2ts runtime deps not pulled in by the pins above are already in pyproject (lightning, hydra-core, ...)
```
Data is read in place from `/srv/disk00/ctadler/uni2ts/datasets/giftevaltest` (override with `$GIFT_EVAL`). HF caches live in `HF_HOME=/scratch/ctadler/.cache`. Jobs run with `HF_HUB_OFFLINE=1`, so download new checkpoints first.

The system python3.12 has no headers. Triton (Chronos-3 fused kernels) and inductor need `Python.h`, so `scripts/timing.sbatch` exports `C_INCLUDE_PATH`/`CPLUS_INCLUDE_PATH` pointing at a uv-managed 3.12 include dir.

## Running
Every phase is one command. Workers claim tasks from a lock-file queue under `--out`. Rerunning skips finished tasks; `--reclaim` re-queues tasks a killed job left half-done. `--only SUBSTR` filters tasks; `--list` prints them.
```bash
pytest -q                                                       # unit tests (CPU)
sbatch --array=0-3 scripts/timing.sbatch smoke configs/smoke.yaml        results/timing/raw/smoke
sbatch --array=0-3 scripts/timing.sbatch micro configs/timing_micro.yaml results/timing/raw/phaseA
sbatch --array=0-3 scripts/timing.sbatch ft    configs/timing_ft.yaml    results/timing/raw/phaseB
sbatch             scripts/arima.sbatch          configs/timing_ft.yaml    results/timing/raw/arima
python scripts/estimate_grid_cost.py --timing results/timing --scenarios configs/grid_scenarios.yaml
```
**GPU etiquette.**
- `datalab.p` preempts (requeues) `low.p` jobs. Keep `--array` width at or below the number of free GPUs.
- Jobs are pinned to `markov-2` (datalab-gpu1 has no `/srv/disk00`).

## Results schema
Every row of every phase carries an environment snapshot:

| column | meaning |
|---|---|
| `task_id` | queue task (phase prefix `S/A/B/C`) |
| `host`, `slurm_job_id`, `slurm_array_task_id` | where it ran |
| `gpu_index`, `gpu_uuid`, `gpu_name` | physical GPU (nvidia-smi index) |
| `driver`, `cuda`, `torch`, `python` | versions |
| `num_workers`, `cpu_threads` | dataloader workers, torch CPU threads |
| `gpu_shared`, `gpu_other_procs` | other compute processes seen on the GPU at the start or end of the measurement (`pid:MiB`). If `gpu_shared` is true, don't trust the row's timing |
| `status` | `ok`, `oom`, `max_batch` (Phase A max-batch row), or `error: ...` |

**Phase A** (`raw/phaseA`): one row per model × method × setting × batch size × precision.

| column | meaning |
|---|---|
| `model`, `method`, `setting`, `dataset`, `context_length`, `horizon`, `batch_size`, `bf16` | configuration |
| `trainable_params`, `total_params` | for this method |
| `step_s_median`, `step_s_p10`, `step_s_p90`, `n_timed_steps` | fwd+bwd+clip+AdamW step, `cuda.synchronize`d. At least 10 warmup (fewer only when one step is > 1.2 s, see `n_timed_steps`) |
| `windows_per_s` | `batch_size / step_s_median` |
| `peak_mem_mb` | `torch.cuda.max_memory_allocated` during the timed steps |
| `loss_finite` | bf16/fp32 loss stayed finite (AMP works) |

On `status == max_batch` rows, `batch_size` is the largest power of two (≤ 4096) for which one bf16 step fits in 24 GB. These rows also carry `zs_infer_s_per_window`: no-grad bf16 forecast time per window, at batch min(128, max batch), first method only.

**Phase B** (`raw/phaseB`): one row per model × method × dataset × budget, FT run to early stop.

| column | meaning |
|---|---|
| `dataset`, `term`, `freq`, `context_length`, `horizon` | task |
| `budget_requested`, `budget_effective` | training windows (effective = min(budget, pool)) |
| `n_val_windows`, `n_test_windows` | evaluation sizes (capped) |
| `cfg_*` | full FT config (lr, max_steps, batch_size, eval_every, patience, ...) |
| `steps`, `best_step`, `early_stopped` | steps run, step of best val loss, whether patience triggered |
| `wall_s` | FT wall-clock (first val eval to restored best weights) |
| `compute_s` | sum of synchronized train steps |
| `data_s` | sum of time waiting on the DataLoader (`data_s ≫ 0` means a loading bottleneck) |
| `val_s`, `n_evals` | total validation time and number of evals (including step 0) |
| `data_prep_s`, `model_load_s`, `zs_test_infer_s` | one-off overheads |
| `peak_mem_mb`, `trainable_params`, `total_params` | |
| `zs_val_loss`, `best_val_loss`, `val_history` | val loss at step 0 / best; `step:loss;...` |
| `zs_{mase,wql,pce}`, `ft_{mase,wql,pce}` | test metrics before/after FT, a sanity check on ≤ 1024 test windows |

**AutoARIMA** (`raw/arima`): `fit_predict_s_per_window_{median,mean}` over a seeded subsample of test windows, `wall_s` with `arima_processes` CPU workers, and `zs_*` metrics.

**Smoke** (`raw/smoke`):
- `check == zs`: ZS `mase/wql/pce` next to `pub_*` (gift-eval published, same model) and `snaive_*`.
- `check == ft20`: 20-step loss first/last per method.
