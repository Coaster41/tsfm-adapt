# Contracts between the data, train and infra worktrees (step 0, 2026-12-16; M10 update 12-16, schema 2)

Owner: the lead session (`main`). Code: `src/tsfm_adapt/settings.py`, `src/tsfm_adapt/contracts/`. Tests: `tests/test_contracts.py`.
A change to anything here goes through the lead: edit code + this doc + tests together, and bump
`contracts.SCHEMA_VERSION` when a file format changes (now **2**: M10). Writers set `schema_version` themselves; callers never pass it. Worktrees import these modules; they never copy them.

## 0. Conventions
- IDs: `dataset_id` (from `data/datasets.csv`), roster model ID (spec §1.3), method `head|lora|full|zs`,
  **nominal** budget `64|512|4096|32768` (0 for ZS), LR multiplier **label** `m0.0625|m0.25|m1|m4|m16`.
  ID tokens contain no `__`, `/`, `|` or spaces.
- Windows are always `(series_idx, target_start)`: target = `values[t:t+H]`, context = the C points before t, NaN-padded on the left.
- Hashes: SHA-256 hex. Config hash = SHA-256 of canonical JSON (sorted keys, no whitespace, no NaN) of the fully resolved run config (`contracts.hashing`). Code hash = git SHA of the release the job runs from (`releases/<sha>/`).
- No run output, heartbeat or job record ever contains a test metric (§9.4, §13.5). `outputs.check_record` refuses test-metric-like keys.

## 1. Paths (`settings.py`, `configs/cluster/{markov2,denali}.env`)
`get_settings()` reads `configs/cluster/<cluster>.env`; the cluster is `$TSFM_CLUSTER` or the hostname (`markov*` → markov2, `denali*` → denali). A variable already in the process environment wins. The env files are also shell-sourceable: `set -a; . configs/cluster/$TSFM_CLUSTER.env; set +a`.

| Key | markov2 | denali |
|---|---|---|
| `NAS_ROOT` | `/extra/datalab_scratch0/ctadler/tsfm-adapt` | same |
| `LOCAL_SCRATCH` / `CACHE_ROOT` | `/scratch/ctadler/tsfm-{local,cache}` | `/srv/disk00/$USER/tsfm-{local,cache}` (node-local) |
| `HF_HOME` | `/scratch/ctadler/.cache` (verified identical to `$NAS_ROOT/hf_cache`, C4) | `$NAS_ROOT/hf_cache` |
| `HF_HUB_CACHE` (M10) | `${HF_HOME}` (flat hub layout); `Settings.hf_hub_cache`, exported by `export_env` | same |
| `GIFT_EVAL` | `$NAS_ROOT/data/raw/gift_eval_view` (symlinks with GIFT folder names) | same |
| `GIFT_DATASET_PROPERTIES`, `GIFT_RESULTS` | `$NAS_ROOT/data/raw/gift_eval_{meta,results}` | same |
| `TSFM_DATA` (legacy pilot npz) | `$NAS_ROOT/data/processed/pilot_v5` | same |
| `UNI2TS_SRC`, `KAIROS_SRC`, `TSFM_PYINC`, `TSFM_PYTHON` | local checkouts / venv | inside the image (infra sets) |
| `TSFM_SLURM_*` | `datalab.p` / `low.p`, `markov-2`, max 4 datalab GPUs | `spot.p`, `denali_datalab.a`, `normal`, `--exclude=denali-[11-16]`, 16 CPUs, 150G (M7) |

**NAS layout (A1)**, `settings.get_settings().nas` (`NasLayout`), created on 12-16:
`data/{raw,processed,frozen}/`, `hf_cache/`, `releases/<git-sha>/`, `envs/`, `jobs/<submission>/`, `results/runs/`, `results/sealed/{unseen_dev,holdout}/`, `results/{deltaw,adapters,superseded}/` (M10, §4a), `status/`.
Every hard-coded path from inventory §7.7 now goes through settings (src, legacy sbatch scripts, report scripts); `tests/test_contracts.py::test_no_hardcoded_paths_in_src` guards `src/`. Relative `results/...` paths in historical report scripts are unchanged (they read the repo's own results).

## 2. Raw data and frozen tables (`contracts/tables.py`; written by `data`, read by `train`)
**Raw** (`$NAS_ROOT/data/raw/<dataset_id>/`): untouched source files + `SOURCE.json` (source URL/repo, revision, licence, fetch date, every file's bytes and sha256). A present `SOURCE.json` means the item is complete (written in `.partial-<id>/`, then renamed). Fetcher: `scripts/data/fetch_raw.py`.

**`data/datasets.csv`** (repo, frozen at stage 1): one row per dataset, columns `tables.DATASETS_COLUMNS`. These are the §1.1 fields (ID, display name, domain, frequency, H, C, role, pilot status), plus raw source/config, seasons, entity definition, counts, `unseen_eligible`, **`budgets_run`** (after the duplicate-cap rule; hold-out = `4096` per M5), `b_eff_<b>`, `enters_4096`, val/valsub/sigval/test/test-sample counts, licence, and the processed and frozen manifest hashes. Repo also holds `data/frozen_manifest.json` (`{dataset_id: sha256(frozen MANIFEST.json)}`), `data/contamination.csv`, and later `data/refcorpus.csv`, `data/c4_coverage.csv` and `data/eligibility.csv` (formats are data's own).

**Processed** (`data/processed/<id>/`): `values.npy` (float32, all series concatenated), `series.parquet` (`SERIES_COLUMNS`: series_idx, series_id, entity_id, variable, offset, length, start, `test_sealed`), `MANIFEST.json`. For sealed series (dev `test_unseen` entities, every hold-out series), the test region is NaN in `values.npy`; the true targets are encrypted under `results/sealed/<root>/targets/` (F7, data's format).

**Frozen** (`data/frozen/<id>/`):
| File | Content | Key |
|---|---|---|
| `splits.parquet` | per series: pool_start (first observed), val_start, test_start, test_end | — |
| `pool_segments.parquet` | stride-1 pool as runs `(series_idx, t0, n, first_id)`; unseen entities removed. Pool window id = `first_id + (t − t0)`, ordered by (series_idx, t) | — |
| `draws/seed{k}.npy` | int64 pool ids, length min(32768, n_pool), k = 0..4 (3–4 = replacement seeds). Budget b = first `b_eff` ids | `{d}|budget|{k}` |
| `val_windows.parquet` | (series_idx, target_start, in_valsub, in_sigval); unseen excluded; val_id = row | `valsub`, `sigval` |
| `test_windows.parquet` | (series_idx, target_start, entity_id, group ∈ {test, unseen}, in_testsub, half); test_id = row | `testsub` (M3), `split` |
| `entities.parquet` | entity_id, n_series, n_pool_windows_full, unseen, in_testsub, half, pool_len_tercile | `unseen`, `testsub`, `split` |
| `MANIFEST.json` | schema_version (**`TABLES_SCHEMA_VERSION` = 1**, separate from the run-output `SCHEMA_VERSION`; tables unchanged by M10), code hash, sha256 of every file, keys used, counts | — |

**Loader API:** `FrozenDataset.open(id, verify=True)` gives `.H`, `.C`, `.budgets`, `.b_eff(b)`, `.series`, `.values` (memmap), `.context(s, t)`, `.target(s, t)`, `.n_pool`, `.pool_windows(ids)`, `.draw(seed)`, `.train_ids(seed, budget)` (sorted first b_eff ids), `.val_windows('valsub'|'sigval'|'all'|'outside_valsub')`, `.test_windows('test'|'unseen', sampled=True)` (forecast row order), `.entities`, `.verify()`. The data worktree may add builders; it must not change these signatures. `write_manifest()` is the helper it uses.

## 3. Run spec (`contracts/runspec.py`, `contracts/seeding.py`)
- **`RunSpec(model, dataset, method, budget, lr_mult, seed, role, precision='bf16', variant='main')`** → `run_id` = `{model}__{dataset}__{method}__b{budget}__{lr_mult}__s{seed}__{precision}` (ZS: `{model}__{dataset}__{zs|zs_l1}__{precision}`; gate roles and non-main variants get a suffix). Roles: `sweep` (seed 0, each LR), `seed` (seeds 1–2), `replacement` (seeds 3–4, §4.3), `zs`, `zs_l1` (union of draws, 9 levels), `smoke`, `bridge`, `lrrange`.
- **`CellSpec(model, dataset, method, budget, precision)`** = the scheduling unit: `sweep_runs()` → selection on validation tables only (train's function; input = per sweep run `{lr_mult, diverged, ft_effect_val_loss}`) → `seed_runs(selected)` → `replacement_runs(selected, n)` if needed; `as_fp32()` for the model-wide fp32 rule. Bundles list cells; `worst_case_steps(cell)` sizes them.
- **`PROTOCOL_ROWS`** (M1, by nominal budget): LR labels {1/16, ¼, 1, 4} at 64/512 and {¼, 1, 4} at 4096/32768; caps 2000/2000/2000/5000; eval every 25 (+ early evals 2,5,10,15,20 at 64; 5,10,15,20 at 512); patience 6; runs per cell 6/6/5/5. Train's F1 imports this table.
- **Seeding** (§1.2): `seed_from_key(key) = int(sha256(key)[:16], 16)`; `seed32` for 32-bit APIs. `RunSpec.seeding_keys()` returns `budget_draw`, `train`, `init`, `valsub`, `testsub`, `unseen`, `setest`, `recal`; module functions cover the rest (sigval, split, shapley, arima, lrrange, randdir, pooled, generic, boot, perm, refcorpus). Precision is in no key, so an fp32 restart reuses the bf16 seeds.

## 4. Run outputs (`contracts/outputs.py`)
```
results/runs/<model>/<dataset>/<run_id>/    record.json, sampled_idx.npy, DONE.json,
                                            forecasts/<group>__<ckpt>.npy + forecasts/<group>__<ckpt>.scale.npy
results/sealed/<unseen_dev|holdout>/forecasts/<model>/<dataset>/<run_id>/<group>__<ckpt>{,.scale}.npy
```
- **Publish:** write everything in `temp_dir(final, cluster, job, attempt)` (a sibling, `.<run_id>.tmp-…`), write sealed forecasts (each temp-then-`os.replace`), then `make_done()` hashes all files and writes `DONE.json` **last**, then `publish()` = one `os.rename`. `make_done` refuses weights or checkpoints in a run dir (`*.safetensors|*.pt|*.bin`, `ckpts/`; M10: ΔW/adapters go to §4a, D14 checkpoints are off) and forecasts of a `diverged` run. On a duplicate completion, outputs are compared: identical → temp dropped; different → kept as `.dup-*` and alarmed (§5.7).
- **DONE.json:** schema_version, run_id, spec, config_hash, code_hash, image_hash, status (`ok|diverged`), `outputs` {relpath: sha256}, `sealed_outputs` {abspath: sha256}, completed_utc, cluster, host, slurm ids, attempt. **Finished** ⇔ DONE present and config + code hash equal the current ones (`is_finished`). No DONE ⇒ restart from step 0.
- **Forecasts (M10):** per (group, checkpoint) two files: `<group>__<ckpt>.npy` = float16 of q / s_w `[n_windows, n_levels, H]`, and `<group>__<ckpt>.scale.npy` = float32 s_w `[n_windows]`, with **s_w = max |q| over levels and steps of the window** (finite values; 1 if 0). `write_forecast(path, q, n_levels, H)` takes the float32/64 forecast in data units (float16 input is refused), computes s_w and writes both, returning `{path: sha256}` for both (pass both to `make_done` when sealed). It is **never** the M2 loss scale (that holds the target mean and would leak sealed-target magnitude). `load_forecast` → float32 data units; `load_forecast_scaled` → (float16 memmap, s_w). Relative error ≤ 2⁻¹¹·s_w; no overflow.
- Groups `test` (non-unseen entities: primary + pool entities), `unseen`, `draws` (zs_l1). Checkpoints `ft_effect`, `zs` (**no separate deployed file**, M10). Diverged runs write no forecasts. Levels = `record.quantile_levels`. `sealed_root_for(role, group)` decides the sealed root.
- **Row order:** `test`/`unseen` = `FrozenDataset.test_windows(group)` (ascending test_id, sample only). **`draws` (L1 ZS, M10)** = `FrozenDataset.zs_l1_ids()` = union of the seeds 0–2 training ids at the dataset's **largest run budget** (`max(budgets_run)`, first b_eff ids of each draw; hold-out: 4096), **sorted ascending by pool id**; 9 common levels.
- **Sampled-index log:** `sampled_idx.npy` int32 `[steps_run, 32]` pool window ids per optimizer step (≥ the ft_effect step). Coverage and per-entity counts are derived from it with the frozen tables.
- **Run record** (`record.json`, `RECORD_REQUIRED`, written with `write_record`, which sets `schema_version` and runs `check_record`): spec, resolved config + hashes (config, code, image, frozen tables, model revision, train/val/test id sets, sampler stream); params (total, trainable, fraction, head params, head depth, LoRA modules, dead params); precision + fp32-fallback flag; cluster, host, GPU, torch/CUDA, attention kernel, packed, micro-batch, C used, slurm ids, attempt; outcome (status, divergence reason, steps run, cap hit, ft_effect/deployed step, step-0, ft_effect and deployed validation loss, validation history, wall time); quantile levels and forecast file list.

## 4a. ΔW and adapter areas; fp32 supersession (`contracts/sidecar.py`, M10)
```
<LOCAL_SCRATCH>/sidecar/<area>/<model>/<dataset>/<run_id>/<file>     staging, node-local (every training run)
results/<area>/<model>/<dataset>/<run_id>/{<file>, MANIFEST.json}     NAS; area = deltaw | adapters
results/superseded/<model>__<dataset>__<method>.json                  fp32 marker (O_EXCL)
```
- **Which runs** (`wants(area, spec, dataset_role)`): `deltaw` → `delta_w.safetensors`, fp32 `named_parameters()` diff at ft_effect, **full FT only**, Part 2 models (`PART2_MODELS`), budgets 4096 and 32768, development datasets. **No head-only (or LoRA) ΔW**: the adapter is the update. `adapters` → `adapter.safetensors`, head-only and LoRA, all models.
- **Flow:** a run writes its file to `staged_file(LOCAL_SCRATCH, area, spec)`, never into its run dir, so published run dirs and DONE hashes do not depend on selection. After the cell's LR selection: `publish_sidecar(..., selected_lr, run_done, ...)` for the selected LR's seed-0 run and for seeds 1–2 and replacements (refused for any other LR; ΔW must be all-F32), `discard_staged(...)` for every unselected LR and diverged run. Publish = temp sibling on the NAS + `MANIFEST.json` (written last: schema_version, area, run_id, spec, selected_lr, file sha256, the run's config/code hash and an outputs digest of its DONE) + one rename; duplicates compared like runs. The area's manifest = all `MANIFEST.json` (`index(results_root, area)`); `is_published(...)` for resubmits.
- **Lost staging:** if the selected seed-0 file is missing at publish (task restarted on another node after the sweep), the executor reruns that run deterministically into a scratch temp dir, checks its outputs against the published DONE (as a duplicate) and publishes only the sidecar file.
- **fp32 supersession (§4.3):** when a seed-0 run falls back to fp32, the cell executor calls `mark_fp32(results, model, dataset, method, trigger_run_id, budgets_affected)` (one O_EXCL file per triple; first wins) before returning `fp32_followup`; infra submits `CellSpec.as_fp32()` for **every** budget of the triple, already-finished ones included. Nothing in published bf16 runs is rewritten. Analysis: `fp32_triples(results)`; `is_superseded(spec, triples)` = a bf16 training run (any budget, the fallback run itself included) of a marked triple; `analysis_precision(model, dataset, method, triples)` gives the precision to use for that triple **and for its ZS comparison**. ZS runs are never superseded (other methods may still use bf16 ZS).

## 5. Heartbeats and job records (`contracts/status.py`; runner/loop write, monitor reads)
- `status/heartbeats/<cluster>/<job_key>.json`: overwritten (temp + `os.replace`) every 180 s. Fields `HEARTBEAT_FIELDS` (`schema_version` set by `write_heartbeat`/`write_job_event`, not required from callers): seq (monotone), utc, cluster, host, slurm ids, restart count, submission, phase, cell/run, step / cap, last and best **validation** loss, GPU memory, elapsed / time limit, runs done / total. `job_key` = `<array_job>_<task>`.
- `status/jobs/<cluster>/<job_key>/{start,end,sigterm}-r<restart>.json`: one O_EXCL file per event, never rewritten. End adds exit_reason (`completed|time_limit|sigterm|error|node_fail`), elapsed, **gpu_seconds** (spend), and `runs` {run_id: `done|skipped_done|diverged|fp32_fallback|failed|attempts_exhausted|not_started`}.
- `status/attempts/<run_id>/attempt-<k>.json`: `claim_attempt()` takes k = 1..3 by O_EXCL; `None` ⇒ flag the run (M7).
- **NFS lag (~60 s):** a missing file is "not started / pending or failed", never "dead". Stale = own utc older than `STALE_AFTER_S` = 3×180 + 60 s, or seq unchanged across monitor polls spanning more than that (`is_stale`).
- **§9.4 whitelist:** `STATUS_WHITELIST`; the daily report reads records only via `whitelisted()`.
- Submission files (`jobs/<submission>/`: bundle manifests, `jobids.txt`) are infra's format; they list `CellSpec.to_dict()` / `RunSpec.to_dict()` entries.
