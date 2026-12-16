# Step 0 report (lead, 2026-12-16)

Done: contracts (code + `docs/CONTRACTS.md` + 21 unit tests), paths via settings, NAS layout, raw downloads/copies, three worktrees, `docs/WORKSTREAMS.md`.
Full test suite: **46 passed** (CPU). Commits on `main` (local only, **not pushed**): `08f844d` (step 0), `39d5081` (adds your `docs/cc-briefs.md` so the worktrees have it); a third commit adds this report and the PYTHONPATH note in WORKSTREAMS (worktrees get it on their next merge from main).
No GPU used. No test metrics read.

## 1. Contracts (where they live)

**Paths**: `src/tsfm_adapt/settings.py`, `configs/cluster/{markov2,denali}.env`.
`get_settings()` reads the cluster's env file (cluster from `$TSFM_CLUSTER` or the hostname); process env wins. The files are shell-sourceable too, so Python and sbatch use one source.
Keys: `NAS_ROOT`, `LOCAL_SCRATCH`, `CACHE_ROOT`, `HF_HOME`, `GIFT_EVAL`, `GIFT_DATASET_PROPERTIES`, `GIFT_RESULTS`, `TSFM_DATA`, `MITBIH_RAW`, external source dirs, Python/PYINC, and Slurm defaults (Denali values from M7).
`NasLayout` gives the A1 tree, now created on the NAS. Every §7.7 literal in `src/` and the legacy sbatch/report scripts now goes through settings, and a test forbids literal `/srv`, `/scratch` and `/extra` paths in `src/`.
`dataset_properties.json` and the GIFT published-results CSVs moved to the NAS. A missing properties file now raises instead of silently changing FlowState's scale.
The legacy loaders read a symlink view, `data/raw/gift_eval_view/`, that keeps the GIFT folder names.

**Frozen tables**: `src/tsfm_adapt/contracts/tables.py`, CONTRACTS §2. The `data` worktree writes them; `train` reads them.
- `data/datasets.csv` (repo): one row per dataset. Columns: spec §1.1, plus role, `budgets_run` (hold-out = 4096), C, `b_eff_*`, counts, eligibility and manifest hashes.
- Per dataset on the NAS:
  - `processed/<id>/`: `values.npy` (float32, all series concatenated; test region NaN for sealed series) and `series.parquet` (series → entity, offsets).
  - `frozen/<id>/`: `splits.parquet`; `pool_segments.parquet` (the stride-1 pool, run-length encoded, unseen entities removed); `draws/seed{0..4}.npy` (nested ordered pool ids); `val_windows.parquet` (valsub, sigval flags); `test_windows.parquet` (group test/unseen, M3 `in_testsub`, half); `entities.parquet`; `MANIFEST.json` (sha256 per file).
- Loader API: `FrozenDataset`, with `context`/`target`, `pool_windows(ids)`, `train_ids(seed, budget)`, `val_windows(subset)`, `test_windows(group)` and `verify()`.

**Run spec**: `contracts/runspec.py`, `contracts/seeding.py`, CONTRACTS §3.
- `RunSpec(model, dataset, method, budget, lr_mult label, seed, role, precision, variant)` gives a readable `run_id`, e.g. `kairos-23m__m5__full__b4096__m4__s1__bf16`.
- `seeding_keys()` gives every §1.2 key under the SHA-256 rule (`seed_from_key`). Precision is in no key, so an fp32 restart reuses the same seeds.
- `CellSpec(model, dataset, method, budget, precision)` is the scheduling unit: `sweep_runs()` → selection (train's function, validation inputs only) → `seed_runs(lr)` → `replacement_runs(lr, n)`; `as_fp32()` switches the cell to fp32.
- `PROTOCOL_ROWS` holds the M1 table (grids, caps, eval schedule, patience, runs per cell). Train's F1 imports it rather than copying it.

**Run outputs**: `contracts/outputs.py`, CONTRACTS §4.
- Run directory: `results/runs/<model>/<dataset>/<run_id>/`. It is written as a temp sibling dir and published with one `os.rename`. `DONE.json` is written last and holds the config, code and image hashes plus sha256 of every output.
- Finished means DONE exists and its config and code hashes match the current ones. A duplicate completion is compared: identical → dropped; different → kept as `.dup-*` and alarmed.
- Forecasts: float16 `[n, levels, H]`, one file per (group ∈ test/unseen/draws, checkpoint ∈ ft_effect/deployed/zs). Sealed groups (dev unseen; all hold-out) go under `results/sealed/<root>/forecasts/…`.
- Sampled-index log: `sampled_idx.npy`, int32 `[steps, 32]` pool ids.
- Run record: the required §4.1 fields plus the amendments. A guard rejects any test-metric-like key.

**Heartbeats and job records**: `contracts/status.py`, CONTRACTS §5.
- Heartbeat: `status/heartbeats/<cluster>/<job_key>.json`, replaced every 180 s, carrying a monotone `seq` and validation-only fields.
- Job events: one O_EXCL file per event (`start`, `end`, `sigterm`). `end` carries the exit reason, GPU-seconds (for spend) and the outcome of each run.
- Attempt markers: `status/attempts/<run_id>/attempt-<k>`, k ≤ 3.
- Staleness is 3×180 s + 60 s NFS lag, judged by `seq` progress across polls, so clock skew between clusters doesn't matter. A missing file means "pending or failed", never "dead".
- §9.4 whitelist: `STATUS_WHITELIST` and `whitelisted()`.

**Worktrees**: `/srv/disk00/ctadler/tsfm-adapt-wt/{data,train,infra}` on branches `data`, `train` and `infra` (from `39d5081`, 40 MB total). Ownership map is in `docs/WORKSTREAMS.md`.
Worktree sessions must run Python with `PYTHONPATH=src`: the venv's editable install points at `main`'s `src/`. This is checked and written down in WORKSTREAMS.

## 2. Downloads (`$NAS_ROOT/data/raw/<id>/` + `SOURCE.json` with sha256; fetcher `scripts/data/fetch_raw.py`; logs in `data/raw/_logs/`)

| Item | Status | Size |
|---|---|---|
| TIME (9 items: SG Carpark, IMOS T-S, IMOS velocity, Oil, Smart Mfg, EWELD, US Treasury, MetroPT-3, Azure 2019 D/I/U), rev `83e3d0b` | done | 0.2 GB total |
| FreshRetailNet-50K (`c374e85`) | done | 115 MB |
| Tennessee Eastman (Dataverse, all 4 .RData, md5-verified) | done | 1.40 GB |
| PPG-DaLiA (UCI 495 zip, not unpacked) | done | 2.87 GB |
| Sleep-EDF: all 197 PSG EDFs (SC 153 + ST 44), sha256-verified per record | done | 8.71 GB |
| BOOM (`Datadog/BOOM` `69325b5`, 8,429 files) | **running** (≈ 72% at 10:25 UTC), detached with `setsid nohup`; resumable | ≈ 2.8 GB |
| Local copies: 10 GIFT-test datasets, the 6 named pretrain folders, MIT-BIH raw, pilot nar_pos/dysts | done | ≈ 3.4 GB |
| Gate-only extras: GIFT `m4_hourly`, `hospital` (used by the ZS-parity gate and unit tests), GIFT `dataset_properties.json`, published-results CSVs; legacy pilot npz → `processed/pilot_v5/` | done | < 25 MB |

Nothing else from giftevalpretrain was copied. The raw tree is ≈ 16 GB now (≈ 18.5 GB once BOOM finishes). Restart the fetcher with `python -I scripts/data/fetch_raw.py <item>`: it skips finished items and resumes partial ones.

## 3. Conflicts and risks for 12-18

1. **NAS free space is 1.2 TB (df 10:25 UTC), not the 1.9–2 TB in the plan.** The M4 assertion (1.5× estimate ≤ free, estimate ≤ 1.5 TB) can only pass if the estimate is ≤ 0.8 TB. Either free up lab space, or plan for ≤ 0.8 TB, which would drop D14 intermediate checkpoints first and maybe the unselected-LR forecasts. Infra's A7 storage table will give the real number.
2. **`test_unsampled` cannot be encrypted at build time** (§9.1 lists it with test_unseen). Which entities are unsampled depends on each run, and they are the same entities as the primary test set. **Suggest:** encrypt only dev `test_unseen` plus all hold-out targets, and gate `test_unsampled` metrics in analysis code until the `dev-AB-final` tag.
3. **Replacement seeds need their own draws.** Each seed has its own draw (§3.4), so seeds 3–4 need `{d}|budget|3` and `{d}|budget|4`. The contract freezes draws for seeds 0–4. Please confirm.
4. **The fp32 rule spans budgets.** It applies to a whole (model, method, dataset), but bundles are fixed per cell. A fallback at seed 0 in one budget invalidates that triple's other budgets, which may sit in other bundles or have already finished. **Suggest:** the executor records the fallback; infra puts the affected cells in a follow-up submission as `CellSpec.as_fp32()`. No in-job coupling.
5. **Denali credits** (known): C2, C5, C6, bridge cells and gate 2 all wait on them. If credits don't arrive 12-17, the 12-18 freeze has no Pro 6000 timings or gates.
6. **HF cache on markov-2** stays at `/scratch/ctadler/.cache` until infra's C4 fills `$NAS_ROOT/hf_cache` with the pinned revisions. Only FlowState pins a revision today.
7. **The legacy pilot code now reads data from the NAS** (identical copies; all tests pass). It is slower than local disk, so heavy legacy jobs on markov-2 may want `GIFT_EVAL` overridden to the local copy.
8. **Interpretation to confirm:** sealed forecasts go to `results/sealed/<root>/forecasts/` (per the brief). Sealed **targets** are NaN in the processed `values.npy` and are stored encrypted. The DONE file hashes both trees.

## 4. Questions only you can answer

1. **NAS:** can lab space be freed, or should the storage ceiling drop to ~0.8 TB (item 3.1)?
2. **test_unsampled sealing:** is the suggestion in 3.2 OK?
3. **Replacement-seed draws** for seeds 3–4 (3.3): OK?
4. **Frequency per multi-frequency source:** electricity is `H` (electricity_h). Which config for solar, LOOP Seattle, Jena, KDD Cup 2018, ETT (ett1 and/or ett2), Bitbrains (fast_storage and/or rnd), and the TIME sets with several frequencies (IMOS ×2, Azure D/I/U)? Unless `datasets.csv` already settles these, the data worktree needs them by 12-17.
5. **BOOM:** the full set is 2,807 sub-datasets. Which subset or rule makes the study's "BOOM" dataset?
6. **Sleep-EDF:** all 197 PSG records were fetched. Cassette (SC) only, or SC + telemetry (ST)? **Tennessee Eastman:** fault-free runs only, or also faulty runs? What is the entity (simulation run)?
7. **Push:** OK to push `main` (3 local commits) to GitHub?
