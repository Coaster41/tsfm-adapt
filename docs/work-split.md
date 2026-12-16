# Work split for the Claude Code sessions (2026-12-16 01:47)
 
Companion to `implementation-todos.md` (item IDs refer to it). Dates unchanged: stage-1 freeze **12-18**, launch **12-19**. Denali credits requested, expected 12-17.
 
## How the sessions are organised
- **One lead session** owns `main`: it writes the contracts (step 0), merges the other worktrees, resolves conflicts, keeps `docs/` current and tags the freeze. It is also the session that later runs the monitor.
- **Three parallel worktrees** after step 0: `data`, `train`, `infra`. Each owns its files and touches nothing outside them; a change to a contract goes through the lead.
- All sessions: no reads of test metrics (only validation and status fields); no git push without Coen. **GPU use on markov-2 (12-16): up to 4 GPUs on `datalab.p` across all sessions together, unlimited on `low.p` (preemptible).** Inference cost/time tests are allowed. Unit tests on CPU wherever possible.
 
## Step 0: contracts (lead, ~2 h, before the split)
Small, fixed interfaces so the three worktrees don't block each other:
1. **Paths:** `configs/cluster/{markov2,denali}.env` (`NAS_ROOT`, `LOCAL_SCRATCH`, `CACHE_ROOT`, `HF_HOME`, …) and the NAS layout (A1). Every hard-coded path (inventory §7.7) replaced by these variables.
2. **Frozen-table schemas** (written by `data`, read by `train`): `datasets.csv`; per-dataset split/pool index; draws per (dataset, seed) as nested index arrays; unseen, test-sample (`testsub`), valsub, sigval, test-half assignments; C and b_eff.
3. **Run spec:** one record per run (model, dataset, method, budget, lr_mult, seed, role) with its run ID and all §1.2 seeding keys; how a cell's seed-0 sweep, selection and seeds 1–2 are expressed.
4. **Run output layout:** per-run directory, file names, the `DONE` schema (config, code, output hashes), forecast file format (float16, entity-group files), the run record fields (§4.1).
5. **Heartbeat and job-record schemas** (written by `train`'s loop hooks / `infra`'s runner, read by the monitor).
6. Copy the v6 documents and the amendments into `docs/` (the repo has only v5).
 
## Worktree `data` (launch-critical)
Owns `src/tsfm_adapt/data/`, `scripts/data/`, `data/` (frozen tables), the NAS `data/` tree.
- B1–B3: copy the present datasets to the NAS; download the missing ones (TIME folders, FreshRetailNet-50K, BOOM, Sleep-EDF Fpz-Cz, PPG-DaLiA wrist PPG, Tennessee Eastman from Dataverse, MetroPT-3/Azure TIME copies); builders to the canonical format with checksums; the definitions settled 12-16 (multivariate → one series per variable, physical unit = entity; physiological at 60 Hz).
- B4–B5: `datasets.csv`; per-seed draws; unseen split; the 10,000-window test-entity sample; valsub/sigval; test halves; C and b_eff; C4 coverage table; eligibility counts. Hold-out datasets: budget 4096 only.
- B6: reference-corpus sample + manifest + disjointness assertion.
- B7: data audit (gate §14.1), incl. amplitude concentration and the offset ratio.
- F7 (data side): encrypt sealed test targets at build time; Coen holds the keys.
- **Starts first:** downloads (network-bound; run while the rest is built).
 
## Worktree `train` (launch-critical)
Owns `src/tsfm_adapt/finetune/`, `src/tsfm_adapt/models/`, `src/tsfm_adapt/protocol/`, their tests.
- F1 protocol table (accepted `diag4096` values; 4-point grid at 64/512, 3-point at 4096/32768; caps 2000/2000/2000/5000; patience 6; eval every 25 plus the early *validation* evals at 64/512).
- F2 §1.2 seeding keys everywhere (draw, sampler with `lr_mult` labels, init, valsub, …); consume the frozen per-seed draws.
- F3 §4.3: 1.5×-validation divergence rule, fp32 fallback (restart once), model-wide fp32 rule, replacement seeds, failed-pair rule; Kairos full FT in fp32.
- F4 run record; F5 run-time outputs on the test sample (forecasts float16, ZS per (model, dataset, precision), L1 ZS forecasts on the union of draws at 9 levels, sampled-index logs, unselected-LR seed-0 forecasts); F6 ΔW for Part 2 models + buffer check, adapters, D14 checkpoints if the storage table allows.
- Cell executor: seed-0 sweep → selection from validation tables only → seeds 1–2, inside one job; skip runs with `DONE`.
- chronos2-synth adapter; FlowState/Kairos rows into the docs (from inventory §7.2); spec §2.4 note (code formula kept).
- F10 packing on markov-2 with the bit-identity check.
 
## Worktree `infra` (launch-critical)
Owns `scripts/slurm/`, `src/tsfm_adapt/runner/`, `src/tsfm_adapt/monitor/`, `container/`.
- C1/C3: Apptainer image (`.sif`) with the locked environment, uv-managed Python, uni2ts/Kairos/granite-tsfm sources, `Python.h` for Triton; test it on markov-2.
- A6: per-node cache script (content-hash keys, `flock`, verify, `READY`, purge-safe checks, `touch` on use).
- D1–D7: bundle generator (cells → array tasks sized to ≤ 0.7 × the time limit from the cost model), array runner (fixed list per `SLURM_ARRAY_TASK_ID`, atomic writes, skip `DONE`, SIGTERM trap), sbatch templates for Denali (`spot.p`, `--qos=normal`, `--exclude=denali-[11-16]`, 1 GPU, 16 CPUs, 150G, explicit `--time`, `--requeue`) and markov-2, and the copy-paste submit/resubmit command generator (writes job IDs to the NAS).
- C2: `denali_check_env.sbatch` (first job once credits land).
- E1–E5: heartbeats, the monitor (NAS-only, NFS lag tolerated), push notifications, daily status report with the §9.4 whitelist + unit test, spend tracking vs $2k, alarms; monitor test before launch.
- A7: storage table in bytes (with the 10k test sample and float16) and the 1.5 TB ceiling assertion; updated cost model (test sample, hold-out at 4096 only, per-dataset H and C).
 
## Phase 2 (needs GPUs; after credits; lead + infra)
C5 Pro 6000 timing → cost model and bundle sizes; C6 G-parity/G-determinism on the Pro 6000 for Denali models; chronos2-synth gates + LR range test on its cluster; micro-batch table; bridge cells (timestral-123m, both clusters); smoke pass of every dataset on both clusters incl. kill-and-requeue; monitor test; hardware table (decided last, with the advisor).
 
## Can follow the launch (start 12-19 → 12-25)
Part 2 task generators (C5 transplants, C7a pooled, generic control, forecast averaging); reference baselines (N-BEATS, AutoARIMA, ridge-AR on markov-2 CPU); recalibration; signals; analysis code and the simulated dry-run (stage 2, 12-26); the independent g-recompute (a separate agent with no shared code); module-group YAML; Shapley subset search.
 
## Timeline
| Date | Lead | data | train | infra |
|---|---|---|---|---|
| 12-16 | step 0 contracts; docs into repo | downloads + builders | protocol table, seeding, failure rules | image, cache, runner, sbatch |
| 12-17 | merges; Denali env check (if credits) | frozen tables, refcorpus, audit | outputs, ΔW, cell executor, synth adapter | monitor, storage table, cost model |
| 12-18 (freeze) | stage-1 artefacts + tag; phase-2 gates | — | gate fixes | Pro 6000 timing, bundles |
| 12-19 (launch) | Coen submits Denali arrays; markov-2 starts | — | — | monitor live |
 