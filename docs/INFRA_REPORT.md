# INFRA report (branch `claude/infra-worktree-setup-db0dd8`, 2026-12-16)

No test metrics were read. GPUs used: 1× datalab.p plus low.p. Branch pushed (12-16, on Coen's go-ahead).
Latest release on the NAS: `releases/9c39837fd18630c77315b810c215fda6b33e4899`. No release was cut for the packing
change, because the NAS was near full; cut one after merging (merge order: data → infra → train → release).
Tests: 85 passed (39 in runner and monitor, the rest are the lead's contract tests).

## Done
1. **Image.** `$NAS/envs/tsfm-798541bad544.sif` (3.53 GB, sha256 `798541bad544…32b3`), with `.json`, `.requirements.lock` and `CURRENT`.
   - Built by `container/build.sh --publish` from `tsfm.def` and `requirements.lock` (hashed, from the venv freeze).
   - Base: ubuntu:24.04 pinned by digest. Python: uv-managed 3.12.13.
   - Pinned repos: uni2ts e87a74a, Kairos 16eb4b9, granite-tsfm 4033eae. timestral a534bdb, installed `--no-deps`.
   - Python.h is present for Triton.
   - In-image freeze is identical to the venv's.
   - ZS repro on markov-2 for kairos-23m, moirai2-11m and chronos2-28m: venv vs image is **bit-identical** on CPU and on an A5000 (job 43847).
2. **HF cache.** `$NAS/hf_cache` holds all 19 roster checkpoints, chronos2-synth included, at the inventory revisions (7.0 GB).
   - Every blob was checked against its sha256 or git sha1. There is one manifest per model.
   - `configs/roster.yaml` lists revision, bytes, file count and manifest hash.
   - Tool: `python -m tsfm_adapt.runner.hfcache sync|verify`.
3. **Node cache.** `scripts/slurm/nodecache.sh file|dir|mkdir|check|gc` stages the image, models, datasets, code releases and compile caches. `runner/array.py` calls it.
   - Keys are content hashes. Fills take a flock, copy, sha-verify, then write READY last. Each entry has a MANIFEST and is touched on every use.
   - A purged or truncated entry gets refilled. LRU eviction skips anything held under a shared lock.
   - Tested: 8 unit tests, plus a 2-task live smoke where the second task waited on the lock.
4. **Bundles and runner.**
   - `runner/bundles.py` turns cells into array tasks: per model, first-fit decreasing, worst case ≤ 0.7 × `--time`, Part 2 and budget 4096 first.
   - `runner/array.py` runs a fixed cell list per `SLURM_ARRAY_TASK_ID`, skips DONE, writes start/end events, a heartbeat and a 60 s pulse. On SIGTERM/USR1 it writes `sigterm` and end events. It writes fp32 follow-up files.
   - `scripts/slurm/grid_{denali,markov2}.sbatch` use the M7 flags plus `--signal=B:USR1@300 --requeue`. `grid_job.sh` stages the image and code, then runs `apptainer exec --nv --cleanenv`.
   - `release.sh` copies the code to `$NAS/releases/<sha>/` (it refuses a dirty tree and makes the copy read-only).
   - `python -m tsfm_adapt.runner.submit make|cmd|resubmit|status|followup|checkenv` prints one copy-paste sbatch line. Resubmits name only unfinished indices, e.g. `--array=3,7-9%N`.
   - The executor calls train's `finetune.cell.execute_cell`. Train's code is not merged, so the live tests used `runner/smoke_executor.py`.
5. **Denali env check.** `scripts/slurm/denali_check_env.sbatch` with `check_env.py` reports:
   - nvidia-smi output, driver and sm support;
   - image staging time and NAS read speed;
   - fp32/bf16 matmul against CPU;
   - three ZS forwards against stored A5000 references (`envs/checkenv_ref/`), plus s/window.
   - On markov-2 low.p all checks passed: ZS bit-identical, bf16 matmul rel. error 2.9e-3.
6. **Monitor.** `python -m tsfm_adapt.monitor poll|report` reads NAS files only.
   - Alerts, each with a fix command: stale heartbeat (CONTRACTS §5, 600 s), no heartbeat, ended unfinished (with the resubmit line), not started, diverged / fp32 / OOM / attempt 3, follow-up due, spend at 50/75/90/100 % of $2k, throughput ETA, NAS free, local disk, cap-hit and LR-edge rates, duplicates.
   - The daily report uses only `STATUS_WHITELIST` fields. A unit test plants poison metric values and also checks the code statically.
   - **E5 live, all fired:**
     - killed job 43856: sigterm and end events, plus a resubmit line;
     - hung job 43857: stale alert after 10 min with `scancel 43857_0`;
     - fake $0.05 budget: all four spend alerts;
     - a test push was sent.
   - Suggested lead usage: `/loop 15m PYTHONPATH=src python -m tsfm_adapt.monitor poll`, then push each new `[alert]` line.
7. **GPU packing (markov-2, lead 12-16).** `submit make … --pack k` makes array element e run tasks
   e·k … e·k+k−1 as k runner processes on its one GPU (`grid_job.sh`).
   - Each slot has its own job key, `<array>_<element>.p<slot>`, for heartbeat and events. Train's heartbeat key is
     overridden through the executor bridge, so the contract is unchanged.
   - Each slot is charged elapsed/k GPU-seconds. Resubmit lines and monitor lines name elements; `scancel` stops a
     whole element (finished runs are kept).
   - Tasks are sized as worst case × `PACK_SLOWDOWN[k]` ≤ 0.7 × `--time`, with {2: 1.25, 3: 1.6, 4: 2.2}.
   - **Bit-identity check** (`scripts/slurm/pack_check.py`, low.p job 43860, result in
     `runner/tables/pack_check_a5000.json`):
     - setup: chronos2-28m, toto2-22m and chronos2-120m; ZS at batch 128, then 40 steps each of full and LoRA
       (bf16, train's determinism settings);
     - solo runs are repeatable, and k = 2, 3 and 4 match solo **bit for bit** (ZS output, every step's loss, the
       trained parameters);
     - training slowdown per process is ≤ 1.27 for the small models even at k = 4. For chronos2-120m it is
       1.12 / 1.45 / 2.0 at k = 2 / 3 / 4, so total throughput is ~2–3×.
   - End-to-end smoke on low.p (job 43861, a stand-in NAS on /scratch, smoke executor, pack 2): slot events,
     heartbeats, a SIGTERM to all slots, an empty last slot, status, the resubmit line (`--array=0`) and the monitor
     all behaved as expected.
   - Denali: packing is optional, after the Pro 6000 speed is measured (`make` warns there).
8. **A7 tables.** `scripts/slurm/a7_tables.py --datasets-csv …` gives storage and cost.
   - Uses `runner/costmodel.py` (step p90 from inventory §6.1, steps from §6.2, measured inference).
   - `runner/tables/inference_a5000.jsonl` has s/window for all 19 models × C{512,2048} × H{12,60} (low.p job 43850).

## Storage (A7): 31 datasets, 4 of them assumed (mit_bih, sleep_edf, tennessee_eastman, ppg_dalia)
| item | TB | note |
|---|---|---|
| forecasts (ft_effect) | 0.161 | |
| ZS + ZS_L1 + sampled idx | 0.050 | |
| adapters (head/lora) | 0.251 | timesfm25 alone 0.081 |
| ΔW (head/full, all 5 runs of a cell) | 0.506 | timestral-209m 0.214, -123m 0.126 |
| D14 (matched, 4096, steps 25..1600) | 0.580 | |
| records | 0.003 | |
| **total, D14 off** | **0.971** | target 0.8 |
| **total, D14 on** | **1.550** | |
| total, D14 off, ΔW at the selected LR only (3 of 5 runs) | **0.768** | superseded: Coen is arranging 1 TB |

## Cost (A7): A5000 GPU-h, expected / worst case; Denali speed factor 1 until C5
flowstate 372/1036 · tirex2 321/1395 · timesfm3 243/1020 · kairos 160 · chronos3-156m 146 · timesfm25 103 · timestral-209m 89 · toto2-313m 80 · timestral-123m 74 · chronos3-46m 69 · chronos2-synth 66 · chronos2-120m 66 · chronos3-25m 62 · timestral-28m 61 · moirai2 60 · timestral-5m 59 · toto2-22m 50 · toto2-4m 43 · chronos2-28m 40.

- **Total: 2,203 GPU-h expected** (41 of them ZS), plus 155 for the hold-out. Worst case 7,436. That is 6,042 cells.
- In $ at **$0.62/GPU-h** (spot.p): ≈ $1,370 expected if everything ran on Denali at A5000 speed. The Chronos-2
  and Toto-2 share (~345 GPU-h) runs on markov-2, packed. Both the monitor and `submit make` default to
  `TSFM_USD_PER_GPU_H` from `configs/cluster/denali.env`.
- Largest worst-case single cells (full, 32768): tirex2 14.3 h and FlowState 8.2 h. So the grid needs `--time` of 21–23 h, which is within the 24 h cap.

## Needs Denali (you submit by hand)
- **C2 env check** (1 GPU, ≤ 30 min). Paste this on denali-submit:
  ```
  sbatch --parsable --job-name=tsfm-checkenv --partition=spot.p --qos=normal --account=denali_datalab.a '--exclude=denali-[11-16]' --gres=gpu:1 --cpus-per-task=16 --mem=150G --time=00:30:00 --output=/extra/datalab_scratch0/ctadler/tsfm-adapt/status/checkenv/%j.out --export=ALL,TSFM_RELEASE_DIR=/extra/datalab_scratch0/ctadler/tsfm-adapt/releases/9c39837fd18630c77315b810c215fda6b33e4899,TSFM_IMAGE=tsfm-798541bad544.sif,TSFM_IMAGE_SHA256=798541bad544246f69d66ae744c0a3973b9610304fac4e04e75d00ec906c32b3 /extra/datalab_scratch0/ctadler/tsfm-adapt/releases/9c39837fd18630c77315b810c215fda6b33e4899/scripts/slurm/denali_check_env.sbatch | tee -a /extra/datalab_scratch0/ctadler/tsfm-adapt/status/checkenv/jobids.txt
  ```
  The result lands in `status/checkenv/<jobid>.json`. I then set `CLUSTER_SPEED["denali"]` from its s/window (a first C5 estimate).
- **C5 speed factor and micro-batch.** These need one real training cell per tier on Denali, which waits for train's executor to merge. `submit make` plus `cmd` will produce the line.
- **Gates.** Nothing on Denali until C2 passes and a markov-2 pilot submission runs end-to-end with the real executor.

## Lead decisions (12-16) and where they stand
1. Denali price $0.62/GPU-h: **done** (`denali.env`, monitor, `submit make`).
2. Storage: **dropped.** Coen is arranging a fixed 1 TB with the labmate. The table above stays as a record. No new
   alarm was added; the existing NAS-free alarm is unchanged.
3. `schema_version` quirk: **lead** fixes it in contracts. Train's `Heartbeat` already sets it now. The runner
   passes it too, which is harmless if the contract stops requiring it.
4. `HF_HUB_CACHE`: **done.** `HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}}` is in both cluster env files, with
   `Settings.hf_hub_cache` and `export_env` exporting it. Note that `settings.py` doesn't strip inline `#`
   comments in env files (a test caught one), so keep comments on their own lines.
5. FlowState eval batch 32 on both clusters: **train.** My inference table was measured at 128.
6. `roster.yaml`: the lead takes it over after the merge.
7. Python 3.12.13: **done on my side.** Every job event now carries `python`. Train should also write
   `platform.python_version()` into `record.json` (the run record is train's).
8. `datasets.csv` before the release: yes. Merge order: data → infra → train → release.
9. Packing: **done**, see item 7 above. Possible contract follow-up for the lead: let `status.job_key()` take a
   pack slot (today the runner appends `.p<slot>` itself).

## Open
- C2 env check on Denali (the command above), then C5 (Denali speed factor and micro-batch, after train merges).
- Job 43855 (train-pa…, datalab.p) is not mine; I left it alone. A leftover node-cache entry `code/packtest` and
  `/scratch/ctadler/tsfm-local/{fakenas,pack_check}` are my own scratch (small).
