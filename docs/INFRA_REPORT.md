# INFRA report (branch `claude/infra-worktree-setup-db0dd8`, 2026-12-16)

No test metrics were read. Nothing was pushed. GPUs used: 1× datalab.p plus low.p.
Latest release on the NAS: `releases/9c39837fd18630c77315b810c215fda6b33e4899`.
Tests: 79 passed (33 in runner and monitor, the rest are the lead's contract tests).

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
7. **A7 tables.** `scripts/slurm/a7_tables.py --datasets-csv …` gives storage and cost.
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
| total, D14 off, ΔW at the selected LR only (3 of 5 runs) | **0.768** | **proposal** |

**NAS free space is 798 GB (89 % full) and it fell from 1.1 TB during this session.** Our tree is only 33 GB (data 23, image 3.3, HF 7), so other users of the volume are filling it.

## Cost (A7): A5000 GPU-h, expected / worst case; Denali speed factor 1 until C5
flowstate 372/1036 · tirex2 321/1395 · timesfm3 243/1020 · kairos 160 · chronos3-156m 146 · timesfm25 103 · timestral-209m 89 · toto2-313m 80 · timestral-123m 74 · chronos3-46m 69 · chronos2-synth 66 · chronos2-120m 66 · chronos3-25m 62 · timestral-28m 61 · moirai2 60 · timestral-5m 59 · toto2-22m 50 · toto2-4m 43 · chronos2-28m 40.

- **Total: 2,203 GPU-h expected** (41 of them ZS), plus 155 for the hold-out. Worst case 7,436. That is 6,042 cells.
- In $: multiply by the Denali $/GPU-h (open question 1).
- Largest worst-case single cells (full, 32768): tirex2 14.3 h and FlowState 8.2 h. So the grid needs `--time` of 21–23 h, which is within the 24 h cap.

## Needs Denali (you submit by hand)
- **C2 env check** (1 GPU, ≤ 30 min). Paste this on denali-submit:
  ```
  sbatch --parsable --job-name=tsfm-checkenv --partition=spot.p --qos=normal --account=denali_datalab.a '--exclude=denali-[11-16]' --gres=gpu:1 --cpus-per-task=16 --mem=150G --time=00:30:00 --output=/extra/datalab_scratch0/ctadler/tsfm-adapt/status/checkenv/%j.out --export=ALL,TSFM_RELEASE_DIR=/extra/datalab_scratch0/ctadler/tsfm-adapt/releases/9c39837fd18630c77315b810c215fda6b33e4899,TSFM_IMAGE=tsfm-798541bad544.sif,TSFM_IMAGE_SHA256=798541bad544246f69d66ae744c0a3973b9610304fac4e04e75d00ec906c32b3 /extra/datalab_scratch0/ctadler/tsfm-adapt/releases/9c39837fd18630c77315b810c215fda6b33e4899/scripts/slurm/denali_check_env.sbatch | tee -a /extra/datalab_scratch0/ctadler/tsfm-adapt/status/checkenv/jobids.txt
  ```
  The result lands in `status/checkenv/<jobid>.json`. I then set `CLUSTER_SPEED["denali"]` from its s/window (a first C5 estimate).
- **C5 speed factor and micro-batch.** These need one real training cell per tier on Denali, which waits for train's executor to merge. `submit make` plus `cmd` will produce the line.
- **Gates.** Nothing on Denali until C2 passes and a markov-2 pilot submission runs end-to-end with the real executor.

## Questions and flags for the lead
1. What is the **Denali $/GPU-h**? The monitor's spend alerts need it (`--usd-per-gpu-h`, or `TSFM_DENALI_USD_PER_GPU_H`).
2. **Storage.** I propose ΔW at the selected LR only, with D14 off, which gives 0.77 TB. D14 on needs about 1.55 TB, which is more than the NAS has free. Should D14 be restricted further (fewer steps or models)?
3. **Contract quirk.** `write_heartbeat` and `write_job_event` require `schema_version` from the caller even though they set it themselves. Train's `Heartbeat.fields` lacks it, so its real writes will raise. Fix this in contracts or in train?
4. **`HF_HUB_CACHE`.** It is only set via ~/.bashrc on markov-2. The runner sets `HF_HOME=HF_HUB_CACHE` inside jobs (Kairos globs `$HF_HOME/models--*`). Should this go into `settings` or the env files?
5. **FlowState** at eval batch 128 OOMs at C2048/H60 on the A5000 (16 GB). Train needs a smaller eval batch for it (Denali GPUs may be fine).
6. **`configs/roster.yaml`** is listed as train-owned. I wrote it because you asked; train should adopt it.
7. **Python version.** The image has 3.12.13 (the newest uv offers) and the venv has 3.12.16. Outputs are identical. Is that OK?
8. Releases include `data/` only if it is tracked, so `datasets.csv` must be merged to main before the grid release.
9. The runner runs one cell at a time per GPU. Packing several runs onto one GPU is not implemented. Is it needed?
10. Job 43855 (train-pa…, datalab.p) is not mine. I left it alone.
