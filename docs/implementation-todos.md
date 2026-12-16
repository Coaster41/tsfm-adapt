# Implementation TODOs: training scripts, Denali, monitoring (rev. 2026-12-16 00:20)
 
Working list for the Claude Code (CC) session on markov-2, built from CC's repo status (12-15), `protocol-v6.md` (v6.1) and the Denali wiki pages. No prompt has been written yet.
 
**Owner tags:** **[Coen]** decision or action only Coen can take; **[CC]** implementation; **[chat]** to settle in this chat first.
 
## Settled (12-16 00:20)
- **`diag4096` outcomes accepted:** patience 6; step cap 2000 at 4096, 5000 at 32768; 3-point LR grid {¼, 1, 4} at 4096. Open flag kept for the disclosure: at 32768, patience 6 loses 1.9–2.1% validation loss (median) vs no stop.
- **markov-2 is contested** (a labmate needs all 8 GPUs for 1–2 days). Advisor approves putting more on Denali, with a soft cap of **< $2k** total.
- **Denali account:** `denali_datalab.a`, QOS `denali_datalab.q`. **No credits loaded yet** (0 minutes remaining), so nothing can run on Denali until they are purchased.
- **No generic workers, no cron, no long-lived terminal on denali-submit.** Coen resubmits by hand from copy-paste commands that CC writes.
- **Alerts:** push notifications from CC (plus Slurm mail on FAIL as a backstop).
- **NAS** `/extra/datalab_scratch0/ctadler`: mounted on all Denali nodes; 2 TB free.
- **markov-2 local disk:** `/srv/disk00` and `/scratch` each < 128 GB. Datasets live on the NAS.
 
## Settled (12-16 01:35)
- **Loss scale:** keep the code's formula, s = max(nanmean|ctx|, 0.1 × mean|target of the same window|); the spec (§2.4) is corrected to match. SIW keeps its own scale.
- **Test-window cap of 1,000 lifted** (cost and storage to be re-estimated; see the open test-subsample question below).
- **Forecasts stored as float16.** Hard ceiling **1.5 TB** for all project outputs on the NAS.
- **Dataset definitions:** Wiki = `wiki-rolling_nips`; US Treasury = TIME `US_Term_Structure` (B); Oil prices, SG Carpark, IMOS ×2, Smart Manufacturing, EWELD = TIME copies (CC BY-NC); MetroPT-3 and Azure 2019 = clean TIME copies (not the local `rmisc_*`); multivariate sets → each variable a series, the physical unit (sensor, mooring, machine) the entity; Sleep-EDF = Fpz-Cz EEG, PPG-DaLiA = wrist PPG, both resampled to 60 Hz (matching MIT-BIH); **Tennessee Eastman from Harvard Dataverse (CC0 1.0)**.
- **Corrections for CC:** early evaluations at 64/512 are extra *validation* evaluations (64: steps 2, 5, 10, 15, 20; 512: 5, 10, 15, 20); budgets 64/512 use the 4-point grid {1/16, ¼, 1, 4}; Kairos full FT in fp32; chronos2-synth needs an adapter and gates on its own cluster.
- **Hardware/model organisation: decided last.** Proposal on the table: whole families per cluster (Chronos-2 and Toto-2 on markov-2, the rest on Denali), bridge cells on timestral-123m.
- **Hold-out datasets: budget 4096 only** (plus ZS) (12-16 01:47); they serve only the final selection-rule evaluation at potential 4096. Saves ≈ 13–14% of the grid.
- **Dates unchanged** (freeze 12-18, launch 12-19). Denali credits requested, expected 12-17. Work split into parallel sessions: `work-split.md`.
- **Test-entity sample (settled 12-16 01:41):** each dataset's test set is a frozen entity sample of **≤ 10,000 windows** (all test windows of the chosen entities; stratified proportionally over the primary / `test_unseen` / pool groups; key `{dataset}|testsub`; datasets under the cap keep everything). Replaces "every test entity" in spec §5.5; frozen at stage 1. Reason: uncapped, test inference ≈ +1,000 A5000 GPU-h and forecasts ≈ 1 TB.
 
## Denali facts (from denali-submit, 12-16 00:36)
- **NAS = NFSv3** (`datalab-storage1:/scratch_storage/extra/datalab_scratch0`), `rsize/wsize=32768`, `local_lock=none`; 1.9 TB free of 7 TB, shared with the lab. Not BeeGFS. `/srv/bgfs0` is 92% full: don't use it.
- **Apptainer 1.6.0** on Denali → the container route is possible (one `.sif` for both clusters, if markov-2 has Apptainer too).
- Slurm 26.05; MaxArraySize 50,000; no default time (`--time` required); **DefMemPerCPU 4000 MB** (set `--mem` and `--cpus-per-task` explicitly).
- spot.p: nodes denali-[1-16], PreemptMode REQUEUE, **billing = GPUs only** (CPU and memory not billed); AllowQos = spot.q, normal, dept.q. Coen's association QOS = denali_datalab.q (default), normal → **likely need `--qos=normal`** (to verify with `sbatch --test-only`).
- **`sbatch --test-only` (12-16 00:40) with `--qos=normal` was accepted.** But `--nodelist=denali-[1-10]` made Slurm plan the job on **all 10 nodes** (160 CPUs): `--nodelist` means "must include every listed node". **Use `--exclude=denali-[11-16]` instead** to avoid the preemptible research nodes. Estimated start was ~4 h out.
- **demo.q is not in Coen's association** → demo.p is unusable unless helpdesk adds it.
- Nodes: 8 × rtx_6000_blackwell, 128 CPUs, ~1.5 TB RAM each; Ubuntu kernel 6.8. No group GPU caps visible in the association.
- `sbank` is not installed on denali-submit; balance via `my-sreport.sh` (wiki).
 
## 0. Still open
- **0.1 [Coen] Buy Denali credits now** (purchase.ics.uci.edu, $1k minimum). This blocks every Denali test (env build, timing, parity, bridge) and therefore the 12-19 launch.
- **0.2 [Coen] Hardware split (12-16 00:26): keep a mix, with more on Denali than planned**; exact split to confirm with the advisor, using the per-model cost table from the inventory run. Bridge cells stay.
- **0.3 Partition (settled):** `spot.p` with `--nodelist=denali-[1-10]`, jobs under 24 h. No `long.p`.
- **0.4 [Coen] Containers.** Is Apptainer available on Denali? Otherwise the `uv.lock` venv, packed as a tarball, with the lock hash in every run record.
- **0.5 [Coen] Possible early test without credits:** `demo.p` (1 GPU, 2 h, needs QOS `demo.q`). Your QOS list may not include it; worth one try or an email to helpdesk.
- **0.6 [Coen] Review `data/contamination.csv` by 12-17**, incl. the Kairos row.
 
## A. Storage layout and paths
- **A1 [CC] NAS layout** under `/extra/datalab_scratch0/ctadler/tsfm-adapt/`: `data/{raw,processed,frozen}/`, `hf_cache/`, `releases/<git-sha>/`, `envs/`, `jobs/<submission>/` (bundle manifests, job IDs), `results/`, `results/sealed/{unseen_dev,holdout}/` (encrypted), `status/`.
- **A2 [CC] Remove hard-coded markov-2 paths** (sbatch partition/nodelist/REPO/venv/HF_HOME/PYINC; `data/gift.py`, `models/moirai.py`, `timing/smoke.py`, `make_pilot_data.py`, `models/kairos.py`; `.pth` files) → `configs/cluster/{markov2,denali}.env`.
- **A3 [CC] `/srv/disk00` means different things:** markov-2's constrained disk vs Denali's 10 TB node-local scratch (deleted after 30 days idle or at 80% full). Use `$LOCAL_SCRATCH` / `$NAS_ROOT`, never the literal path.
- **A4 [CC] markov-2 disk budget:** report the current footprint of `/srv/disk00` and `/scratch`; move datasets, results and the HF cache to the NAS; keep each disk well under 128 GB.
- **A5 [CC] Few large files per run** (one forecast array per entity group, one record, one `DONE`); temp directory then rename.
- **A6 [CC] Per-node cache on Denali's local disk, reused across jobs** (12-16 01:10; Coen has seen files survive between jobs on the same node). `/srv/disk00/$USER/tsfm-cache/`, every item **keyed by content hash**:
  - `env/<sif-sha>.sif` (or `env/<lock-sha>.tar` + an unpacked copy), `models/<repo>@<revision>/`, `data/<dataset>@<sha>/`, `code/<git-sha>/`, `compile/<env-sha>/` (Triton/inductor caches, so Chronos-3 kernels are compiled once per node).
  - **Fill once per node:** `flock` on a local lock file (local disk, so locking is reliable); if `READY` exists and the check passes, use it; otherwise copy to a temp dir, verify the checksum, `rename`, write `READY`. Other jobs on the same node wait on the lock instead of copying again.
  - **Purge-safe:** Denali deletes files after 30 days idle or oldest-first above 80% full, which could remove part of an unpacked directory while `READY` survives. So single-file items (the `.sif`, dataset files) are preferred, and unpacked items keep a manifest (file count and sizes) that is checked with a quick `stat` pass before use. `touch` items on use.
  - Bounded: drop entries for old env/code hashes; check free space before filling; never rely on Denali's purge.
  - Expected cost: first job on a node ≈ 30–60 s of copying (one ~6 GB file at the measured 180–270 MB/s NFS speed); later jobs on that node ≈ 0. With ~10 nodes, the cache is warm on most nodes after the first wave.
- **A7 [CC] Storage table in bytes** (§5.5) against the 2 TB free; decides whether D14 intermediate checkpoints are saved. Free-space assertion at 1.5×.
- **A8 [CC] Nightly copy of the small outputs** (metrics, run records, logs) off the NAS to markov-2.
 
## NAS: expected bottlenecks and workarounds
| Risk | Why | Workaround |
|---|---|---|
| Slow Python start | importing torch and many `.py` files over a network FS | env as one tarball/image, unpacked to local disk per job |
| Model loading | 0.1–1.3 GB of weights per model | copy the snapshot to local disk once per job (reused across the bundle) |
| Data reads during training | random window sampling from NAS files | load each dataset into RAM once per job; sampling then touches no disk |
| Start-up storm | many array tasks copying the same files at once | per-node cache with checksum skip and a node-level lock; stagger array starts (`%N` throttle) |
| Many small files / metadata | per-window outputs, small logs | few large files per run (A5); append-only logs per job |
| Concurrent writes | many jobs writing results | per-run directories; temp then rename; no shared files written by two jobs |
| Unknown throughput | FS type not known | CC measures read/write speed and small-file ops from markov-2 now, and from a Denali job once credits exist |
| No backup | scratch | A8 |
 
With data in RAM and weights staged, training itself shouldn't touch the NAS; the cost is a few minutes of staging per job.
 
## B. Datasets
- **B1 [CC] Inventory** of the 33 datasets + nar_pos, dysts and the reference corpus: location, completeness, size, source. Likely outside GIFT-Eval test (to verify): London Smart Meters, Pedestrian, SG Carpark, Wiki, BOOM, M5, FreshRetailNet-50K, Sleep-EDF, ILINet, both IMOS sets, Oil prices, MetroPT-3, Tennessee Eastman, Smart Manufacturing; hold-out EWELD, Wind Farms, Azure VM 2019, PPG-DaLiA, US Treasury.
- **B2 [CC] Download missing ones on markov-2 straight to `NAS/data/raw/`** (URL, version, date). Flag any needing an account or licence **[Coen]**.
- **B3 [CC] Builders** → canonical format in `data/processed/` + checksums; sealed targets encrypted here (F7).
- **B4 [CC] `data/datasets.csv`** (§1.1).
- **B5 [CC] Frozen tables:** C, pool sizes, b_eff, unseen split, test halves, valsub/sigval, **per-seed draws** (the pilot used seed 0's draw for all seeds), C4 coverage table, eligibility counts.
- **B6 [CC] Reference corpus** (§7.0): sample the 5,000 series on markov-2 from the local GIFT-Eval-Pretrain copy (+ chronos_datasets) and write **only the sampled series** to the NAS, with `data/refcorpus.csv`; disjointness assertion. Exclude the study datasets' folders, the local-only `rmisc_*`, `synth_*`, tsmixup/kernel-synth and `gift_eval_train_split*` additions (not part of the HF corpus). **The 1.2 TB corpus itself is never copied to the NAS** (Coen, 12-16: /srv/disk00 stays as is). Development/hold-out datasets that live in that corpus (London Smart Meters, Pedestrian, M5, Wiki, ILINet, Wind Farms; ≈ 1.7 GB) are copied individually.
- **B7 [CC] Data audit** (gate §14.1).
 
## C. Environment and models
- **C1 [CC] One env for Denali** (image or venv tarball) on the NAS; also used on markov-2 for tests.
- **C2 [CC→Coen] `denali_check_env.sbatch`:** a short job that unpacks the env, prints `nvidia-smi`, driver, torch/CUDA, runs a GPU matmul and one model forward, writes the output to the NAS. Confirms Blackwell (sm_120) support. First thing to run once credits land.
- **C3 [CC]** uni2ts @ e87a74a, Kairos @ 16eb4b9, granite-tsfm @ 4033eae copied into each release/image.
- **C4 [CC] HF cache on the NAS** with every roster checkpoint at its pinned revision (incl. chronos2-synth and the large ones); `configs/roster.yaml` with revision hashes.
- **C5 [CC] Pro 6000 timing run** → cost model per model on Denali; decides 0.2 and the bundle sizes.
- **C6 [CC] G-parity, G-determinism on the Pro 6000 for every model run there**; chronos2-synth gates + LR range test. (LR range tests and `diag4096` ran on A5000; disclose.)
- **C7 [CC] Fixed micro-batch table** per (model, method, C), measured on Pro 6000.
 
## D. Denali execution: static bundles, resubmitted by hand
- **D1 [CC] Each array task runs a fixed list of runs written in advance by CC** (a bundle manifest on the NAS) and exits. No claiming, polling or sleeping.
- **D2 [CC] Bundle = one or more whole cells** (seed-0 LR sweep → LR selection from validation tables only → seeds 1–2), so dependencies stay inside one job. Bundles sized to ≤ 0.7 × the time limit from the C5 timings; several runs packed per 96 GB GPU where determinism allows.
- **D3 [CC] Restart safety:** a run is finished only with `DONE` (config, code, output hashes); a resubmitted bundle skips finished runs and restarts unfinished ones from step 0 (bit-identical). At most 3 attempts per run, then flagged.
- **D4 [CC] Submission order** by budget (4096 → 32768 → 512 → 64), Part 2 models' full FT first; Part 2 follow-ups (ΔW, C5 transplants, C7a pooled and generic fine-tunes) as later submissions once their 4096 cells exist.
- **D5 [CC] sbatch template:** `-p spot.p`, `--account=denali_datalab.a`, `--qos=normal`, `--gres=gpu:1`, `--cpus-per-task=16`, `--mem=150G`, `--exclude=denali-[11-16]` (not `--nodelist`), `--requeue`, `--time`, `--array=…%N`, mail on FAIL, local staging, outputs to the NAS, `trap` on SIGTERM writing the reason.
- **D6 [CC] Every command for Coen is one paste:** `sbatch --parsable … | tee -a $NAS/jobs/<submission>/jobids.txt`. Resubmits name only the unfinished array indices (`--array=3,7,12`). CC prints the command with what it does and the expected cost.
- **D7 [CC] Code pinning:** jobs run from `releases/<sha>/`; a new release during the grid needs Coen's sign-off and a deviation-log entry.
 
## E. Monitoring from markov-2 (files on the NAS only)
- **E1 [CC] Job-written status:** start/end records, heartbeat file every few minutes (run ID, step, validation loss, GPU memory, time left), SIGTERM reason. Validation quantities only.
- **E2 [CC] Monitor in the CC session on markov-2**, every 10–15 min. Alarms: stale heartbeat on a started job; job ended with unfinished runs; divergence/fp32-fallback/OOM; a run at its third attempt; throughput behind the projection (finish past 01-08); Denali spend vs $2k (from job records, not sbank); NAS and markov-2 free space; cap-hit > 10% or LR-edge > 50% at ≥ 4096 (§13.6); non-identical duplicate completions.
- **E3 [CC] Pending vs dead:** CC can't see the queue. A submitted job with no start record is reported as "not started; pending or failed". When CC needs the queue state it asks Coen for one paste: `squeue --me -o '%i %T %M %R' > $NAS/status/squeue.txt` (one-shot, nothing left running).
- **E4 [CC] Push notifications** for each new problem, with the copy-paste fix command. The daily status report (§9.4 whitelist, unit-tested) doubles as a dead-man's switch: no report means the monitor itself is down.
- **E5 [CC] Test before launch:** kill a job, let a heartbeat go stale, fake a spend threshold; confirm each push arrives.
 
## F. Training-script features still missing vs protocol v6
F1 protocol table by nominal budget with the accepted `diag4096` values and unconditional early evaluations at 64/512 · F2 §1.2 seeding keys · F3 §4.3 failure handling (divergence rule, fp32 fallback; **not implemented**) · F4 run record (§4.1) · F5 run-time forecasts for every entity group, ZS forecasts, L1 ZS forecasts on the union of draws, sampled-index logs, unselected-LR seed-0 runs · F6 ΔW for Part 2 models + buffer check, adapters, D14 checkpoints if A7 allows · F7 sealed targets encrypted, Coen holds keys · F8 loss-scale formula confirmed vs SIW `s` · F9 FlowState/Kairos adapter rows · F10 packing with bit-identity check · F11 baselines (N-BEATS on GPU; AutoARIMA, ridge-AR on markov-2 CPU) · F12 Part 2 task generators.
 
## G. Stage-1 artefacts (freeze 12-18)
`configs/roster.yaml`, `data/datasets.csv`, protocol table with the rules that fired, micro-batch table, unseen split + C4 coverage + eligibility counts, `data/refcorpus.csv`, `data/contamination.csv`, hold-out manifest hash, storage table, hardware table, Denali cost projection.
 
## H. Launch gates
1. Data audit. 2. Smoke pass of every dataset on Denali (and markov-2 if it keeps models). 3. Reference-corpus disjointness. 4. Bridge cells only if markov-2 keeps models; packing determinism. 5. Seed-distinctness asserts. 6. Free-space assertion. 7. Monitor test (E5). 8. First Denali submission by Coen.
 
**Schedule risk:** with no credits yet, C2/C5/C6 and gate 2 can't start. If credits aren't usable by ~12-17, the 12-18/12-19 dates slip; decide then whether to slip or start small models on markov-2 when it's free.
 
## I. Later
Recalibration, signals, selection rules, analysis code and dry-run (stage 2), independent g-recompute, module-group YAML, Shapley subset search, H = 720 note.
 