# CC implementation brief (tsfm-adapt main grid) — read this instead of the full spec

Condensed from `protocol-v6.md` + `protocol-v6.2-amendments.md` (2026-12-16) for the coding sessions. It holds everything the code needs. **Do not read the full plan, spec or reviews up front.** When a detail is missing here, open only that section: `grep -n "^## §5" docs/v6/protocol-v6.md` etc. Amendments (M1–M10) win over the spec.

## Rules
- Never read or print test metrics; QA uses validation and status fields only.
- No git push and no deletes outside your scratch dirs without Coen.
- markov-2 GPUs: ≤ 4 on `datalab.p` across all sessions; `low.p` unlimited (preemptible).
- Keep `/srv/disk00` and `/scratch` use small; large files go to the NAS: `NAS_ROOT=/extra/datalab_scratch0/ctadler/tsfm-adapt` (NFSv3, slow metadata, ~180–270 MB/s).
- Dates fixed: stage-1 freeze 12-18, launch 12-19.

## Datasets
- **25 development:** London Smart Meters, Electricity, Solar, Pedestrian, LOOP Seattle, SG Carpark, Wiki, BOOM, M5, Hierarchical Sales, FreshRetailNet-50K, MIT-BIH, Sleep-EDF, ILINet, Jena, KDD Cup 2018, IMOS Coastal T-S, IMOS Current Velocity, M4 Daily, M4 Monthly, Oil prices, MetroPT-3, Tennessee Eastman, ETT, Smart Manufacturing.
- **6 hold-out (budget 4096 + ZS only):** EWELD, Wind Farms, Bitbrains, Azure VM 2019, PPG-DaLiA, US Treasury.
- **Synthetic/exploratory:** nar_pos (positive control, pilot config), dysts (exploratory).
- **Sources/definitions:** Wiki = `wiki-rolling_nips`; US Treasury = TIME `US_Term_Structure`; Oil prices, SG Carpark, IMOS ×2, Smart Manufacturing, EWELD, MetroPT-3, Azure 2019 = `Real-TSF/TIME` copies (not local `rmisc_*`); Tennessee Eastman = Dataverse doi:10.7910/DVN/6C3JR1; Sleep-EDF Fpz-Cz EEG and PPG-DaLiA wrist PPG resampled to 60 Hz (like MIT-BIH: MLII, 360→60 Hz FIR). Multivariate → one univariate series per variable; **entity** = physical unit (sensor, mooring, machine, VM, subject, household; bottom level if hierarchical).
- `data/datasets.csv`: ID, display name, domain, frequency, H, C, role (development / hold-out / synthetic / exploratory), pilot status (ecg = MIT-BIH and electricity_h seen in the pilot).

## Splits, windows, draws (§3)
- Per series: **test** = last w·H points, w = min(max(1, ⌈0.1·min_len/H⌉), 20); **validation** = previous w·H; **pool** = everything earlier, starting at the series' first observed value. M4 uses its own H and 1 window.
- **H:** M 12, W 8, D/B 30, H and sub-hourly 48, S/physiological 60, M4 own. Assert single-pass forecasting at load.
- **C:** 2048 if ≥ 4,096 windows have ≥ 2048 observed context points, else 512 (computed on the full pool before unseen removal). If a model's max context < C, use its max and record it.
- Windows stride 1, target inside the pool, contexts left-padded with NaN; a training window needs ≥ min(C, H) observed context points. Pool size = number of such windows. Order windows by (series_id, target_start) before any draw.
- **Budget draws:** levels {64, 512, 4096, 32768}; `default_rng(seed_key).choice(n_pool, min(32768, n_pool), replace=False)`, budget b = first b indices; nested within a seed, **different per seed (seeds 0, 1, 2)**, shared by all models. b_eff = min(b, pool); duplicate capped levels keep the lowest nominal; datasets enter "4096" analyses only if b_eff ≥ 2048. Protocol follows the **nominal** budget.
- **Unseen entities:** eligible if ≥ 25 entities and pool after removal ≥ 32,768; ⌈0.2·n⌉ entities removed from pool and validation (key `unseen`) → `data/unseen_split.json`.
- **Test-entity sample (M3):** per dataset, unseen and non-unseen entities sampled in proportion to their window counts, seeded order (key `{dataset}|testsub`), all test windows of each chosen entity, stop before exceeding **10,000 windows**; datasets ≤ 10,000 keep all. All forecasts and test metrics use this sample.
- **valsub** ≤ 512 validation windows (checkpointing); **sigval** ≤ 4,096 (signals). **Test halves** (H4): entities split in two, stratified by pool length (key `split`); < 2 entities → window parity.
- Frozen tables also: C4 coverage per (dataset, budget, seed) (entity coverage; trained/unsampled/unseen group sizes), eligibility counts.

## Seeding (§1.2)
`seed = int(sha256(key.encode()).hexdigest()[:16], 16)`; `% 2**32` where needed; never `hash()`.
Keys: draw `{dataset}|budget|{seed}`; unseen `{dataset}|unseen`; valsub `{dataset}|valsub`; sigval `{dataset}|sigval`; test sample `{dataset}|testsub`; halves `{dataset}|split`; sampler `{model}|{dataset}|{method}|{budget}|{lr_mult}|{seed}|train`; init/dropout/framework `{model}|{dataset}|{method}|{budget}|{lr_mult}|{seed}|init`; LR range `{model}|{method}|{dataset}|lrrange`; test bootstrap `{model}|{dataset}|{method}|{budget}|setest`; refcorpus `refcorpus`; pooled donors `{model}|{dataset}|pooled`; generic `{model}|generic`; recal folds `{model}|{dataset}|{seed}|recal`. `lr_mult` labels: `m0.0625`, `m0.25`, `m1`, `m4`, `m16`.

## Training (§5, M1, M2)
| Budget | LR multipliers × (lr_div/100) | Step cap | Eval (validation, on valsub) | Patience | Runs/cell |
|---|---|---|---|---|---|
| 64 | {1/16, ¼, 1, 4} | 2,000 | every 25 + steps 2, 5, 10, 15, 20 | 6 | 6 |
| 512 | {1/16, ¼, 1, 4} | 2,000 | every 25 + steps 5, 10, 15, 20 | 6 | 6 |
| 4096 | {¼, 1, 4} | 2,000 | every 25 | 6 | 5 |
| 32768 | {¼, 1, 4} | 5,000 | every 25 | 6 | 5 |
- Patience counts on the 25-step grid. Runs/cell = LRs at seed 0 + seeds 1–2 at the selected LR.
- Methods: head-only, LoRA (r 8, α 16), full. AdamW, wd 0, clip 1.0, batch 32 with a **fixed micro-batch per (model, method, C)**; OOM fails the run (never adapts). bf16; FlowState always fp32; **Kairos full FT fp32**; Chronos-3 exact (math) SDPA kernel; cuDNN benchmark off. Windows sampled with replacement from the seed's draw.
- **Loss (M2):** pinball over the model's own levels / s, s = max(nanmean|ctx|, 0.1 × mean|target| of the same window), clamp 1e-6, zero weight if no observed context. (Code already does this; keep.)
- **Checkpoints:** eval at step 0 and the schedule above; deployed = argmin over all evals incl. 0; ft_effect = argmin over evals > 0; stop after `patience` evals without improving the best post-0 loss, or at the cap.
- **Selection:** LR = lowest ft_effect validation loss at seed 0; method (potential) = lowest mean ft_effect validation loss over seeds 1–2; ties → lower LR, then head < LoRA < full. Selection code receives validation tables only.
- **Failure (§4.3):** divergence = non-finite loss/grad, or validation loss > 1.5× step 0 for 3 consecutive evals. On the first non-finite loss or grad: restart from step 0 in fp32, once; recurrence = diverged. If any seed-0 run of a (model, method, dataset) fell back to fp32, all its runs use fp32 (and ZS at that precision). Diverged LR excluded from selection; if the selected LR diverges at seed 1/2, ≤ 2 replacement seeds. If every LR diverges on ≥ 50% of datasets, the method is removed for that model.
- Hold-out datasets: 4096 only. C7a pooled FT and generic control use the 4096 full-FT row.

## Outputs per run (§4.1, §5.5, M3, M4)
- **Run record:** run spec, trainable/total params, head share, LoRA-wrapped modules, dead params, trainable fraction, precision + fp32-fallback flag, GPU model, cluster, image hash, torch/CUDA, attention kernel, packed flag, micro-batch, C used, config hash, code hash, steps, wall time, validation curve, cap-hit flag, selected LR, status.
- **Forecasts (float16, all output levels)** on the test-entity sample, for ft_effect (and deployed if different): selected-LR runs seeds 0–2 **and** seed-0 runs at unselected LRs. Unseen-entity forecasts go under the sealed root. ZS forecasts once per (model, dataset, precision) on the same sample.
- **L1 ZS forecasts** on the union of the three seeds' draw indices, 9 common levels, float16, once per (model, dataset).
- **Sampled-index log** up to the ft_effect step (→ windows seen, per-entity counts).
- **ΔW** (fp32 `named_parameters()` diff, ft_effect, selected LR, seeds 0–2, budgets 4096 and 32768, all eligible dev datasets) for the **Part 2 models:** chronos2-28m, chronos3-25m, toto2-22m, timestral-28m, flowstate-r1.1, moirai2-11m, kairos-23m, timestral-5m, timestral-123m, timestral-209m. Buffer check: all buffers equal the base model's.
- **Adapters:** all LoRA and head-only adapters, all models. D14 intermediate checkpoints only if the storage table allows.
- **Storage ceiling 1.5 TB**; launch asserts estimate ≤ 1.5 TB and 1.5× estimate ≤ free space; drop D14 checkpoints first.
- Atomic: write to a temp dir, rename; `DONE` holds config, code and output hashes; a run without `DONE` is unfinished.

## Sealing (§9)
- Two roots: `results/sealed/unseen_dev/`, `results/sealed/holdout/`. Their test **targets are encrypted** at data build (separate keys; Coen holds them off the NAS). Runs on sealed entities need contexts only and write forecasts, never metrics.
- Status whitelist for any report: status, divergence flag, steps, wall time, validation loss, cap-hit flag, selected LR. Unit test: no test-metric column reachable from the report function.

## Execution (M7)
- Slurm array tasks run **fixed lists of whole cells** (seed-0 sweep → selection → seeds 1–2) and exit; no claiming or polling. Resubmits skip `DONE` runs, restart unfinished ones from step 0; ≤ 3 attempts per run, then flagged. Task worst-case runtime ≤ 0.7 × `--time`.
- **Denali:** `-p spot.p --qos=normal -A denali_datalab.a --exclude=denali-[11-16] --gres=gpu:1 --cpus-per-task=16 --mem=150G --time=<24h --requeue`, `--array=…%N`. Coen submits by hand from a one-line command the monitor writes; job IDs logged to the NAS. Denali login node: no Python, no long-running processes.
- **Environment:** one Apptainer `.sif` for both clusters; per-node cache on `/srv/disk00/$USER/tsfm-cache/` (Denali node-local; content-hash keys; `flock`; verify; `READY`; purge-safe; `touch` on use), also models, datasets, code release, compile caches.
- **Monitor** (lead session on markov-2, NAS files only, ~60 s NFS lag tolerated): heartbeats, start/end and SIGTERM records, stale/ended-with-unfinished alarms, divergence/fp32/OOM, 3rd attempt, throughput vs 01-08, Denali spend vs $2k, NAS free space, cap-hit > 10% or LR-edge > 50% at ≥ 4096, non-identical duplicates. Alerts via push notification with a copy-paste fix. Daily status-only report.
- Hardware table: decided last (proposal: Chronos-2 and Toto-2 families on markov-2, the rest on Denali; bridge cells timestral-123m on both).

## Automated checks the code must support (§13.1, §14)
Each run writes hashes of its train-index, validation and test sets. Manifest test per (dataset, seed): prefix nesting across budgets; max training target index < validation start; no unseen entity in train/validation; one test hash per dataset across clusters; one draw hash across models; draw hashes distinct across seeds; sampler-stream hashes distinct across seeds. Packed vs unpacked bit-identical; duplicate completions bit-identical.

## M10 (12-16 23:16; contracts schema 2, see CONTRACTS §4, §4a)
- **Forecasts:** float16 of q / s_w + float32 s_w `[n]` (`.scale.npy`), s_w = max |q| per window over levels and steps (1 if 0); never the loss scale. No separate deployed file; diverged runs write no forecasts. L1 ZS rows = union of seeds 0–2 draws at the largest run budget, sorted by pool id.
- **ΔW/adapters:** staged on node-local disk, never in run dirs; after selection only the selected LR (seed 0) + seeds 1–2/replacements move to NAS `results/deltaw/`, `results/adapters/` (own MANIFEST). No head-only ΔW. Full-FT ΔW fp32, Part 2 models, 4096/32768. **D14 checkpoints off.** Storage not binding; 1.5 TB ceiling and 1.5× assertion stand.
- **fp32:** the bf16 cell stops; `results/superseded/<model>__<dataset>__<method>.json` marks the triple; `fp32_followup` cells rerun every budget of it; analysis uses fp32 (and fp32 ZS) for that triple.
- **Other:** `HF_HUB_CACHE=${HF_HOME}`; writers set `schema_version`; replacement seeds 3–4 own draws; `test_unsampled` not encrypted (blocked in analysis until `dev-AB-final`); micro-batch 32 for training, eval batch per (model, C) from an OOM probe (FlowState 32); FlowState scale factor = pilot's for `S`, same rule for `3T`/`B`; LR range test text = the repo procedure (m4_hourly, 140 steps, 1e-6→10, 1.5× EMA); data deviations 1–8 accepted, C rule literal.
- **Early start:** markov-2 grid starts before 12-18 after a training-protocol freeze tag; the rest freezes 12-18. `configs/roster.yaml` is owned by the lead.

## Where the rest lives
Statistics, hypotheses, signals, recalibration, Part 2 analysis: spec §6–§12 (not needed for the training code). Pointers: §4.2 adapter table (+ M8), §6.5 recalibration, §7.0 reference corpus, §12.6 C7a, §13 checks, §14 gates.