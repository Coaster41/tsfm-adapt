# Protocol v6: merged spec for Parts 1 and 2 (companion to `research-plan-v6.md`)
 
Supersedes `protocol-v5.md` (archived; the definitions v6 still takes from v4/v5 are collected in `archive-reference-index.md`). Applies `decisions-since-v5.md` §A–§G: the post-v5 decisions, the pilot decisions, and the round-4 approvals (D-R4-1 to D-R4-18 as approved; R4-E1–E38 as a batch).
 
**Labels:**
- **[decided]** approved by Coen;
- **[default]** proposed, to confirm before the stage-1 freeze;
- **[TBD]** must be filled before stage 1 (owner in brackets);
- **[diag]** set by the `diag4096` decision rules (§5.1);
- **[pending]** awaiting approval;
- **[v6]** changed from v5.
 
**Conventions:**
- Spec sections are §1–§15. Hypotheses are written "hyp. H4", "hyp. C7a".
- **[v6, R4-E27]** Pilot gates are renamed: G-audit (was C1), G-overfit (C2), G-TF (C3), G-parity (C4), G-determinism (C5), G-LR (C6), G-infra (A1–A8).
- R4-E / R4-C numbers refer to `review-round4/`.
 
---
 
## §1 Global rules [decided]
 
### 1.1 Development-only rule
- All confirmatory tests use the 25 real development datasets only. n per test is printed in the frozen Holm table (§8.6). The 25 development and 6 hold-out datasets are listed in `archive-reference-index.md` §2 until `data/datasets.csv` exists.
- **[v6, R4-E31]** One dataset-ID table (`data/datasets.csv`): ID, display name, domain, frequency, H, C, role (development / hold-out / synthetic control / exploratory), pilot status (seen / not seen). Display names in the paper come from this table only (e.g. `electricity_h` = "Electricity (hourly)"; `mitbih` = "ecg" in the pilot).
 
### 1.2 Seeding
- Every random choice uses `seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)`; libraries that need 32-bit seeds get `seed % 2**32`; Python `hash()` is never used.
- Before any draw, windows are ordered by (series_id, target_start).
 
| Purpose | Key |
|---|---|
| Budget draw | `{dataset}\|budget\|{seed}` |
| Unseen entities | `{dataset}\|unseen` |
| Validation subsample (checkpointing) | `{dataset}\|valsub` |
| Signal validation set | `{dataset}\|sigval` |
| Training sampler **[v6, R4-E2]** | `{model}\|{dataset}\|{method}\|{budget}\|{lr_mult}\|{seed}\|train`, with `lr_mult` the multiplier label (`m0.0625`, `m0.25`, `m1`, `m4`, `m16`), never a grid index |
| Adapter init, dropout, framework seed **[v6, R4-E25]** | `{model}\|{dataset}\|{method}\|{budget}\|{lr_mult}\|{seed}\|init` |
| LR range test | `{model}\|{method}\|{dataset}\|lrrange` |
| Test halves (hyp. H4) | `{dataset}\|split` |
| Shapley subsample | `{dataset}\|shapley` |
| Reference corpus | `refcorpus` |
| AutoARIMA subsample | `{dataset}\|arima` |
| Bootstrap / permutation | `{test_id}\|boot`, `{test_id}\|perm` |
| Test-entity bootstrap (SE_test) **[v6]** | `{model}\|{dataset}\|{method}\|{budget}\|setest` |
| Random direction (exploratory averaged update) | `{model}\|{dataset}\|randdir\|{k}` |
| Pooled donor draw (C7a) | `{model}\|{dataset}\|pooled` |
| Generic-data draw (C7a control) | `{model}\|generic` |
| Recalibration CV folds | `{model}\|{dataset}\|{seed}\|recal` |
 
### 1.3 Checkpoint IDs
- chronos2-28m, chronos2-120m, chronos2-synth;
- chronos3-25m, chronos3-46m, chronos3-156m;
- toto2-4m, toto2-22m, toto2-313m;
- timestral-5m, timestral-28m, timestral-123m, timestral-209m;
- flowstate-r1.1, moirai2-11m, **kairos-23m [v6]**, tirex2-83m, timesfm25-200m, timesfm3-331m.
- **[v6, R4-E9]** Checkpoint revision hashes are recorded in `configs/roster.yaml` at stage 1.
- log params always comes from the parameter count in the run record, never from the ID.
 
---
 
## §2 Metrics
 
### 2.1 MASE [default]
- **Season:** `mase_season` = GluonTS `get_seasonality(freq)`, printed into the frozen config. Non-calendar rates use m = 1.
- **Scale:** per (series, test window): the NaN-aware seasonal-naive MAE over the full history before that window's forecast start. If the history is < m + 1 points, use m = 1. If the scale is still 0, drop the window and count it.
- **Aggregation:** mean over (series, window, step) of |y − ŷ_0.5| / scale_{series, window}.
 
### 2.2 WQL [default]
- (1/9) Σ_τ [2 Σ ρ_τ(y, q_τ)] / Σ|y| over τ ∈ {0.1, …, 0.9}; numerator and denominator pooled over the dataset; NaN targets masked; other output levels interpolated linearly.
 
### 2.3 Calibration and shape
- **PCE:** mean over τ of |P̂(y ≤ q_τ) − τ|; ties count as ≤. **[TBD: Coen to confirm]**
- **Signed interval ECE:** mean of (coverage − nominal) over the 10–90, 20–80, 30–70 and 40–60 intervals, plus per-level values.
- **SIW:** mean of (q0.9 − q0.1) / s, with s = max(mean|y_ctx|, 0.1 × pool mean |y|); analysed as log(SIW + 1e-6). **[TBD: Coen to confirm]**
- **Flatness:** std of the median forecast / std of the last min(C, 4H) context points; zero-std windows dropped and counted; analysed as log(flatness + 1e-3).
 
### 2.4 Validation loss
- Pinball over the model's own quantile levels, used **within** a model only.
- **[v6, R4-E30]** Per-window scale: the formula the code uses is stated in the frozen config and must match the pilot fix: max(mean|y_ctx observed|, 0.1 × mean|target|) **[TBD: coding session to confirm which, and align SIW's s with it or state the difference]**. Windows with no observed context get zero weight.
- Every cross-model choice uses common-level WQL (and MASE for MASE regret).
 
### 2.5 Aggregation
- Dataset-level metric → log → per-seed g → mean over seeds.
 
### 2.6 Uncertainty of a cell's gain, and the practical floor [v6, decided, R4-E3, D-R4-5]
- **SE_seed(dataset, budget, method):** the seed SD of g, pooled across models within (dataset, budget, **method**), on the evaluation set in use, ÷ √(number of seeds averaged): √3 for the 3-seed mean, √2 for seeds 1–2. In the main grid it includes draw noise (each seed has its own draw); in the pilot it did not.
- **SE_test:** paired bootstrap SE of the cell's g, resampling test **entities** (B = 500, key `setest`); for datasets with one entity, resample test windows in blocks. ZS and FT use the same resample.
- **SE_tot** = √(SE_seed² + SE_test²). Differences use √(SE_tot,a² + SE_tot,b²).
- **Practical floor** δ = 0.01 log points (justified by the pilot's maximum LR-grid regret, 0.98%).
- **Gain cell:** g > max(2·SE_tot, 2δ) (so at least 0.02).
- **[v6.1, decided, G3] Part 2 eligibility is decided on validation, not test:** a cell is gain-eligible for Family C and the ladder if its **validation** gain (mean of seeds 1–2, on validation windows outside `valsub` where they exist, else the full validation split) exceeds 0.02. This removes the winner's curse of selecting and evaluating on the same test windows.
- **[v6.1, decided, G3] Seed SD by shrinkage:** each cell's seed variance is shrunk toward the median seed variance of its (dataset, budget, method) group: s²_shrunk = (2·s²_cell + k·s²_median) / (2 + k), k = 4, instead of one pooled value for all models. SE_seed uses s_shrunk.
- **Harm cell (C6) [v6.1, decided, G3]:** g_MASE < −max(2·SE_tot, 2δ) (symmetric with the gain cell: at least −0.02).
- **Crossing (§8.1):** both |differences| > max(2·SE_diff,tot, δ).
- Ratios (ladder fractions, retained ratios) are reported as **ratios of sums over cells** with a dataset-cluster bootstrap, never as means of per-cell ratios.
- The pilot's "above noise" definition (|mean| > 2 × the cell's own seed SD) is retired; it is reported once for continuity.
 
---
 
## §3 Splits, horizons, windows, draws
 
### 3.1 Splits [decided]
- Per series: **test** = last w·H points, w = min(max(1, ⌈0.1·min_len / H⌉), 20); **validation** = the previous w·H points; **pool** = everything earlier, **starting at the series' first observed value [v6, R4-E30]**.
- M4 uses its own H and one window. The test split is fixed across seeds and never overlaps training.
- On unseen-eligible datasets, the primary test split = test windows of non-unseen entities only.
- Validation subsample for checkpointing: ≤ 512 windows (key `valsub`). Signal validation set: ≤ 4,096 windows (key `sigval`).
 
### 3.2 Horizons [decided]
| Frequency | H |
|---|---|
| M | 12 |
| W | 8 |
| D/B | 30 |
| H and sub-hourly | 48 |
| S / physiological | 60 |
| M4 | own H |
 
Assert at load time that every model forecasts H in a single pass.
 
### 3.3 Context
- Frozen per-dataset table: C = 2048 if ≥ 4,096 windows have ≥ 2048 observed context points; else 512. C is computed on the full pool before unseen removal.
- If a model's maximum context is < C, use the model's maximum and record it as a covariate.
- Windows are stride 1, the target inside the pool, contexts left-padded with NaN. A training window needs ≥ min(C, H) observed context points. Pool size = the number of such windows.
 
### 3.4 Budget draws [decided]
- Levels {64, 512, 4096, 32768} training windows.
- Draw: `default_rng(seed).choice(n_pool, min(32768, n_pool), replace=False)`; budget b = its first b indices. Nested within a seed, different across seeds, shared by all models.
- b_eff = min(b, pool size); among duplicate capped levels keep the lowest nominal level; a dataset enters "at 4096" analyses only if b_eff ≥ 2048 (otherwise excluded and counted).
- **[v6, R4-E2]** The training protocol (§5.2) follows the **nominal** budget level.
 
### 3.5 Sampled-window log [decided]
Every run logs the training-sampler index stream up to the ft_effect step. From it: `windows_seen_distinct`, the coverage covariate, per-entity sampled-window counts.
 
### 3.6 Unseen, trained and unsampled entities [decided]
- **Entity:** household, sensor, item, record, run or subject; bottom level for hierarchical data.
- **Eligible:** ≥ 25 entities and pool after removal ≥ 32,768.
- **Groups:** `test_unseen` (⌈0.2·n⌉ entities, key `unseen`, removed from pool and validation); `test_trained(run)` (≥ 1 sampled window before the ft_effect step); `test_unsampled(run)` (in the pool, never sampled).
- **Length bias:** each trained entity is weighted by 1/π_e (probability of ≥ 1 sampled window given its share of pool windows and the number of draws). Pool-length tercile stratification is a sensitivity.
- ZS error for each group is recomputed on exactly that group's windows.
- **[v6, R4-E16] C4 coverage table, computed from the frozen draws before stage 1:** per eligible dataset × budget, the entity coverage of the draw and the sizes of the trained, unsampled and unseen groups.
  - Minimum group size for reporting `test_unsampled`: ≥ 20 entities and ≥ 100 windows.
  - Coverage filter: a (dataset, budget) qualifies for C4 if the entity coverage is ≥ 50% in every seed.
  - **If fewer than 8 datasets pass at 4096,** the 50% filter is dropped in favour of the 1/π_e weighting alone. Which applies is recorded in the frozen table.
- `scripts/unseen_eligibility.py` → `data/unseen_split.json`, frozen at stage 1.
- **[v6.1, G11]** The number of development datasets passing b_eff ≥ 2048 (per budget) and unseen-eligibility is frozen at stage 1 and printed in the Holm table.
 
### 3.7 Test halves for hyp. H4 [decided]
- Entities split into two halves, stratified by pool length (key `split`). With < 2 entities, split test windows by parity. With a single test window, exclude the dataset from the split-half statistic and count it.
 
---
 
## §4 Models and adapters
 
### 4.1 Run record [v6]
- counted trainable and total params; head share; LoRA-wrapped modules; dead params;
- precision and fp32-fallback flag;
- **[v6, R4-E19]** GPU model, hardware cluster, container image hash, torch/CUDA versions, attention kernel, packed or not, micro-batch;
- C used; the sampled-index log; config hash and code hash.
- **[v6.1, G9]** trainable-parameter fraction per method (LoRA r = 8 is a fixed-rank protocol, not capacity-matched), head parameter count and depth.
 
### 4.2 Adapter table
| Model | Head (= head-only set = G_head) | LoRA targets (r = 8, α = 16; ΔW = (α/r)·BA) | Notes |
|---|---|---|---|
| moirai2-11m | `out_proj` | encoder q/k/v/out + FFN fc1/fc_gate/fc2 | teacher forcing |
| chronos2-* | `output_patch_embedding` | time-attn q/k/v/o, group-attn v/o, FFN wi/wo | group-attn q/k dead; dropout 0.1 |
| chronos3-* | `output_patch_embedding` | as Chronos-2 | **exact (math) SDPA kernel in training [v6, decided]**; `cross_learning=False` |
| toto2-* | `output_head` | qkv `in_proj`, `out_proj`, SwiGLU fc1/fc2 | u-μP |
| timestral-* | `head.projection` | wQKV / wO / gate, w12 / w3 | 21 quantiles |
| tirex2-83m | `output_patch_embedding` | mLSTM in/out proj + SwiGLU | sLSTM gates not wrapped; variate mixer dead |
| timesfm25-200m | point + quantile projections | attn qkv/out + ff0/ff1 | |
| timesfm3-331m | `output_head` | seq-attn q/k/v/out, var-attn v/out, ff0/ff1 | RevIN hook |
| flowstate-r1.1 | **[TBD: fill from the pilot code, R4-E9]** | **[TBD]** | fp32 |
| kairos-23m | **[TBD: fill from the pilot code, R4-E9]** | **[TBD]** | 16/128 LoRA tensors structurally dead (decoder self-attn q/k); **full FT in fp32 throughout [v6]** |
 
- Dead parameters are derived from the gradient audit and diffed against this table.
- Final norms are in G_head only if head-only FT trains them. The head is not trained under LoRA; embeddings only in full FT.
- **[v6, R4-E9] chronos2-synth** passes G-audit, G-parity and G-determinism and gets its LR range test before stage 1.
 
### 4.3 Failure handling [v6, decided, R4-E17]
- **Divergence:** a non-finite loss or gradient, or validation loss > 1.5× step 0 for 3 consecutive evaluations.
- **fp32 fallback:** on the first non-finite loss **or gradient**, the run restarts from step 0 in fp32, once. If it recurs, the run is diverged.
- Each run's g uses the ZS at its own precision. If any seed-0 run of a (model, method, dataset) fell back to fp32, all runs of that (model, method, dataset) use fp32.
- A diverged LR is excluded from selection. If the selected LR diverges at seed 1 or 2, run replacement seeds (at most 2); the count is reported.
- **Failed (model, method) pair:** if every LR diverges on ≥ 50% of datasets, that method is removed for that model everywhere; failed cells count as harm in a sensitivity analysis.
 
---
 
## §5 Training and selection
 
### 5.1 LR rule and the `diag4096` decision rules [v6, decided]
**Range test (unchanged):** per (model, method), 100 steps, exponential from 1e-6 to 1e-1, at budget 4096 on the seed-0 draw, on Electricity, M5 and MIT-BIH; lr_div = the median of the three. Per dataset: loss on the training scale, bias-corrected EMA (β = 0.9), first 10 steps ignored; lr_div = the first LR at which the EMA exceeds 1.5× its running minimum (else 1e-1).
 
**Centre:** lr_div / 100. Multipliers per budget are in the §5.2 table.
 
**`diag4096` (pre-freeze diagnostic, ecg and nar_pos, seed 0; ecg read on validation quantities only).** Definitions: L(c, p) = best post-step-0 validation loss under cap c and patience p; r = L(c, p) / L(10000, no stop) − 1.
1. **Patience** (Arm C: 7 models × {LoRA, full} × ecg × 4096, no early stopping to 10,000): the smallest p ∈ {6, 12, 20} with median r ≤ 0.2% and 90th-percentile r ≤ 1.0% at cap 10,000.
2. **Step cap, per budget** (4096 from Arms A/C, 32768 from Arm B), at the chosen patience: the smallest c ∈ {2000, 5000, 10000} such that, for LoRA and for full FT on ecg, the cap-hit rate at the selected LR is ≤ 10%, median r ≤ 0.2% and p90 r ≤ 1.0%. If none qualifies, 10,000 with cap-hit rates reported. If the cost projection with 10,000 puts markov-2 above 8 days on 4 GPUs, 5,000, stated.
3. **LR grid at 4096, per method,** at the chosen cap and patience: add ×1/16 if > 30% of models have their 5-point argmin at ×1/16, or if the 90th-percentile validation-loss regret of {¼, 1, 4} exceeds 1% with the argmin on the low side. Mirror rule for ×16. Both → all five points. nar_pos is reported but does not enter the rule.
4. **Default** if results are late or ambiguous: {¼, 1, 4}, cap 5,000, patience 6.
 
The rule that fired for each decision is recorded in the frozen config. No changes after stage 1; edge-selection rates are reported per method and budget.
 
### 5.2 Training-protocol table [v6, decided, R4-E2]
Keyed on **nominal** budget × method.
 
| Budget | Method | LR multipliers | Step cap | Eval every | Patience (evals) | Runs per cell |
|---|---|---|---|---|---|---|
| 64 | all | {1/16, ¼, 1, 4} | 2,000 | 25, plus steps 2, 5, 10, 15, 20 | 6 | 6 |
| 512 | all | {1/16, ¼, 1, 4} | 2,000 | 25, plus steps 5, 10, 15, 20 | 6 | 6 |
| 4096 | head / LoRA / full | **[diag]** | **[diag]** | 25 | **[diag]** | 5–7 |
| 32768 | all | {¼, 1, 4} | **[diag]** | 25 | **[diag]** | 5 |
 
- Runs per cell = number of LRs at seed 0 + 2 (seeds 1 and 2 at the selected LR).
- **C7a pooled fine-tune and the generic-data control** use the 4096 full-FT row.
- **Budget-matched N-BEATS** uses the step cap and patience of its budget row; LR ∈ {1e-3, 3e-4} (§6.3).
- Loop (unchanged): AdamW, weight decay 0, gradient clip 1.0, bf16 (FlowState and Kairos full FT in fp32), batch 32 with a **fixed micro-batch per (model, method, C)** in the frozen config. Out-of-memory fails and requeues; it never adapts. Windows sampled with replacement from the seed's draw.
 
### 5.3 Checkpoints [decided]
```
eval at step 0 and every 25 steps on valsub (inference path), L_t = validation loss (§2.4)
deployed  = argmin over evaluated t (including 0)
ft_effect = argmin over evaluated t > 0
stop after `patience` evaluations without improving the best post-step-0 L, or at the step cap
```
- **[v6.1, decided, G5] Early evaluations are unconditional** at budgets 64 (steps 2, 5, 10, 15, 20) and 512 (steps 5, 10, 15, 20); patience is still counted on the 25-step grid. (At budget 64, step 25 is 12.5 passes over the data.) The budget-64 smoke arm is dropped.
 
### 5.4 Selection [decided]
- **LR:** the lowest ft_effect validation loss at seed 0.
- **Method (potential):** the lowest mean ft_effect validation loss over seeds 1–2 at each method's selected LR.
- **Tie-breaks:** lower LR, then the simpler method (head < LoRA < full).
- **Estimates:** primary the 3-seed mean; sensitivities (i) seeds 1–2 only, (ii) LR and method both from seed 0, estimate from seeds 1–2.
- **Isolation:** the selection function receives validation tables only.
 
### 5.5 Storage and run-time outputs [v6, decided, R4-E6, D14]
- **Forecasts written at run time** (float32, all output levels), for the ft_effect checkpoint (and deployed if different), for **every** test entity: primary test, `test_unseen` (into the encrypted sealed root, §9) and all pool entities' test windows; plus per-entity sampled counts.
  - Selected-LR runs at seeds 0–2, **and seed-0 runs at unselected LRs** (kept for fixed-LR and tuning-resolution sensitivities).
  - ZS forecasts once per (model, dataset, precision), on the same entity sets.
  - **L1 zero-shot forecasts on the training-draw windows**, for the recalibration fit. **[v6.1, G11]** Computed once per (model, dataset) on the **union of the three seeds' draw indices**, storing only the 9 common quantiles in float16.
- **ΔW** (`named_parameters()` difference, fp32): Part 2 models, ft_effect checkpoint, selected LR, budgets 4096 and 32768, all 3 seeds, all eligible development datasets. Buffer check: every buffer equals the base model's after FT; otherwise the model is excluded from C5/C7a until handled.
- **D14 [decided]:** all LoRA and head-only adapters (all 19 models); intermediate checkpoints (log-spaced, matched tier, budget 4096) if the storage budget allows; a frozen probe set of windows.
- **Storage table in bytes [TBD: coding session, before stage 1]** for all of the above plus sampled-index logs; pre-launch free-space assertion at 1.5× the estimate.
- **NAS hygiene:** per-run directories, write to a temporary directory then rename; per-cluster manifests merged later; a nightly copy of metrics off the NAS.
 
### 5.6 Hardware [v6, decided, R4-E19]
| Cluster | Models |
|---|---|
| markov-2 (8× A5000, shared; 4–8 usable) | chronos2-28m, chronos2-120m, chronos2-synth, chronos3-25m, chronos3-46m, toto2-4m, toto2-22m, timestral-5m, timestral-28m, timestral-123m, flowstate-r1.1, moirai2-11m, kairos-23m |
| Denali (RTX Pro 6000; submitted by hand) | chronos3-156m, toto2-313m, timestral-209m, tirex2-83m, timesfm25-200m, timesfm3-331m |
 
- One model = one hardware type for all its runs, ZS included. One container image for both clusters; cuDNN benchmark mode off.
- **Guard [v6.1, decided, G11]:** if the projection puts markov-2 above **7 days** on 4 GPUs, more models move to Denali before stage 1 (next: chronos2-120m, chronos2-synth, timestral-123m), rather than cutting a budget.
- **Bridge cells (launch gate, R4-E19):** timestral-123m × {ecg, electricity_h} × 3 methods × 4096 × 3 seeds on both GPU types. Pass if |Δg| ≤ 0.005 per cell and the mean signed Δg is within ±0.002. Packed vs unpacked on markov-2 must be bit-identical on one cell per model. (Coen's decision, G10: the hardware split is not treated as a confounder beyond this check.)
- G-parity and G-determinism are rerun on the Pro 6000 for every Denali model.
- Cost is reported in A5000-equivalent GPU-seconds, measured unpacked on one reference cell per model.
- Denali jobs are submitted on launch day as arrays with the resumable worker, budget 4096 first.
 
### 5.7 Resumable worker [v6, decided, R4-E20]
- A run writes to a temporary directory and renames on completion. It is finished only if `DONE` holds its config hash, code hash and output hashes.
- Claim files with host and job ID expire after 2× the expected runtime. At most 3 requeues, then the run is flagged.
- Unfinished runs restart from step 0, so results are bit-identical.
- Assert that the projected worst-case runtime (cap × seconds per step) is < 0.8 × the Slurm time limit, per model.
- If a run completes twice, the outputs must be bit-identical (a free determinism check).
- The agent may requeue but not edit code or config during the grid; any change needs Coen's sign-off, a tag and a deviation-log entry.
 
---
 
## §6 Reference baselines and recalibration
 
### 6.1 Season tables
- `mase_season` (§2.1) for MASE only. `model_season` (D → 7, W → 52, H → 24, when the series allows ≥ 2 periods) for AutoARIMA, MSTL, the ridge lags and D-season.
 
### 6.2 AutoARIMA
- statsforecast; season = model_season capped at 24 (MSTL + ARIMA above); context = C; ≤ 100 test windows (key `arima`); TSFMs reported on the same subset when compared.
 
### 6.3 N-BEATS
- **Budget-matched:** generic, input C, output H; LR ∈ {1e-3, 3e-4} on validation; same draws; cap and patience from its budget row (§5.2); MASE only.
- **N-BEATS-full:** full pool, early-stopped on an inner 10% split of the pool.
- NaN handling: contexts normalised, then NaN → 0.
 
### 6.4 Ridge-AR
- Lags L = min(C, max(24, 2·model_season)), capped at 256; multi-output to H; λ by forward-chaining CV within the pool.
 
### 6.5 Recalibration [decided; v6 fixes, R4-E23]
Operators act on quantile forecasts in normalised units. m = median forecast, h = horizon step, τ ∈ 9 common levels; outputs sorted per window afterwards.
- **R1, global:** q′_τ = m + b + s_side · (q_τ − m), s_lo for τ < 0.5, s_hi for τ > 0.5; 3 parameters by mean pinball.
- **R2, per step and level (primary):** q′_{h,τ} = m_h + b_h + s_{h,τ} · (q_{h,τ} − m_h); pinball plus a ridge penalty toward the R1 fit; λ from {0.01, 0.1, 1, 10} by 5-fold CV.
  - **[v6]** CV folds are **grouped by series**; with fewer than 5 series, contiguous time blocks with a gap of H.
  - **[v6]** If the fit has fewer than 10 windows per parameter, the λ grid extends to {…, 100, 1000}, so R2 can fall back to R1.
- **R3, context-conditional:** R2's shift plus log s = w·x, x = (log std of the last H context points / std of the whole context, log SIW of the ZS window, log mean|y_ctx|); ridge-fitted by pinball.
- **Isotonic level remapping:** sensitivity only.
- **Rung L1:** fitted on ZS forecasts on the windows of the same budget draw that fine-tuning trains on; g_recal = log err_ZS − log err_ZS,R2 on test, averaged over seeds. Reported for every budget, for R1 and R3 too, and **in absolute log points** as well as a share of the FT gain **[v6]**.
- **H-cal operators:** fitted on validation for both the ZS and the FT model. **[v6]** Where a dataset has validation windows outside `valsub`, fit on those (the FT checkpoint was chosen on `valsub`); record where this isn't possible.
 
---
 
## §7 Signals
Unchanged from v5 (archived): computed on the pool or the signal-validation windows, never on test; per-window z-normalisation with std floored at 0.1 × the dataset's median context std; estimates pooled over windows; unseen entities excluded.
 
| Signal | Definition |
|---|---|
| **D-noise** | min(1, 1 − R²_best), best = lowest-MSE of {N-BEATS-full, AutoARIMA, ridge-AR} on the signal-validation windows |
| **D-cx** | log(MSE_ridge / MSE_best) ≥ 0, on the same windows |
| **D-drift** | log(MSE_val / MSE_poolCV) for the ridge-AR; forward-chaining folds with a gap of L + H; fallback two expanding folds at 60% / 80% |
| **D-atyp** | catch22 on the **last 2,048 pool points** of each series (z-scored; series with < 64 pool points excluded and counted), robust-scaled with reference statistics; median over series of the mean distance to the 10 nearest reference-corpus series |
| **P1** | the model's zero-shot error on the dataset's validation split: log MASE_ZS and log WQL_ZS |
| **P2** | contamination codes N = 0, S = 1, T/Y = 2; "?" excluded; exploratory if the informative count < 30 |
| **P3** | ridge R² from the last L normalised lags to the ZS median error vector, on extra ZS forecasts at the end of the pool (≥ 8 origins) |
| **P-SIW** | log SIW of the ZS forecasts on validation |
| **P5a** | ridge from the input of the first G_head module to the normalised target; P5a = log MASE_ZS − log MASE_ridge |
| Exploratory | D-shift, D-season, D-entropy, complexity, D-disagree, P4, P6, P8, shift-dial dose-response (definitions in `archive-reference-index.md` §1) |
 
### 7.0 Reference corpus [v6.1, decided, G2; definition restored from v5]
- **Content:** 5,000 univariate series (key `refcorpus`) sampled from GIFT-Eval-Pretrain + chronos_datasets, **excluding every study dataset** (25 development, 6 hold-out, synthetic, dysts).
- **Frozen manifest** `data/refcorpus.csv`: source dataset, series ID, frequency, length, sampling weight. Frequency mix and the sampling rule are printed.
- **Disjointness assertion** (launch gate): no series, and no source dataset, shared with the 31 study datasets.
- **Per-family exposure codes:** for each model family, whether its pretraining corpus includes the reference corpus's sources (most do). This is intended: the generic-data control (§12.6 control 1) fine-tunes on data that carries no new information, so it measures adaptation to the protocol.
- **Used by:** D-atyp, the generic-data control, forgetting.
 
### 7.1 Synthetic signal validation (before stage 1) [decided]
- nar_pos grid: f = (1 − λ)·linear AR + λ·tanh MLP, λ ∈ {0, 0.5, 1}, × noise σ ∈ {0.1, 0.3, 1.0}, plus white noise.
- D-noise passes if monotone in σ with variation across λ < 25% of its σ range. D-cx passes if monotone in λ at each σ, < 0.05 on white noise and at λ = 0, and |Spearman ρ| with D-noise across real development datasets < 0.8. A failing measure becomes exploratory.
 
---
 
## §8 Statistical models: Part 1
 
### 8.0 Conventions [v6, R4-E4]
- (1|f/m) = model nested in family. P1 always enters as within-dataset-centred + dataset mean (Mundlak).
- Software: R, lme4 / glmmTMB, Satterthwaite df. Binary models: `glmer` (bobyqa), Wald z.
- **Non-convergence or singular fit [v6]:** drop, in order, (1|dataset:seed) → any random slope → merge family into model. **A term that a row tests is never dropped.** A boundary estimate for a non-tested term is accepted and recorded, not treated as a failure. The model actually used is recorded.
 
### 8.1 Variance decomposition, hyp. H2–H4 [decided; v6 additions]
- **Model:**
  ```
  g ~ 1 + seed0 + (1|f/m) + (1|dataset) + (1|dataset:seed) + (1|f:dataset) + (1|m:dataset)
  ```
  glmmTMB with `dispformula = ~dataset`, seed-level rows, potential at 4096. Homoscedastic lme4 as a sensitivity.
- **[v6.1, decided, G6]** (1|f:dataset) added: checkpoints of one family share architecture and pretraining. σ²_f:d and σ²_m:d are reported separately and summed; **hyp. H4 tests the total interaction σ²_f:d + σ²_m:d**, and H4(ii)'s permutation preserves family structure as a sensitivity.
- **[v6.1, G6] Test-window noise:** all seeds share the test windows, so finite-test noise sits inside the interaction terms. The reported interaction SD is corrected using the cross-half covariance (half 1/seed 1 vs half 2/seed 2), with the uncorrected value beside it. H4(ii) already guards the inference.
- **Shares:** model share = σ²_family + σ²_model (the H2–H3 denominator) **[v6, R4-E4]**. σ²_dataset:seed is reported as shared draw noise. Shares also as SDs in log points.
- **Hyp. H2–H3:** log(σ²_dataset / (σ²_family + σ²_model)) > 0, parametric bootstrap (B ≥ 1,000); two-way bootstrap with relabelled duplicate levels as a sensitivity.
- **Hyp. H4 (composite, p = max):** (i) parametric-bootstrap LRT of σ²_m:d from the heteroscedastic fit; (ii) cross-seed split-half (half 1/seed 1 vs half 2/seed 2 and the swap; double-centred residuals; mean of the two Spearman correlations; permutation of model labels within dataset, ≥ 10,000, key `perm`). Per-method sensitivity: LoRA only, full only.
- **[v6, R4-E10] Read alongside H4:**
  - σ_m:d in log points with a bootstrap CI, and its ratios to σ_model and σ_dataset;
  - a **tuning-resolution floor**: the SD across cells of g(selected LR) − g(adjacent LR) at seed 0;
  - a fixed-LR sensitivity: the decomposition at the centre LR, seed 0 only;
  - "practically relevant interaction" requires σ_m:d > the tuning-resolution floor **and** > 0.5·σ_model.
- **[v6, D-R4-4] Interaction explained by ZS error (descriptive, headline):** refit the model adding P1 (Mundlak); report the share of σ²_m:d removed, and σ_dataset vs σ_model + σ_m:d in log points.
- **Crossings:** descriptive, using the §2.6 rule.
- **Sensitivities:** one checkpoint per family; leave-one-family-out and leave-one-domain-out shares **[v6]**.
- **[v6.1, decided, G8] Contamination sensitivities for H2–H3 and H4:** (i) P2 added (Mundlak); (ii) uncontaminated (N-coded) pairs only. The "?" missingness rate per family is reported in `data/contamination.csv`. Label-free exposure diagnostic: g(chronos2-synth) − g(chronos2-120m) per dataset.
- **[v6.1, decided, G12] Context sensitivity:** models whose maximum context is < 2048 are listed in §4.2; H2–H4 and H-conv are re-estimated on C = 512 datasets only.
 
### 8.2 Profile
- Intrinsic adaptability a_m from g ~ P1 + (1|f/m) + (1|dataset); consistency from the m:d BLUPs.
 
### 8.3 Carry-over and compression, hyp. H-conv [v6.1, decided, G1]
- **Three quantities** within dataset, across models (X = log ZS test error, Y = log FT test error):
  - **β** (headline): the slope of Y on X, how much of a model's zero-shot standing carries over after fine-tuning;
  - **κ** = SD(Y) / SD(X): whether the spread between models shrinks (**compression**);
  - **r** = Corr(X, Y): whether the ranking survives (**reshuffling**). β = r · κ.
- **Wording rule:** the paper says fine-tuning "compresses" differences only if κ < 1, and "reshuffles" the ranking only if r < 1. β alone carries neither word.
- **Rows:** one per (model, dataset), per method, at 4096 (primary) and 32768 (secondary).
- **Estimator [default, G1]: split-half cross-covariances.** Superscripts 1, 2 = test half 1 (§3.7) with seed 1, and test half 2 with seed 2; noise is independent across the two, so it cancels:
  - β = [Cov_d(Y¹, X²) + Cov_d(Y², X¹)] / [2·Cov_d(X¹, X²)];
  - κ = √( Cov_d(Y¹, Y²) / Cov_d(X¹, X²) );
  - r = [Cov_d(Y¹, X²) + Cov_d(Y², X¹)] / [2·√(Cov_d(X¹, X²)·Cov_d(Y¹, Y²))].
  - Pooled across datasets as ratios of sums of within-dataset covariances (primary); the median of per-dataset values as a sensitivity (per-dataset ratios are unstable when models are nearly tied).
  - Datasets with a single test window or < 2 entities use the parity split (§3.7) or are excluded and counted.
- **Inference:** cluster bootstrap over **datasets** (B as in §8.6); family-level jackknife as a sensitivity (only 9 families, too few for a cluster bootstrap).
- **Holm rows (MASE and WQL):** (a) β_full < 1; (b) β_full − β_head < 0, from the same resamples.
- **Reading bands for β (stated in advance):** upper CI < 0.5 "strong"; point estimate 0.5–0.9 with CI below 1 "partial"; CI containing 1 "none"; CI above 1 "widening". The same bands are reported for κ, which decides whether "compression" is said.
- **Heterogeneity:** per-dataset β, κ and r with CIs; the number of datasets in each band.
- **Sensitivities:**
  - the validation-instrument estimator β_IV = Σ_d cov_d(Y, P1_val) / Σ_d cov_d(X, P1_val), with P1_val on validation windows outside `valsub` where they exist;
  - the v5 disattenuated estimator (reliability pooled across datasets, floored at 0.5; v5 definition in `archive-reference-index.md` §2);
  - the test-ZS version (decisions §A8; biased toward 1 by shared test windows);
  - one checkpoint per family;
  - **uncontaminated pairs only** (N-coded), and with P2 as a covariate **[v6, D-R4-16]**;
  - cells that stopped on their own (no cap hit), with cap-hit share as a covariate.
- **Placebo (automated):** each estimator applied with Y := X must give β = κ = r = 1 within its CI; if not, report its bias.
- **Exploratory:** dysts in the compression figure; the floor proxy (best reference model).
 
### 8.4 Family A tests
| Test | Tag | Model / statistic | Direction |
|---|---|---|---|
| H1 | P | (a) ZS rank by validation ZS error; (b) constant ranking by seed-mean test error on the other §8.7 groups; (c) noise floor (seed-1 test choice scored on seed 2, plus the swap). Same oracle; paired bootstrap over §8.7 groups. Composite. **[v6]** (a) vs (b) is the informative comparison; (c) is a sanity bound | regret(a) < regret(b) and > regret(c) |
| H2–H3 | P | §8.1 | ratio > 0 |
| H-conv | P | §8.3 | (a) β < 1; (b) contrast < 0 |
| H4 | P | §8.1 composite | both hold |
| H6 | S | 1[g_MASE < 0] ~ log b_eff + method + (1\|f/m) + (1\|dataset) + (1\|m:dataset) + (0 + log b_eff \| dataset), glmer. MASE only; the deployed version reported with equal prominence. **[v6]** Also reported with harm = g < −δ | slope < 0 |
| Depth-a **[v6.1, G7]** | P | g_LoRA − g_head at 4096 ~ 1 + (1\|f/m) + (1\|dataset), seed-averaged; provenance "post-pilot, replicated on unseen datasets" | intercept > 0 |
| Depth-b **[v6.1, G7]** | P | Equivalence of full FT and LoRA at 4096: TOST with margin ±0.02 log points on g_full − g_LoRA, dataset-clustered (composite: both one-sided tests; p = max); same provenance | within ±0.02 |
| H-syn | S | (i) paired t (Wilcoxon sensitivity) of g(synth) − g(chronos2-120m) at 4096; (ii) gap ~ log b_eff + (1 + log b_eff \| dataset) | (i) > 0; (ii) slope < 0 |
| H-size | S | g ~ log params + family + P1 (Mundlak) + (1\|model) + (1\|dataset), ladder families | two-sided |
| H-method | S | d = g_full − g_constrained (validation-selected); d ~ log b_eff × log params + family × log b_eff + (1 + log b_eff \| model) + (1\|dataset) + (1\|model:dataset), covariates centred. Rows: main effect of log b_eff, and the interaction | both > 0 |
 
**[v6, R4-E11, D-R4-9] Reported with H-method and the depth rows (outside Holm):**
- the selection frequency of head-only vs LoRA as "constrained";
- a sensitivity on cells where neither method hit the step cap;
- **head-only share** (headline descriptive): median over cells at 4096 of g_head / max(g_LoRA, g_full), dataset-cluster bootstrap CI; also at 32768;
- the trainable-parameter fraction of LoRA per model (§4.1), to separate "rank 8 is too small for large models" from a size effect.
 
**[v6.1, decided, G7] H-cal is descriptive** (no Holm row): S = log WQL_ZS,R − log WQL_FT,R and C = (log WQL_ZS − log WQL_ZS,R) − (log WQL_FT − log WQL_FT,R), so g_WQL = S + C; reported with (S − C) ~ 1 + (1|f/m) + (1|dataset) and S split into a median part and a spread part. The L1 rung fraction carries the calibration story.
 
**[v6, R4-E12] Common-protocol sensitivity for H6 and H-method:** the sub-grid {¼, 1, 4} at every budget, seed 0 only, with the cap emulated at 2,000 from the logged curves.
 
### 8.5 Family B tests [decided; v6: D12 applied]
- **Form:** outcome ~ P1 + signal + (1|f/m) + (1|dataset); z-scored; one-sided. Pair-level signals (P2, P3, P-SIW, P5a) use the Mundlak split; the within coefficient is tested.
 
| Test | Level | Outcome | Sign |
|---|---|---|---|
| D-noise | dataset | potential g at 4096 | − |
| D-cx | dataset | potential g at 4096 | + |
| D-drift | dataset | potential g at 4096 | − |
| D-atyp | dataset | potential g at 4096 | + |
| I1 **[v6: moved to dataset-level]** | dataset | c = g_full − ½(g_head + g_LoRA); c ~ P1 + D-noise + (1\|f/m) + (1\|dataset) | − |
| P2 | pair | potential g at 4096 | − |
| P3 | pair | potential g at 4096 | + |
| P-SIW | pair | potential g at 4096 | + |
| P5a | pair | head-only g at 4096 | + |
| I-conf | pair | potential g; P-SIW and P1 (Mundlak) + their within-dataset product | − (interaction) |
 
- **Shared-noise robustness:** outcome −log err_FT with log err_ZS(test) as a covariate.
- **Contamination covariate (D10, sensitivity):** the share of the roster that saw the dataset, added to the dataset-level models.
- **Main text:** ≤ 3 signals as effect sizes with MDEs.
 
### 8.6 Multiplicity [v6, decided]
- **Frozen table:** one row per p-value: test ID, tag (primary/secondary), metric, outcome, formula, coefficient, direction, sidedness, n, **provenance** (direction fixed pre-pilot in v4 / post-pilot / post-pilot informed).
- **Composites:** one row, p = max.
- **Holm families [v6.1, G6]:** A-primary; A-secondary; B-dataset; B-pair; C. Each pooled over MASE and WQL.
- **Claim rule:** significant in ≥ 1 metric, same sign in the other; single-metric tests (H6, C6) exempt.
- **Bootstrap size [v6.1, G6]:** B = 2,000 for every bootstrap p; extended to B = 10,000 for any row whose p is within a factor of 2 of its Holm threshold (preregistered sequential rule; parametric refits of mixed models are expensive).
- **Leave-out sensitivity:** every confirmatory row is re-estimated without ecg and electricity_h; the n = 23 p-value is printed beside the primary one, and the claim requires the same sign there.
- **Expected rows [v6.1]:** A-primary = H1 2 + H2–H3 2 + H-conv 4 + H4 2 + Depth-a 2 + Depth-b 2 = **14**; A-secondary = H6 1 + H-syn 4 + H-size 2 + H-method 4 = **11**; B-dataset = 5 tests × 2 = **10**; B-pair = 5 tests × 2 = **10**; C = C4 2 + C5 2 + C6 1 + C7a 3 tests × 2 = **11**.
- Main-text scope is not fixed by this table; primary/secondary only sets the Holm families.
- The table, the B split and the families are frozen at stage 1 after the pre-freeze demotions, and are not changed after p-values are seen.
- Bootstrap p = (1 + #null-side) / (B + 1).
 
### 8.7 Selection rules and prediction model
- **Rows:** (model, dataset) pairs at potential 4096, seed-averaged. Lasso only: λ by inner grouped CV; 200 bootstrap fits for selection frequencies. CV groups: leave-one-dataset-out, with {IMOS ×2} and {M4 ×2} grouped. Hold-out: one final evaluation.
- **Rules:** ZS rank; constant ranking; lasso; TEMPLATE; LogME and Linear-MSE; k-step probe (L_50 / L_0 at the centre LR, each method); learning-curve extrapolation (64 and 512 → 4096); cost-aware top-k (k ∈ {2, 3, 5}). **TimeTic dropped [v6].** TEMPLATE, LogME and Linear-MSE as defined in `archive-reference-index.md` §2.
- **Reported:** cost per rule in A5000-equivalent GPU-seconds.
 
### 8.8 Power / MDE [v6]
- Simulated from variance components: the pilot's training-noise SD plus the **draw-noise estimate** from the main grid's validation losses (first days; seeds 1–2 vs seed 0 draws), with test-window noise from SE_test on validation.
- A dataset-level signal whose detectable correlation with the dataset effect exceeds **0.7** becomes exploratory (D12). Demotions are applied before stage 2 and recorded.
 
---
 
## §9 Sealing [v6, R4-E21]
 
### 9.1 Two sealed roots
- `results/sealed/unseen_dev/`: development `test_unseen` and `test_unsampled` targets and metrics.
- `results/sealed/holdout/`: hold-out datasets.
 
### 9.2 Two-stage unseal, each logged once
- Tag `dev-AB-final` (Families A and B fixed) opens `unseen_dev` for C4.
- Tag `dev-analysis-final` (Family C fixed) opens `holdout`.
 
### 9.3 Enforcement [v6]
- Sealed test **targets are encrypted** (separate keys for the two roots). Coen holds the keys off the NAS and places each key only at its tag.
- Runs on sealed entities need contexts only; they write forecasts, never metrics.
- The permutation canary (§13.5) runs on the sealed roots.
 
### 9.4 Status whitelist
Status, divergence flag, steps, wall time, validation loss, cap-hit flag, selected LR. Nothing computed from test targets (sealed or not) before the stage-2 tag. The daily report is generated by a function restricted to these fields.
 
### 9.5 Freeze commits
- Stage 1: plan + spec hash, config hash, hold-out manifest hash, roster revision hashes.
- Stage 2: the analysis-code hash.
 
---
 
## §10 Contamination table
- **Source:** `dataset-candidates.md` §4, with Y* → Y, Mx → S, N† → N. Rows to add: Kairos (PreSTS; corpus not yet identified, see `archive-reference-index.md` §5), the Toto-2 sizes and Chronos-2-Synth (N).
- **[TBD: Coen reviews `data/contamination.csv` by 12-17.]** Frozen at stage 1.
- **Used for:** P2; the dataset-level exposure covariate (D10); the uncontaminated-pairs sensitivity of H-conv.
 
---
 
## §11 Synthetic and exploratory datasets [v6]
- **nar_pos:** positive control, **one configuration** (the pilot's) in the fine-tuning grid; the §7.1 λ × σ grid is used for signal validation only. **[default, R4-E35]** An exploratory "share of headroom closed" figure uses the pilot configuration's oracle.
- **dysts [v6]:** exploratory dataset in the fine-tuning grid, outside every confirmatory test; TiRex-2 flagged (dysts in its pretraining).
- **Shift dial (exploratory):** 5 shift levels (unchanged from v5; definition in `archive-reference-index.md` §1).
 
---
 
## §12 Part 2
 
### 12.1 Models and datasets
- **Models:** chronos2-28m, chronos3-25m, toto2-22m, timestral-28m, flowstate-r1.1, moirai2-11m, kairos-23m, timestral-5m, timestral-123m, timestral-209m.
- **Datasets:** C4, C5 and C7a use all unseen-eligible development datasets (≤ 21). C6 uses all development cells.
- **C4 scope [v6, R4-E6]:** Part 2 models, full FT and LoRA (confirmatory); all 19 models as a sensitivity.
- **Shapley subset (exploratory):** the deterministic search of v5 §12.1 (unchanged; reproduced in `archive-reference-index.md` §2); the **algorithm** is frozen at stage 1, its **output** at stage 2.
- **[v6, D-R4-13] Start:** pooled and generic fine-tunes and the ladder start as soon as the Part 2 models' 4096 full-FT cells exist.
 
### 12.2 Specificity ladder
- **Cells:** Part 2 models, full FT, budget 4096 (primary) and 32768 (secondary, equal prominence), on B's test windows.
- **Rungs:** L0 ZS; L1 recalibrated ZS (R2); L2 C7a pooled fine-tune; L3 g_unseen (C4); L4 g_trained.
- **[v6.1, G12] Exploratory rung L1.5:** the P3 ridge correction (lags → ZS error, already fitted on the pool, §7) applied to the ZS forecast and scored on test: does a linear residual model on frozen ZS forecasts close part of the gap without backprop?
- **Reporting:** each rung as a fraction of L4 (ratio of sums over gain cells, dataset-cluster CI); datasets ordered by the dataset-effect BLUP from §8.1.
- **Exploratory regressions** of rung fractions on D-atyp, D-noise, P-SIW, the contamination covariate, and **[pending] ZS MASE and ZS PCE** (prediction: recalibration catches up where ZS is accurate but miscalibrated).
- Rungs are "ordered, not additive".
- **Depth ladder (descriptive):** recalibration → head-only → LoRA → full FT on the same cells.
 
### 12.3 Gain-cell restriction [v6, R4-E3, R4-E18]
- **[v6.1, decided, G3]** Every Family C contrast uses only cells that are gain-eligible **on validation** (§2.6: validation gain > 0.02, mean of seeds 1–2). Test windows are used only for evaluation, so selection doesn't bias the contrasts.
- **[v6.1, decided, G3]** B's own gain g_BB in C5 and C7a = the 3-seed mean (seed 0 alone carries LR-selection optimism). C6 has no split.
- **Not evaluable** at 4096 if < 30% of cells or < 6 datasets qualify → tested at 32768 in the same Holm row, labelled. Kept and dropped counts reported.
 
### 12.4 Hyp. C4: series-specific vs dataset-level learning [decided]
- **Contrast:** Δ = g_unseen − 0.5·g_trained (length-bias weighted, §3.6).
- **Scope:** gain cells; full FT and LoRA; budgets passing the coverage filter (§3.6); development datasets only; after the `dev-AB-final` unseal.
- **Model** on seed-averaged rows, method and budget sum-coded:
  ```
  Δ ~ 1 + method + budget + (1|f/m) + (1|dataset) + (1|model:dataset)
  ```
- **Descriptive:** retained ratio (ratio of sums), g_unsampled, and C4 without ecg and electricity_h.
 
### 12.5 Hyp. C5 transfer and exploratory C3 [decided]
- **Transplant:** W_base + ΔW_A evaluated on B's test windows with B's context and horizon (full FT, seed 0, 4096; 32768 secondary).
- **Horizon coverage:** covered pairs (H_A ≥ H_B) primary; all pairs a sensitivity. **[v6, R4-E37]** Also reported by matched and unmatched context.
- **Test:** mean(g_{A→B} − 0.5·g_{B→B}) < 0 over gain-cell B; mixed model with (1|model) + (1|A) + (1|B); node bootstrap as a sensitivity.
- **C3 (exploratory):**
  ```
  g_{A→B} ~ g_{B→B} + catch22 distance + same_domain + |log(H_A / H_B)| + same_frequency + same_context + (1|A) + (1|B) + (1|model) + (1|model:A) + (1|model:B)
  ```
  Drop-one ΔR² for distance vs domain; MRQAP inference.
 
### 12.6 Hyp. C7a: generic correction by pooled fine-tune [v6, decided, R4-C8, R4-E24]
**Donor set D(B):** eligible development datasets, minus B, minus B's domain, minus B's 3 nearest datasets by catch22 distance. The number of donors per target is printed.
 
**Pooled fine-tune:**
- per Part 2 model and target B, full FT on a pooled draw of 4,096 windows from D(B) (key `pooled`), using the 4096 full-FT protocol row (§5.2);
- **horizon [v6.1, decided, G4]:** donors are trained at **their own horizon H_A**, as in C5; C7a is reported with horizon-covered targets (every donor H_A ≥ H_B) as primary and all targets as a sensitivity;
- **batches:** each batch comes from one donor, in a seeded round-robin over D(B); per-donor quota ⌊4096/|D|⌋, shortfalls redistributed evenly; each donor uses its own context C;
- early stopping on the pooled donor validation windows; LR chosen at seed 0; one seed;
- evaluated on B.
 
**Contrasts [v6.1, decided, G4: two rows added, none removed]** (one-sided, over gain-cell B, MASE and WQL):
- **C7a-half:** mean(g_pooled(B) − 0.5·g_BB) > 0 (pooled recovers more than half of B's gain; unchanged);
- **C7a-transplant:** mean(g_pooled(B) − (1/|D|) Σ_A g_{A→B}) > 0 (pooling beats the average single transplant: the shared-part mechanism of plan §0);
- **C7a-floor:** mean(g_pooled(B)) > 0.02 (the pooled model helps B at all).
- The recovered fraction Σ g_pooled / Σ g_BB is reported with a dataset-cluster CI.
**Inference:** per-(model, B) contrasts in a mixed model with (1|model) + (1|B); **the reported interval is a dataset jackknife** (dropping a dataset both as target and as donor).
**Symmetric reading:** from the 90% CI: "recovers" / "does not" / "inconclusive" (plan §4.3). The same reading is applied to C4 and C5.
 
**Controls kept with C7a:**
1. **Generic-data fine-tune:** per model, full FT on 4,096 reference-corpus windows (key `generic`), horizons sampled from the study's horizon set, 3 LRs on corpus validation, seed 0, evaluated on every B. If g_generic ≈ g_pooled, the shared part is read as protocol adaptation.
2. **Forecast averaging:** the mean of the donor-tuned models' quantile forecasts on B (from the C5 transplants).
4. **Mean of single transplants:** (1/|D|) Σ_A g_{A→B}.
9. **Plain leave-one-out donors** (all A ≠ B) as a sensitivity.
 
(Numbering kept from v5 for traceability; controls 3, 5–8 and 10 moved to §12.9.)
 
### 12.7 Hyp. C6: overconfidence [decided]
- **Model:** Δlog SIW ~ harm + method + log b_eff + (1|f/m) + (1|dataset) + (1|m:dataset).
- **Rows [v6]:** gain cells and harm cells by the §2.6 rules.
- **Test:** harm coefficient < 0. MASE only. Exploratory: Δ signed ECE.
 
### 12.8 Location, C1/C2 (exploratory) [decided]
- Groups G_embed; G_early, G_mid, G_late by ⌊3(i − 1)/L⌋; G_head. `configs/module_groups.yaml` (regex → group, unit-tested), frozen at stage 2.
- Shapley value function v(S) = −log err(W_base + Σ_{g∈S} ΔW_g) on 1,000 test windows (key `shapley`); exact over 5 players; clipping as in v5 (`archive-reference-index.md` §2).
- C1: (a) φ_head + φ_late − 0.5·g; (b) share − mass, on gain cells. C2: share_early ~ D-atyp; df = 8. Baseline: CKA drift.
 
### 12.9 Other exploratory [v6]
- **Averaged update (former hyp. C7b):** ΔW̄ = element-wise masked mean over A ∈ D(B) of ΔW_A (full FT, seed 0, 4096); output-position parameters averaged only over donors with a non-zero update there; α = 1, with controls: (3) random direction with matched per-group norms (5 draws, key `randdir`); (5) unit-normalised mean, with the participation ratio and per-group cosine matrix; (6) own update scaled by 1/|D|; (7) seed-soup gate; (8) forgetting tolerance (median single-update forgetting + 0.05); (10) α sweep {0.25, 0.5, 1, 2, 4}; plus the group-wise mean update. One mechanism figure; no p-values in any Holm table. If storage allows, the cosine between the selected pooled update, ΔW̄ and B's own update.
- **D6:** cross-model per-series gain correlation within a dataset, against the seed-to-seed ceiling.
- Forgetting on 1,000 reference-corpus series; the shape/calibration trajectory; the specific component ΔW_A − ΔW̄ (principal angles of the top-8 subspaces); the nar_pos headroom figure; dysts.
 
### 12.10 Dropped
- Neurons, LoRA-vs-full subspaces, fingerprints, the attention/MLP split.
- Medium/long horizons, the rollout subset, MoiraiX, Chronos-3 base/large, TimeTic.
- (dysts is no longer dropped: §11.)
 
---
 
## §13 Automated checks [decided; v6 additions]
 
**1. Splits, draws and seeds.** Every run writes hashes of its train-index, validation and test sets. A manifest test asserts, per (dataset, seed): prefix nesting across budgets; max training target index < validation start; no unseen entity in train or validation; one test hash per dataset (across both clusters); one draw hash across models. **[v6, R4-E25]** Draw hashes pairwise distinct across seeds per (dataset, budget); sampler-stream hashes distinct across seeds. Run on the pilot manifest before stage 1.
 
**2. Metrics and g.** An independent recompute script, written from this spec by a separate agent with no shared code, matches the pipeline to 1e-6 on all cells; ZS parity with GIFT-Eval on development data; a hand-computed toy case; g > 0 on nar_pos.
 
**3. Mixed models: simulated dry-run at pilot scale [v6, R4-E26].** Residual seed SD 0.002 plus the draw-noise estimate (§8.8), heteroscedastic by dataset; σ_dataset:seed ≈ 0 as one scenario; a planted tuning-resolution component of SD 0.005 at the cell level. Assertions:
- shares recovered within tolerance;
- under σ²_m:d = 0, the H4 composite rejects in ≤ 5% of ≥ 200 simulations; with a planted interaction, ≥ 80%;
- the §8.0 fallback never removes a tested term;
- H-conv placebo gives β = κ = r = 1; the split-half estimator recovers planted values (β 0.6 from κ 0.8 × r 0.75) within ±0.1 at n = 19 × 25;
- the gain-cell rule keeps the planted set of cells; ladder ratios are finite on simulated cells near the floor.
 
**4. Weight arithmetic.** v(∅) = err_ZS and v(N) = err_FT on the same windows to 1e-3 relative; Σφ = v(N) − v(∅) to 1e-6; base-weight checksum restored after each coalition; |D|·ΔW̄ consistent with Σ_{A∈D} ΔW_A under the mask; α = 0 reproduces ZS; buffers unchanged; recalibration with identity parameters reproduces ZS.
 
**5. Selection isolation.** A replay test recomputes every selection from the logged validation curves. A canary permutes all test metrics and asserts that no selection, checkpoint, signal or recalibration fit changes; the same canary on the sealed roots. **[v6]** A unit test fails if a test-metric column is reachable from the daily report function.
 
**6. Training adequacy (daily, validation only) [v6, R4-E1].** Per (model, method, budget): cap-hit rate, LR-edge rate, and the relative validation-loss change over the last patience window. Alarm if the cap-hit rate exceeds 10% or the edge rate exceeds 50% in any (model, method) at ≥ 4096.
 
**7. Hardware and resume [v6].** Bridge cells (§5.6); packed vs unpacked bit-identity; micro-batch, image hash and kernel equal to the frozen config in every run record; duplicate completions identical.
 
---
 
## §14 Launch gates (12-18 → 12-19) [v6]
Not part of the frozen text's claims; all must pass before the grid starts.
1. **Data audit on all 25 development datasets** (plus hold-out inputs and dysts): scale/NaN audits; leading-NaN share; zero-loss-weight window share (< 1%); zero-scale MASE windows; exact train/test duplicate targets; C and b_eff tables recomputed from the post-fix pool and diffed against the frozen ones; §13.1 manifest asserts. **[v6.1, G9]** Also: WQL amplitude concentration (share of Σ|y| in the top 5% of series; descriptive, since MASE is already per-series scaled) and the offset ratio mean|y_ctx| / std(y_ctx) per dataset; if any dataset exceeds ~10, flag it to Coen before launch (the loss scale weakens gradients there).
2. **Smoke pass on all datasets on both clusters:** ZS plus ~50 steps of one small model per dataset × budget; loss and status only. Includes a kill-and-requeue test of a packed job (bit-identical results) and the chronos2-synth gates.
3. Reference-corpus disjointness assertion (§7.0).
4. Bridge cells, container test and packing determinism (§5.6).
5. Seed-distinctness assertions on the pilot manifest (§13.1).
6. Storage free-space assertion (§5.5).
7. Denali arrays prepared and submitted on launch day.
 
## §15 Disclosure [v6, R4-E7]
The preregistration includes the disclosure section of plan §6.1 and the predictions table of plan §6.2, with dates. In particular:
- ecg and electricity_h are development datasets seen in the pilot (512 and 32768, all 18 models, test metrics);
- `diag4096` decisions used validation quantities only for ecg; any ecg test number at 4096 that was viewed is listed;
- dysts was used in the pilot and is re-added as exploratory;
- the LR range-test datasets are development datasets;
- the hypotheses and thesis changed after the pilot as listed in plan §6.1.
 
---
 
## Changelog
- 2026-12-14 (late): v6.1, applying the Gemini review as approved (`review-round4-gemini-assessment.md`):
  - H-conv: β stays the headline; κ (spread) and r (ranking) reported with a wording rule; split-half estimator [default]; dataset-cluster bootstrap; validation-IV as a sensitivity.
  - Reference corpus definition restored, with manifest, disjointness assertion and exposure codes.
  - Part 2 eligibility on validation gain.
  - Early evaluations unconditional at budgets 64/512; budget-64 smoke arm dropped.
  - (1|f:dataset) in §8.1; test-noise-corrected interaction SD; A-primary/A-secondary Holm families; sequential bootstrap size.
  - Depth-a/Depth-b as A-primary rows; H-cal descriptive.
  - Contamination and context sensitivities for H2–H4; L1.5 rung; L1 storage; frozen eligibility counts; 7-day guard moves models to Denali; trainable-fraction logging; amplitude and offset audits (act only if a dataset is extreme).
  - G3: shrunk seed SD, symmetric ±0.02 harm floor, 3-seed g_BB.
  - G4: two C7a rows added (beats the average single transplant; > 0.02), the "> half" row kept; donors at their own horizon. Family C = 11 rows.
  - G10: no hardware changes beyond the bridge cells already approved.
- 2026-12-14: v6.
  - **Applied post-v5 decisions:** TimeTic dropped; D6 (descriptive); D10 (sensitivity); D12 (≤ 3 signals in the main text, B split 10 + 10 with I1 dataset-level, MDE threshold 0.7); D13 rejected; D14; H-conv test-ZS version; pilot decisions (LR grid by budget, step cap, cadence, hardware split, Chronos-3 math kernel, data audit, resumable worker, electricity_h relabelled).
  - **Round 4:** thesis reworded; H-conv as an IV estimand with reading bands; practical floor and SE_tot; C7b to exploratory (Family C = 7 rows); C7a horizon, batching and jackknife; symmetric readings; H-method TOST and head-only share; primary/secondary tags; provenance column and leave-out sensitivity; two-stage freeze; `diag4096` decision rules; one protocol table; singular-fit fallback fixed; run-time forecasts for all entities; hardware table, bridge cells, encrypted sealing, resumable-worker rules; seeding keys; dry-run at pilot scale; dysts re-added as exploratory; launch gates; disclosure.
  - **Still [TBD]/[diag]/[pending]:** `diag4096` outcomes (§5.1–5.2); FlowState/Kairos adapter rows; loss-scale formula confirmation; PCE/SIW confirmation; contamination table review; storage table; ZS MASE/PCE covariates in the exploratory rung regression.
 