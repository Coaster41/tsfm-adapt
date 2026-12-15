# Protocol v5: merged spec for Parts 1 and 2 (companion to `research-plan-v5.md`)
 
Supersedes `protocol-v4.md`. Applies the round-3 approvals: D1, D2 (option 2, fitted on the training draw), D3 (minimum set), D4, D5, D7, D-cx option (a), the blocking fixes R3-E1–E8 and the batch R3-E9–E46.
 
**Labels:**
- **[decided]** approved by Coen;
- **[default]** proposed, to confirm before the freeze;
- **[TBD]** must be decided (owner in brackets);
- **[pending]** awaiting approval.
 
**Conventions [R3-E33]:**
- Spec sections are **§1–§13**.
- Hypotheses are written "hyp. H4", "hyp. C7a".
- Pilot gates are G1–G6.
- R3-E numbers refer to `review-round3/implementation-review.md`.
 
---
 
## §1 Global rules [decided]
 
### 1.1 Development-only rule
- All confirmatory tests use the 25 real development datasets only.
- n per test is printed in the frozen Holm table (see §3.4).
 
### 1.2 Seeding [R3-E30]
- Every random choice uses `seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)`.
- Libraries that need 32-bit seeds get `seed % 2**32`.
- Python `hash()` is never used.
- Before any draw, windows are ordered by (series_id, target_start).
 
| Purpose | Key |
|---|---|
| Budget draw | `{dataset}\|budget\|{seed}` |
| Unseen entities | `{dataset}\|unseen` |
| Validation subsample (checkpointing) | `{dataset}\|valsub` |
| Signal validation set | `{dataset}\|sigval` |
| Training sampler | `{model}\|{dataset}\|{method}\|{budget}\|{lr_idx}\|{seed}\|train` |
| LR range test | `{model}\|{method}\|{dataset}\|lrrange` |
| Test halves (hyp. H4) | `{dataset}\|split` |
| Shapley subsample | `{dataset}\|shapley` |
| Reference corpus | `refcorpus` |
| AutoARIMA subsample | `{dataset}\|arima` |
| Bootstrap / permutation | `{test_id}\|boot`, `{test_id}\|perm` |
| Random direction (C7) | `{model}\|{dataset}\|randdir\|{k}` |
| Pooled donor draw (C7a) | `{model}\|{dataset}\|pooled` |
| Generic-data draw (C7 control) | `{model}\|generic` |
| Recalibration CV folds | `{model}\|{dataset}\|{seed}\|recal` |
 
### 1.3 Checkpoint IDs
- chronos2-28m, chronos2-120m, chronos2-synth;
- chronos3-25m, chronos3-46m, chronos3-156m;
- toto2-4m, toto2-22m, toto2-313m;
- timestral-5m, timestral-28m, timestral-123m, timestral-209m;
- flowstate-r1.1, moirai2-11m, kairos-{size **[TBD]**}, tirex2-83m, timesfm25-200m, timesfm3-331m.
 
log params always comes from the parameter count in the run record, never from the ID (R3-E35).
 
---
 
## §2 Metrics [default unless marked]
 
### 2.1 MASE
- **Season:** `mase_season` = GluonTS `get_seasonality(freq)`, printed into the frozen config. Non-calendar rates use m = 1.
- **Scale [R3-E20]:** per (series, test window): the NaN-aware seasonal-naive MAE over the full history before that window's forecast start. If the history is < m + 1 points, use m = 1. If the scale is still 0, drop the window and count it.
- **Aggregation:** mean over (series, window, step) of |y − ŷ_0.5| / scale_{series, window}.
 
### 2.2 WQL [R3-E36]
- (1/9) Σ_τ [2 Σ ρ_τ(y, q_τ)] / Σ|y| over τ ∈ {0.1, …, 0.9}.
- Numerator and denominator are pooled over the dataset; NaN targets are masked.
- Other output levels are interpolated linearly.
 
### 2.3 Calibration and shape
- **PCE:** mean over τ of |P̂(y ≤ q_τ) − τ|; ties count as ≤. **[Coen to confirm]**
- **Signed interval ECE:** mean of (coverage − nominal) over the 10–90, 20–80, 30–70 and 40–60 intervals, plus per-level values.
- **SIW [R3-E37]:** mean of (q0.9 − q0.1) / s, with s = max(mean|y_ctx|, 0.1 × pool mean |y|). Analysed as log(SIW + 1e-6). **[Coen to confirm]**
- **Flatness:** std of the median forecast / std of the last min(C, 4H) context points. Windows with zero context std are dropped and counted. Analysed as log(flatness + 1e-3).
 
### 2.4 Validation loss
- Pinball over the model's own quantile levels.
- Per-window scale max(mean|y_ctx|, 0.1 × pool mean |y|) [R3-E37].
- Used **within** a model only.
- Every cross-model choice uses common-level WQL (and MASE for MASE regret) [R3-E23].
 
### 2.5 Aggregation
- Dataset-level metric → log → per-seed g → mean over seeds.
 
### 2.6 SE_seed [R3-E42]
- The seed SD of g, pooled within (dataset, budget) across models and methods, computed on the evaluation set in use, ÷ √3.
- For potential: the seeds of the selected method.
- Replacement seeds count.
- Differences use √(SE_a² + SE_b²).
 
---
 
## §3 Splits, horizons, windows, draws
 
### 3.1 Splits [decided]
- Per series:
  - **test** = last w·H points, w = min(max(1, ⌈0.1·min_len / H⌉), 20);
  - **validation** = the previous w·H points;
  - **pool** = everything earlier.
- M4 uses its own H and one window.
- The test split is fixed across seeds and never overlaps training.
- **On unseen-eligible datasets [R3-E7]:** the primary test split = test windows of non-unseen entities only.
- Validation subsample for checkpointing: ≤ 512 windows (key `valsub`).
- Signal validation set: ≤ 4,096 windows (key `sigval`).
 
### 3.2 Horizons [decided, R3-E32]
| Frequency | H |
|---|---|
| M | 12 |
| W | 8 |
| D/B | 30 |
| H and sub-hourly | 48 |
| S / physiological | 60 |
| M4 | own H |
 
- Assert at load time that every model forecasts H in a single pass.
 
### 3.3 Context [R3-E18]
- **Frozen per-dataset table:** C = 2048 if ≥ 4,096 windows have ≥ 2048 observed context points; else 512.
- C is computed on the full pool **before** unseen removal.
- If a model's maximum context is < C, use the model's maximum and record it as a covariate.
- Windows are stride 1, the target is inside the pool, contexts are left-padded with NaN.
- A training window needs ≥ min(C, H) observed context points.
- Pool size = the number of such windows.
 
### 3.4 Budget draws [decided]
- **Levels:** {64, 512, 4096, 32768} training windows.
- **Draw:** `default_rng(seed).choice(n_pool, min(32768, n_pool), replace=False)`; budget b = its first b indices. Draws are nested within a seed, different across seeds, and shared by all models.
- **Cap [R3-E19]:**
  - b_eff = min(b, pool size);
  - among duplicate capped levels, keep the lowest nominal level;
  - a dataset enters "at 4096" analyses only if b_eff ≥ 2048; otherwise it is excluded and counted.
 
### 3.5 Sampled-window log [decided, R3-E4]
Every run logs the training-sampler index stream up to the ft_effect step. From it:
- `windows_seen_distinct`, used as a sensitivity for b_eff;
- the **coverage covariate** (distinct series and time points actually sampled);
- **per-entity sampled-window counts.**
 
### 3.6 Unseen, trained and unsampled entities [decided, R3-E4, R3-E10]
- **Entity:** household, sensor, item, record, run or subject; for hierarchical data, the bottom level.
- **Eligible:** ≥ 25 entities and pool after removal ≥ 32,768.
- **Groups:**
  - `test_unseen`: ⌈0.2·n⌉ entities (key `unseen`), removed from pool and validation.
  - `test_trained(run)`: test windows of entities with ≥ 1 **sampled** window before the ft_effect step.
  - `test_unsampled(run)`: entities in the pool with no sampled window. Reported as a second unseen-by-chance group.
- **Length bias:** each trained entity is weighted by 1/π_e, where π_e = P(≥ 1 sampled window | its share of pool windows, the number of sampled draws). Stratification by pool-length tercile is a sensitivity.
- ZS error for each group is recomputed on exactly that group's windows.
- **Coverage filter:** a (dataset, budget) qualifies for C4 if the entity coverage of sampled windows is ≥ 50% in **every** seed. The datasets that survive are reported.
- `scripts/unseen_eligibility.py` → `data/unseen_split.json`, frozen at preregistration. About 25 eligible real datasets, ≤ 21 of them development.
 
### 3.7 Test halves for hyp. H4 [decided, R3-E1]
- Split entities into two halves, stratified by pool length (key `split`).
- With < 2 entities, split test windows by parity.
- With a single test window, exclude the dataset from the split-half statistic and count it.
 
---
 
## §4 Models and adapters
 
### 4.1 Run record
- counted trainable and total params;
- head share;
- LoRA-wrapped modules;
- dead params;
- precision and fp32-fallback flag;
- device, micro-batch;
- C used;
- the sampled-index log (§3.5).
 
### 4.2 Adapter table [decided where filled]
| Model | Head (= head-only set = G_head) | LoRA targets (r = 8, α = 16; ΔW = (α/r)·BA) | Notes |
|---|---|---|---|
| moirai2-11m | `out_proj` | encoder q/k/v/out + FFN fc1/fc_gate/fc2 | teacher forcing |
| chronos2-* | `output_patch_embedding` | time-attn q/k/v/o, group-attn v/o, FFN wi/wo | group-attn q/k dead; dropout 0.1 |
| chronos3-* | `output_patch_embedding` | as Chronos-2 | plain attention kernel; `cross_learning=False` |
| toto2-* | `output_head` | qkv `in_proj`, `out_proj`, SwiGLU fc1/fc2 | u-μP |
| timestral-* | `head.projection` | wQKV / wO / gate, w12 / w3 | 21 quantiles |
| tirex2-83m | `output_patch_embedding` | mLSTM in/out proj + SwiGLU | sLSTM gates not wrapped; variate mixer dead |
| timesfm25-200m | point + quantile projections | attn qkv/out + ff0/ff1 | |
| timesfm3-331m | `output_head` | seq-attn q/k/v/out, var-attn v/out, ff0/ff1 | RevIN hook |
| flowstate-r1.1 | **[TBD: mirror from repo]** | **[TBD]** | fp32 |
| kairos | **[TBD: mirror from repo]** | **[TBD]** | try fp32 for full FT |
 
- **Dead parameters [R3-E38]:** derived from the gradient audit (exactly zero gradient over 8 batches) and diffed against this table.
- **Final norms:** in G_head only if head-only FT trains them.
- **LoRA:** the head is not trained under LoRA. Embeddings are trained only in full FT.
 
### 4.3 Failure handling [default, R3-E43]
- **Divergence:** non-finite loss, or validation loss > 1.5× step 0 for 3 consecutive evaluations.
- **fp32 fallback:** per run, on the first non-finite loss. ZS is recomputed at fp32 for that cell.
- **Diverged LR:** excluded from selection.
- **Selected LR diverges at seed 1 or 2:** run replacement seeds, at most 2.
- **Failed (model, method) pair:** if every LR diverges on ≥ 50% of datasets, that method is removed for that model everywhere. Failed cells count as harm in a sensitivity analysis.
 
---
 
## §5 Training and selection
 
### 5.1 LR rule [default; freeze after pilot; R3-E31]
- **Per (model, method):** range test of 100 steps, exponential from 1e-6 to 1e-1, at budget 4096 on the seed-0 draw, run on **Electricity, M5 and MIT-BIH**; lr_div = the median of the three.
- **lr_div per dataset:** loss on the training scale; bias-corrected EMA (β = 0.9); ignore the first 10 steps. lr_div = the first LR at which the EMA exceeds 1.5× its running minimum; if never, 1e-1.
- **Grid:** (lr_div / 100) × {¼, 1, 4}.
- **Edge rules:**
  - **Low edge:** if > 30% of (model, method) pairs select the lowest LR on pilot development datasets coded N for that model, the grid becomes ×{1/16, ¼, 1, 4} for all pairs.
  - **Top edge (mirror):** if > 30% select the highest LR, the grid becomes ×{¼, 1, 4, 16}.
  - No changes after the freeze. Edge-selection rates are reported per method.
 
### 5.2 Loop [decided]
- AdamW, weight decay 0, gradient clip 1.0.
- bf16 (FlowState fp32).
- Batch 32 with micro-batching.
- Max 2000 steps; windows sampled with replacement from the seed's draw.
 
### 5.3 Checkpoints [decided]
```
eval at step 0 and every 25 steps on valsub (inference path), L_t = validation loss (§2.4)
deployed  = argmin over t ∈ {0, 25, …}
ft_effect = argmin over t ∈ {25, 50, …}
stop after 6 evaluations without improving the best post-step-0 L, or at step 2000
```
 
### 5.4 Selection [decided, R3-E9]
- **LR:** the lowest ft_effect validation loss at seed 0.
- **Method (potential):** the lowest mean ft_effect validation loss over **seeds 1–2** (non-diverged; replacement seeds count) at each method's selected LR.
- **Tie-breaks:** lower LR, then the simpler method (head < LoRA < full).
- **Estimates:**
  - Primary: the 3-seed mean.
  - Sensitivities: (i) seeds 1–2 only; (ii) LR and method both chosen from seed 0, estimate from seeds 1–2.
- **Isolation:** the selection function receives validation tables only. No test columns exist in its inputs.
 
### 5.5 Storage [decided, R3-E28, R3-E29]
- **Forecasts:** float32 at all output levels for the selected-LR runs (3 per cell), plus ZS once per (model, dataset, precision).
- **Deployed checkpoint:** stored only when it differs from ft_effect.
- **Unselected-LR runs:** keep metrics, curves and the sampled-index log.
- **ΔW** (`named_parameters()` difference, fp32):
  - Part 2 models, ft_effect checkpoint, selected LR;
  - budgets 4096 and 32768, all 3 seeds, all eligible development datasets;
  - ≈ 2 GB per (dataset, budget, seed), ≈ 250 GB in total.
  - **Buffer check:** assert every buffer equals the base model's after FT. If one differs, list it and exclude that model from C5/C7 until handled.
- **[pending, D14]:** all LoRA and head-only adapters; intermediate checkpoints for the matched tier; a frozen probe set.
 
---
 
## §6 Reference baselines and recalibration
 
### 6.1 Season tables [R3-E21]
- `mase_season` (§2.1) is used for MASE only.
- `model_season` (D → 7, W → 52, H → 24, when the series length allows ≥ 2 periods) is used for AutoARIMA, MSTL, the ridge lags and D-season.
 
### 6.2 AutoARIMA
- statsforecast; season = model_season, capped at 24 (MSTL + ARIMA above).
- Context = C.
- ≤ 100 test windows (key `arima`). When compared with them, TSFMs are reported on the same subset [R3-E45].
 
### 6.3 N-BEATS
- **Budget-matched:** generic, input C, output H; LR ∈ {1e-3, 3e-4} on validation; same draws; ≤ 2000 steps; MASE only.
- **N-BEATS-full:** full pool, early-stopped on an inner 10% split of the pool.
- **NaN handling:** contexts are normalised, then NaN → 0 [R3-E45].
 
### 6.4 Ridge-AR
- Lags L = min(C, max(24, 2·model_season)), capped at 256.
- Multi-output to H.
- λ by forward-chaining CV within the pool.
 
### 6.5 Recalibration [decided, D2]
Operators act on quantile forecasts in normalised units (per-window scale as in §2.4). m = median forecast, h = horizon step, τ ∈ 9 common levels; outputs are sorted per window afterwards so quantiles don't cross.
 
- **R1, global:**
  - q′_τ = m + b + s_side · (q_τ − m), with s_lo for τ < 0.5 and s_hi for τ > 0.5;
  - 3 parameters, fitted by minimising mean pinball.
- **R2, per step and level (primary):**
  - q′_{h,τ} = m_h + b_h + s_{h,τ} · (q_{h,τ} − m_h);
  - fitted by pinball plus a ridge penalty pulling (b_h, s_{h,τ}) toward the R1 fit;
  - penalty λ chosen from {0.01, 0.1, 1, 10} by 5-fold CV over windows within the fitting data (key `recal`).
- **R3, context-conditional:**
  - R2's shift, plus log s = w·x, where x = (log std of the last H context points / std of the whole context, log SIW of the ZS window, log mean|y_ctx|);
  - ridge-fitted by pinball.
- **Isotonic level remapping:** sensitivity only; it cannot widen beyond the outer quantiles.
- **Ladder rung L1 fitting data:** ZS forecasts on the windows of the **same budget draw** (dataset, seed, budget) that fine-tuning trains on.
  - Rung gain g_recal = log err_ZS − log err_ZS,R2 on test, averaged over seeds like g.
  - Reported for every budget and for R1 and R3 as well.
- **H-cal operators:** fitted on the validation subsample for **both** the ZS and the FT model (the FT model's training windows are in-sample for it).
 
---
 
## §7 Signals
Computed on the pool or the signal-validation windows, never on test.
- **Normalisation:** per-window z-normalisation with std floored at ε = 0.1 × the dataset's median context std (floor 1e-8) [R3-E11].
- **Pooling:** estimates are pooled over windows.
- **Unseen entities** are excluded.
- **Var(y_norm):** the pooled mean of (y_norm − pooled mean)².
- **MSE floor:** 1e-6·Var.
 
| Signal | Definition |
|---|---|
| **D-noise [R3-E11]** | min(1, 1 − R²_best), with R²_best = 1 − MSE_best / Var, best = the lowest-MSE of {N-BEATS-full, AutoARIMA, ridge-AR} on the signal-validation windows |
| **D-cx [decided, option (a)]** | log(MSE_ridge / MSE_best) ≥ 0, on the same windows: nonlinear structure relative to noise |
| **D-drift [R3-E44]** | log(MSE_val / MSE_poolCV) for the ridge-AR, with forward-chaining folds by relative position and a gap of L + H. If there are no folds: two expanding folds at 60% / 80% with gap H, and pool size recorded as a covariate |
| **D-atyp [R3-E22]** | catch22 on the **last 2,048 pool points** of each series (z-scored; series with < 64 pool points excluded and counted), robust-scaled with reference statistics. Reference corpus: 5,000 series (key `refcorpus`) from GIFT-Eval-Pretrain + chronos_datasets, excluding the study datasets. Value: median over series of the mean distance to the 10 nearest reference series |
| **P1** | log MASE_ZS and log WQL_ZS on validation |
| **P2 [R3-E39]** | Codes N = 0, S = 1, T/Y = 2; "?" excluded. Informative count = Σ_d (models not in dataset d's modal code); if < 30, P2 becomes exploratory |
| **P3 [decided, R3-E8]** | Extra ZS forecasts at the **end of the pool**: the last K non-overlapping H-blocks per series plus the validation blocks, with K giving ≥ 8 origins and ≤ 4,096 windows. Ridge from the last L normalised lags (NaN → 0, plus a missing-count feature; L reduced to max(8, ⌊windows/10⌋) if windows < 10·L) to the ZS median error vector. Folds: by origin block, expanding window, ≥ 3 test folds, gap of 1 block; λ ∈ {1e-2 … 1e4} chosen inside each fold. P3 = 1 − SSE(e − ê) / SSE(e), uncentred and pooled, clipped at −0.1. Missing if < 4 origins (counted) |
| **P-SIW** | log SIW of the ZS forecasts on validation |
| **P5a [default]** | Ridge from the input of the first G_head module (forward pre-hook, at the positions producing the H steps, flattened) to the normalised target; fitted on seed 0's 4096 draw, evaluated on validation. P5a = log MASE_ZS − log MASE_ridge |
| Exploratory | D-shift, D-season (model_season), D-entropy, complexity, D-disagree, P4, P6, P8, shift-dial dose-response (definitions as in v4) |
 
### 7.1 Synthetic signal validation (before the freeze) [decided]
- **nar_pos grid:** f = (1 − λ)·linear AR + λ·tanh MLP, λ ∈ {0, 0.5, 1}, × noise σ ∈ {0.1, 0.3, 1.0}, plus white noise.
- **D-noise passes if:** monotone in σ, and its variation across λ is < 25% of its σ range.
- **D-cx passes if:** monotone in λ at each fixed σ; < 0.05 on white noise and at λ = 0; |Spearman ρ| with D-noise across real development datasets < 0.8.
- A failing measure becomes exploratory.
 
---
 
## §8 Statistical models: Part 1
 
### 8.0 Conventions [R3-E24, R3-E25]
- (1|f/m) = model nested in family.
- **P1** always enters as within-dataset-centred + dataset mean (Mundlak).
- **Software:** R, lme4 / glmmTMB, Satterthwaite df.
- **Non-convergence or singular fit:** drop, in order, random slope → (1|m:dataset) → the family level. Record the model used.
- **Binary models:** `glmer` (bobyqa), Wald z.
 
### 8.1 Variance decomposition, hyp. H2–H4 [decided, R3-E2, R3-E27, R3-E1]
- **Model:**
  ```
  g ~ 1 + seed0 + (1|f/m) + (1|dataset) + (1|dataset:seed) + (1|m:dataset)
  ```
  - glmmTMB with `dispformula = ~dataset`, seed-level rows, potential at 4096.
  - Homoscedastic lme4 as a sensitivity.
- **Shares:** model share = σ²_family + σ²_model. σ²_dataset:seed is reported as shared draw noise. Shares are also reported as SDs in log points.
- **Hyp. H2–H3:** log(σ²_dataset / σ²_model) > 0, by parametric bootstrap from the fit (B ≥ 1,000). The two-way bootstrap with duplicated levels relabelled is a sensitivity.
- **Hyp. H4 (composite, p = max):**
  - (i) parametric-bootstrap LRT of σ²_m:d from the heteroscedastic fit;
  - (ii) **cross-seed split-half:**
    - estimate A from (half 1, seed 1) and B from (half 2, seed 2), plus the swap;
    - per cell, double-centred residuals (cell − model mean − dataset mean);
    - statistic: mean of the two Spearman correlations;
    - p by permuting model labels within dataset (≥ 10,000; key `perm`), one-sided.
  - **Estimand:** the interaction of the tuned pipeline, conditional on the selected LR and method.
  - Per-method sensitivity: LoRA only, full FT only.
- **Crossings:** descriptive. A crossing is a pair that flips order with both |differences| > 2·SE_diff.
- **One checkpoint per family:** sensitivity.
 
### 8.2 Profile
- Intrinsic adaptability: a_m from g ~ P1 + (1|f/m) + (1|dataset).
- Consistency from the m:d BLUPs.
 
### 8.3 Convergence, hyp. H-conv [decided, D5]
- **Model**, per method at 4096:
  ```
  log err_FT,test ~ P1_val (within) + dataset FE + (1|model:dataset)
  ```
- **Disattenuation:** β is corrected for P1's reliability. Reliability = split-half (by entity, as in §3.7) correlation of validation P1 across models within dataset, Spearman–Brown adjusted.
- **Rows (MASE and WQL):**
  - (a) β_full < 1, one-sided;
  - (b) β_full − β_head < 0, as a contrast in a joint model with a method interaction.
- **[Coen] Predictions** to be stated before the freeze.
 
### 8.4 Family A tests [decided]
| Test | Model / statistic | Direction |
|---|---|---|
| H1 | (a) ZS rank by validation ZS error; (b) constant ranking by seed-mean test error on the other §8.7 groups; (c) noise floor: choose by seed-1 **test** error at potential, score on seed 2, plus the swap. All rules use the same seed's test errors and the same oracle; paired bootstrap over §8.7 groups [R3-E26]. Composite | regret(a) < regret(b) and > regret(c) |
| H2–H3 | §8.1 | ratio > 0 |
| H-conv | §8.3 | (a) β < 1; (b) contrast < 0 |
| H4 | §8.1 composite | both hold |
| H6 | 1[g_MASE < 0] ~ log b_eff + method + (1\|f/m) + (1\|dataset) + (1\|m:dataset) + (0 + log b_eff \| dataset), glmer. MASE only; the deployed-gain version is reported with equal prominence | slope < 0 |
| H-cal | Recalibration split, with R = the R2 operator fitted on validation (§6.5): **S** = log WQL_ZS,R − log WQL_FT,R and **C** = (log WQL_ZS − log WQL_ZS,R) − (log WQL_FT − log WQL_FT,R), so g_WQL = S + C exactly. Test mean(S − C) > 0. S is "resolution": a better median plus narrower intervals. WQL only | > 0 |
| H-syn | (i) paired t (Wilcoxon sensitivity) of g(synth) − g(chronos2-120m) at 4096; (ii) gap ~ log b_eff + (1 + log b_eff \| dataset) | (i) > 0; (ii) slope < 0 |
| H-size | g ~ log params + family + P1 (Mundlak) + (1\|model) + (1\|dataset), ladder families | two-sided |
| H-method [R3-E14] | d = g_full − g_constrained (validation-selected); d ~ log b_eff × log params + family × log b_eff + (1 + log b_eff \| model) + (1\|dataset) + (1\|model:dataset), covariates centred. Rows: main effect of log b_eff, and the interaction | both > 0 |
 
### 8.5 Family B tests [decided]
- **Form:** outcome ~ P1 + signal + (1|f/m) + (1|dataset); z-scored; one-sided.
- **Pair-level signals** (P2, P3, P-SIW, P5a) use the Mundlak split; the within coefficient is tested.
 
| Test | Outcome | Sign |
|---|---|---|
| D-noise | potential g at 4096 | − |
| D-cx | potential g at 4096 | + |
| D-drift | potential g at 4096 | − |
| D-atyp | potential g at 4096 | + |
| P2 | potential g at 4096 | − |
| P3 | potential g at 4096 | + |
| P-SIW | potential g at 4096 | + |
| P5a | head-only g at 4096 | + |
| I1 | c = g_full − ½(g_head + g_LoRA); c ~ P1 + D-noise + (1\|f/m) + (1\|dataset) | − |
| I-conf | potential g; P-SIW and P1 (Mundlak) + their within-dataset product | − (interaction) |
 
- **Shared-noise robustness:** outcome −log err_FT, with log err_ZS(test) as a covariate.
 
### 8.6 Multiplicity [decided, R3-E15]
- **Frozen table:** one row per p-value, listing test ID, metric, outcome, formula, coefficient, direction, sidedness and n.
- **Composites:** one row, p = max.
- **Holm:** within A, B and C, each pooled over MASE and WQL.
- **Claim rule:** significant in ≥ 1 metric, with the same sign in the other. Single-metric tests (H6, H-cal, C6) are exempt.
- **Freezing:** the table is frozen after the pre-freeze demotions.
- **Bootstrap p:** (1 + #null-side) / (B + 1).
- **Expected rows:**
  - A = H1 2 + H2–H3 2 + H-conv 4 + H4 2 + H6 1 + H-cal 1 + H-syn 4 + H-size 2 + H-method 4 = **22**;
  - B = **20**;
  - C = C4 2 + C5 2 + C6 1 + C7a 2 + C7b 2 = **9**.
- **[pending, D12]:** split B into dataset-level (8) and pair-level (12) Holm families.
 
### 8.7 Selection rules and prediction model
- **Rows:** (model, dataset) pairs at potential 4096, seed-averaged.
- **Lasso only:** λ by inner grouped CV; 200 bootstrap fits for selection frequencies.
- **CV groups:** leave-one-dataset-out, with {IMOS ×2} and {M4 ×2} grouped.
- **Hold-out:** one final evaluation.
- **Rules:**
  - ZS rank;
  - constant ranking;
  - lasso;
  - TEMPLATE (S_dl + S_pl + λS_ta, λ = +1, pool windows);
  - TimeTic (**[pending]** author code only);
  - LogME and Linear-MSE on last-layer features;
  - k-step probe: relative drop L_50 / L_0 at the centre LR, each method [R3-E23];
  - learning-curve extrapolation (64 and 512 → 4096);
  - cost-aware top-k (k ∈ {2, 3, 5}): fine-tune the top-k by ZS rank at the centre LR, pick on validation common-level WQL.
- **Reported:** GPU-seconds for each rule.
 
### 8.8 Power / MDE
- Simulate from the pilot's variance components.
- **[default]** A dataset-level signal whose MDE > 0.8 SD becomes exploratory.
- **[pending, D12]:** R2's alternative, an MDE expressed as a correlation with the dataset effect, threshold 0.7. For reference, the detectable correlation at n = 25 is ≈ 0.49 unadjusted and ≈ 0.65 under Holm over 20 rows.
 
---
 
## §9 Sealing [decided, R3-E7]
 
### 9.1 Two sealed roots
- `results/sealed/unseen_dev/`: development `test_unseen` and `test_unsampled` targets and metrics.
- `results/sealed/holdout/`: hold-out datasets.
 
### 9.2 Two-stage unseal, each logged once
- Tag `dev-AB-final` (Families A and B fixed) opens `unseen_dev` for C4.
- Tag `dev-analysis-final` (Family C fixed) opens `holdout`.
 
### 9.3 Enforcement
- Before the relevant tag, runs on sealed data write forecasts only.
- Sealed test targets sit in a directory that the training and analysis users cannot read (file permissions).
- A canary file in each sealed root logs any read.
 
### 9.4 Status whitelist for sealed runs
Status, divergence flag, steps, wall time, validation loss. Nothing computed from sealed test targets.
 
### 9.5 Freeze commit
The hold-out manifest hash and the analysis code hash.
 
---
 
## §10 Contamination table
- **Source:** `dataset-candidates.md` §4, with Y* → Y, Mx → S, N† → N.
- **Rows to add:** Kairos (PreSTS), the Toto-2 sizes and Chronos-2-Synth (N).
- **Frozen as:** `data/contamination.csv`.
- **Counting:** per §7 P2.
- **[pending, D10]:** a dataset-level exposure covariate.
 
---
 
## §11 Synthetic datasets
- **nar_pos:** the §7.1 grid; positive control.
- **Shift dial (exploratory):** 5 shift levels.
 
---
 
## §12 Part 2
 
### 12.1 Models and datasets [decided, D4]
- **Models:** chronos2-28m, chronos3-25m, toto2-22m, timestral-28m, flowstate-r1.1, moirai2-11m, kairos, timestral-5m, timestral-123m, timestral-209m.
- **Datasets:** C4, C5 and C7 use **all unseen-eligible development datasets** (≤ 21). C6 uses all development cells.
- **Shapley subset (exploratory C1/C2) [R3-E5]:** 10 datasets from a deterministic search, frozen at the **main** freeze (12-18):
  1. Candidates = the eligible development datasets.
  2. Quadrants = median split of D-noise and D-atyp (ties go to the lower half).
  3. Similar pair = catch22 distance in the bottom quartile of all candidate pairs.
  4. Enumerate all 10-subsets. A subset is feasible if it has ≥ 2 datasets per quadrant, ≥ 3 same-domain pairs that are **not** similar pairs, and ≥ 3 similar cross-domain pairs.
  5. Objective: maximise the minimum pairwise distance in the z-scored (D-noise, D-atyp) plane. Ties go to the larger total pool, then to lexicographic IDs.
  6. Relaxation order if infeasible: quadrant minimum 2 → 1; similar cross-domain pairs 3 → 2; same-domain pairs 3 → 2. Log the level used.
 
### 12.2 Specificity ladder [decided, D1]
- **Cells:** Part 2 models, full FT, budget 4096 (primary) and 32768 (secondary), on B's test windows.
- **Rungs:**
  - L0 = ZS;
  - L1 = recalibrated ZS (R2, fitted on the training draw, §6.5);
  - L2 = generic correction (C7a pooled; C7b mean update);
  - L3 = g_unseen (C4);
  - L4 = g_trained.
- **Reporting:**
  - each rung as a fraction of L4, with dataset-clustered CIs;
  - datasets ordered by their dataset-effect BLUP from §8.1;
  - exploratory regressions of rung fractions on D-atyp, D-noise and P-SIW.
- **Interpretation:** rungs are "ordered, not additive" (L3 and L4 use different entities).
- **Depth ladder (descriptive):** recalibration → head-only → LoRA → full FT on the same cells.
 
### 12.3 Gain-cell restriction [decided, R3-E3]
- Every Family C contrast and C1 use only cells whose own gain (g_trained, g_BB, g) exceeds 2·SE_seed.
- Where possible, cells are selected on the mean of seeds 1–2 and the contrast is evaluated on seed 0.
- A test is **not evaluable** (reported as such, p not computed) if < 30% of cells or < 6 datasets qualify.
- Kept and dropped counts are reported.
 
### 12.4 Hyp. C4: series-specific vs dataset-level learning [decided]
- **Contrast:** Δ = g_unseen − 0.5·g_trained (length-bias weighted, §3.6).
- **Scope:**
  - gain cells (§12.3);
  - full FT and LoRA;
  - budgets passing the coverage filter;
  - development datasets only;
  - after the `dev-AB-final` unseal.
- **Model** [R3-E41], on seed-averaged rows, with method and budget sum-coded so that the intercept is the tested mean:
  ```
  Δ ~ 1 + method + budget + (1|f/m) + (1|dataset) + (1|model:dataset)
  ```
- **Descriptive:** retained ratio r = g_unseen / g_trained by method and budget, and g_unsampled.
 
### 12.5 Hyp. C5 transfer and exploratory C3 [decided]
- **Transplant:** W_base + ΔW_A evaluated on B's test windows, using B's context and horizon (full FT, seed 0, budget 4096; 32768 secondary).
- **Horizon coverage [R3-E12]:** `horizon_covered` = H_A ≥ H_B. Covered pairs are primary; all pairs are a sensitivity.
- **Test:** mean(g_{A→B} − 0.5·g_{B→B}) < 0 over gain-cell B. The model is a mixed model with (1|model) + (1|A) + (1|B); a node bootstrap over datasets is a sensitivity.
- **C3 (exploratory) [R3-E40]:**
  ```
  g_{A→B} ~ g_{B→B} + catch22 distance (standardised) + same_domain + |log(H_A / H_B)| + same_frequency + (1|A) + (1|B) + (1|model) + (1|model:A) + (1|model:B)
  ```
  - Compare drop-one ΔR² for distance vs domain.
  - Inference by MRQAP (double semi-partialling).
  - The domain coefficient may be weakly identified; say so.
 
### 12.6 Hyp. C7: generic correction [decided, D3, R3-E12, R3-E13]
**Donor set D(B):** eligible development datasets, minus B, minus B's domain, minus B's 3 nearest datasets by catch22 distance.
 
**C7a, pooled fine-tune (primary):**
- per Part 2 model and target B, full FT on a pooled draw of 4,096 windows sampled evenly across D(B) (key `pooled`);
- each donor uses its own context and horizon;
- early stopping on the pooled donor validation windows;
- LR grid by the §5.1 rule, LR chosen at seed 0, one seed;
- evaluated on B.
- **Contrast:** mean(g_pooled(B) − 0.5·g_BB) > 0 over gain-cell B.
 
**C7b\*, mean update:**
- ΔW̄ = element-wise **masked** mean over A ∈ D(B) of ΔW_A (full FT, seed 0, 4096);
- for output-position parameters, average only over donors with a non-zero update at that element;
- α = 1, fixed.
- **Contrast:** as for C7a.
 
**Inference (both):** per-(model, B) contrasts in a mixed model with (1|model) + (1|B), t-test with df = (number of B) − 1; dataset jackknife as a sensitivity.
 
**Controls and sensitivities** (reported; they decide how C7 is read):
1. **Generic-data fine-tune:**
   - per model, full FT on 4,096 reference-corpus windows (key `generic`);
   - horizons sampled from the study's horizon set;
   - 3 LRs selected on corpus validation; seed 0;
   - evaluated on every B → g_generic(B).
   - If g_generic ≈ g_pooled, the shared part is read as protocol adaptation.
2. **Function-space version:** the mean of the donor models' quantile forecasts on B (from the C5 transplants).
3. **Random direction:** per-group Gaussian updates with per-group norms matched to ΔW̄, 5 draws (key `randdir`).
4. **Mean of single transplants:** (1/|D|) Σ_A g_{A→B}. A generic correction predicts C7b ≫ this.
5. **Unit-normalised mean:** mean of ΔW_A / ‖ΔW_A‖, rescaled to the median ‖ΔW_A‖. Report the participation ratio of the norms and the per-group cosine matrix.
6. **Own update scaled:** ΔW_B / |D|.
7. **Seed-soup gate:** the mean of B's 3 seeds' ΔW must have error ≤ the mean single-seed error + 0.05 log points. If it fails, C7b is reported as "probe invalid" for that model.
8. **Forgetting tolerance:** forgetting of W_base + ΔW̄ ≤ median single-update forgetting + 0.05 log points. If it fails, C7b is "probe invalid" (the p-value stays in the Holm table).
9. **Plain leave-one-out donors** (all A ≠ B) as a sensitivity.
10. **α sweep** {0.25, 0.5, 1, 2, 4}, descriptive only.
 
**Exploratory:** group-wise mean update (apply ΔW̄ per depth group, §12.8).
 
**Reading table:** see the plan §4.3.
 
### 12.7 Hyp. C6: overconfidence [decided]
- **Model:**
  ```
  Δlog SIW ~ harm + method + log b_eff + (1|f/m) + (1|dataset) + (1|m:dataset)
  ```
- **Rows:** cells with g_MASE > 2·SE_seed or < −2·SE_seed.
- **Test:** harm coefficient < 0. MASE only.
- **Exploratory:** Δ signed ECE.
 
### 12.8 Location, C1/C2 (exploratory) [decided, D7; R3-E16, R3-E17]
- **Groups:** G_embed; G_early, G_mid, G_late by ⌊3(i − 1)/L⌋; G_head.
  - When L < 3, the last block is G_late, and the first is G_early if L = 2. List those models.
  - `configs/module_groups.yaml`: regex → group, with a unit test that every parameter is assigned exactly once.
- **Shapley value function:** v(S) = −log err(W_base + Σ_{g∈S} ΔW_g) on 1,000 test windows (key `shapley`); exact over 5 players.
- **Clipping:**
  - non-finite errors map to the clip;
  - primary cells: no coalition below v(∅) − 1;
  - clips {0.5, 1, 5} reported.
- **Rows:** (model, dataset, budget) with seed-averaged φ; budget as a fixed effect; (1|model:dataset).
- **C1:** (a) φ_head + φ_late − 0.5·g; (b) share − mass, on gain cells. Use per-parameter-normalised mass.
- **C2:** share_early = (φ_embed + φ_early) / g ~ D-atyp; df = 8.
- **Baseline:** CKA drift.
- **Group-wise mean update:** W_base + ΔW̄_g for each group g.
 
### 12.9 Other exploratory
- **Forgetting** on 1,000 reference-corpus series.
- **Shape/calibration trajectory** on all development cells.
- **Specific component** ΔW_A − ΔW̄: principal angles of the top-8 subspaces.
 
### 12.10 Dropped
- Neurons, LoRA-vs-full subspaces, fingerprints, the attention/MLP split.
- Medium/long horizons, the rollout subset, dysts, MoiraiX, Chronos-3 base/large.
 
---
 
## §13 Automated checks [decided, from R3 §5]
 
**1. Splits and draws.** Every run writes hashes of its train-index, validation and test sets. A manifest test asserts, per (dataset, seed):
- prefix nesting across budgets;
- max training target index < validation start;
- no unseen entity in train or validation;
- one test hash per dataset;
- one draw hash across models.
 
**2. Metrics and g.**
- An independent recompute script, written from this spec by a separate agent with no shared code, must match the pipeline to 1e-6 on all cells.
- ZS parity with GIFT-Eval on development data.
- A hand-computed toy case.
- g > 0 on nar_pos.
 
**3. Mixed models.** A simulated dry-run with known components, shared (dataset, seed) noise and heteroscedastic residuals:
- shares recovered within tolerance;
- under σ²_m:d = 0, the H4 composite rejects in ≤ 5% of ≥ 200 simulations;
- with a planted interaction, it rejects in ≥ 80%.
 
**4. Weight arithmetic.**
- v(∅) = err_ZS and v(N) = err_FT on the same windows, to 1e-3 relative.
- Σφ = v(N) − v(∅) to 1e-6.
- Base-weight checksum restored after each coalition.
- |D|·ΔW̄ consistent with Σ_{A∈D} ΔW_A under the mask.
- α = 0 reproduces ZS.
- Buffers unchanged.
- Recalibration with identity parameters reproduces ZS.
 
**5. Selection isolation.**
- A replay test recomputes every selection from the logged validation curves.
- A canary permutes all test metrics and asserts that no selection, checkpoint, signal or recalibration fit changes.
- The same canary is run on the sealed roots.
 
---
 
## Changelog
- 2026-12-13: v5. Round-3 approvals applied. Spec renumbered §1–§13.
  - **Added:** specificity ladder; recalibration operators (R2 primary, fitted on the training draw); C7a pooled fine-tune with C7 controls; hyp. H-conv; all eligible datasets for C4/C5/C7; gain-cell restriction.
  - **Demoted:** C1/C2 to exploratory.
  - **Changed:** D-cx gate (option a).
  - **Fixes:** blocking R3-E1–E8; batch R3-E9–E46.
  - **Still pending:** D6, D10, D12–D15, the TimeTic rule.