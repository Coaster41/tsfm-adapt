# TSFM Adaptability: research plan v6 (2026-12-14)
 
High-level design. Exact definitions are in **`protocol-v6.md`**; the spec wins for *how*, this plan for *what* and *why*. Supersedes v5. v5 and earlier versions are archived; anything v6 still takes from them is in `archive-reference-index.md`.
 
**v6.1 (2026-12-14, late)** adds the Gemini review as approved (`review-round4-gemini-assessment.md`); marked **[v6.1]**.
 
v6 applies:
- the decisions made after v5 (`decisions-since-v5.md` §A–§E: TimeTic dropped, D6, D10, D12, D14, D15, H-conv test-ZS version, pilot decisions);
- review round 4 (`review-round4-synthesis.md`; full reviews in `review-round4/`) as approved by Coen on 2026-12-14 (18:19, 18:30, 18:37).
 
**Labels:** **[v6]** = changed from v5; **[pending]** = not yet approved; **[diag]** = set by the `diag4096` decision rules (spec §5.1), not yet known.
 
---
 
## 0. Scope
 
- **Question.** How much do TSFMs gain from fine-tuning, what determines the gain, and **how far does it travel**: is it learned for the trained series, for the dataset, or for every dataset?
- **Working thesis [v6, reworded after the pilot]:**
  > Fine-tuning gain in TSFMs is set mainly by the dataset, not the model. Fine-tuning compresses zero-shot differences between models but does not erase them; how much it compresses, and on which datasets, is what we measure. The gain travels only as far as [the trained series / the dataset / every dataset].
  - The v5 wording ("pulls every model toward the same dataset-specific error floor") is retired. It would require a compression slope near 0; the pilot's crude slopes are 0.6–0.9 on ecg and > 1 on dysts at 32768.
- **Headline results [v6]** (named in advance; everything else is secondary):
  1. **Decomposition and carry-over:** dataset share vs model share (H2–H3); the carry-over slope β of fine-tuned on zero-shot error (H-conv, an estimate with reading bands), split into κ (does the spread between models shrink?) and r (does the ranking survive?), with β = r·κ **[v6.1]**; and how much of the model × dataset interaction is explained by zero-shot error. The paper says "compresses" only if κ < 1 and "reshuffles" only if r < 1.
  2. **The specificity ladder:** recalibration → generic correction (C7a) → unseen series (C4) → trained series.
  3. **Depth:** how much of the gain needs the representation to change: LoRA vs head-only and full FT ≈ LoRA (equivalence), both confirmatory **[v6.1]**, plus the head-only share as a descriptive.
- **Part 1** (preregistered): the grid, variance decomposition, compression, signals, model selection.
- **Part 2** (preregistered): the ladder (C4, C5, C7a), C6. C7b (averaged weight update) and location (C1/C2) are **exploratory [v6]**.
- **Why C5 and C7a can both hold (hypothesis):** each dataset's update = a shared part + a dataset-specific part that hurts elsewhere. A single transplant carries both (C5: little transfer). Pooling cancels the specific parts (C7a: the generic version recovers part of the gain).
- **Output:** ICML 2027 (deadline 2027-01-22; **check the abstract deadline**); experiments by about 2027-01-08.
- **Task and metrics:** univariate probabilistic forecasting at GIFT-Eval short horizons; MASE and WQL co-primary; PCE, signed interval ECE, SIW and flatness for the calibration/shape profile.
- **Preregistration in two stages [v6]:**
  - **Stage 1 (12-18):** everything that decides what the grid computes and what is claimed: plan + spec, rosters and checkpoint revisions, the training-protocol table, seeds and draws, splits, storage, sealing, hardware table, hypotheses, test definitions, Holm families, decision rules, the hold-out manifest hash.
  - **Stage 2 (12-26, earlier if ready):** the analysis-code hash, after the simulated dry-run passes; the Shapley subset output; the module-group YAML.
  - **Rule:** nobody (PI or agent) reads development test metrics before the stage-2 tag. Until then QA uses validation quantities and the status whitelist (spec §9.4) only.
 
## 1. Definitions
 
### 1.1 Units and noise
- **Cell** = (model, dataset, method, budget). **Run** = cell × LR × seed.
- Runs per cell depend on the budget (spec §5.2 table): 6 at budgets 64/512, 5–7 at 4096 **[diag]**, 5 at 32768.
- Each seed has its **own budget draw**, nested across budgets within the seed, shared by all models. The test split is fixed.
- **[v6] What the pilot measured:** the pilot used **one draw per budget**, so its seed SD (median 0.001–0.004) is initialisation, data-order and dropout noise only. Draw noise was not measured. Main-grid seeds include it. Its size is estimated from the main grid's validation losses in the first days and fed into the power analysis and the dry-run before stage 2.
- **[v6] Uncertainty of a cell's gain:** SE_tot = √(SE_seed² + SE_test²), where SE_test comes from resampling test entities. A **practical floor** of 0.02 log points (≈ 2%) applies to everything called a "gain cell", a "harm cell" or a "crossing" (spec §2.6). The pipeline's own resolution (LR-grid regret up to ~1%, step-cap effects ~3%) is coarser than seed noise.
- The variance model includes a shared draw-noise term (dataset × seed), a seed-0 term and dataset-specific noise variance.
 
### 1.2 Outcomes
- **Gain:** g = log err_ZS − log err_FT on test, at the FT-effect checkpoint. Deployed gain is secondary.
- **Adaptation potential:** the method chosen on validation (method on seeds 1–2, LR on seed 0).
- **Other outcomes:** harm (g < −floor, MASE), log-regret, calibration/shape changes.
- **Recalibration gain:** g_recal = log err_ZS − log err_ZS,recal, with the recalibration fitted on the same budget draw the fine-tuning trains on (spec §6.5).
- **"Trained" entities:** those with at least one window actually sampled before the selected checkpoint. **[v6]** With the raised step cap, coverage of the draw is expected to be near 100% at 4096 and high at 32768; the measured values come from `diag4096` and replace v5's 22–35% / 86–97%.
 
### 1.3 Fine-tuning methods
- Head-only, LoRA (r = 8, α = 16) and full FT; teacher forcing, pinball loss.
- The LR range test is run per (model, method), median over three datasets.
 
### 1.4 Reference baselines
- Seasonal naive, AutoARIMA, N-BEATS (budget-matched), N-BEATS-full and a ridge-AR, with a separate seasonal-period table for the reference models.
- **[v6]** The best reference model serves as a **floor proxy** in the compression figure (exploratory).
 
---
 
## 2. Design
 
### 2.1 Roster (19 checkpoints, 9 families) and hardware [v6]
| Family | Checkpoints | Hardware |
|---|---|---|
| Chronos-2 | 28m, 120m, Synth | markov-2 (A5000) |
| Chronos-3 | 25m, 46m on markov-2; **156m on Denali** | split by size |
| Toto-2 | 4m, 22m on markov-2; **313m on Denali** | split by size |
| Timestral | 5m, 28m, 123m on markov-2; **209m on Denali** | split by size |
| Others | FlowState-r1.1, Moirai-2-11m, **kairos-23m** on markov-2; **TiRex-2-83m, TimesFM-2.5-200m, TimesFM-3-331m on Denali** | |
 
- **Denali** = the school cluster's RTX Pro 6000s (credits), submitted by hand by Coen; a NAS is shared by both clusters.
- **Rules:** one model = one hardware type for all its runs, zero-shot included; fixed micro-batch per (model, method, context) in the frozen config; one container image for both clusters; **bridge cells** check that the two GPU types agree (spec §5.6).
- **Guard [v6.1]:** if the recomputed projection puts markov-2 above **7 days** on 4 GPUs, move more models (next: chronos2-120m, chronos2-synth, timestral-123m) to Denali **before** the stage-1 freeze.
- **Bridge cells** (launch gate) check that the two GPU types give the same gains (|Δg| ≤ 0.005).
- **Chronos-2-Synth** was not in the pilot; it passes the pilot gates (gradient audit, ZS parity, determinism) and gets its LR range test before launch.
- **Queue order [v6]:** by budget inside each tier, 4096 → 32768 → 512 → 64; Part 2 models' full FT first. Denali jobs are submitted on launch day as resumable arrays.
 
### 2.2 Training [v6]
- One protocol table by **nominal** budget × method (spec §5.2) gives LR multipliers, step cap, eval cadence, patience and runs per cell.
- **LR grid:** (lr_div/100) × {1/16, ¼, 1, 4} at budgets 64 and 512; × {¼, 1, 4} at 32768; at 4096 **[diag]**.
- **Step cap:** 2000 at budgets 64/512; at ≥ 4096 **[diag]** (5,000 or 10,000); patience **[diag]** (6, 12 or 20 evaluations).
- Validation every 25 steps. **[v6.1]** Budgets 64 and 512 always get extra early evaluations (64: steps 2, 5, 10, 15, 20; 512: steps 5, 10, 15, 20), since the optimum often comes before step 25.
- Chronos-3 trains with the exact (math) attention kernel; Kairos full FT runs in fp32.
- **Packing:** small models are packed on markov-2. The pilot measured packing gains of 1.3–1.7× (not the 3× assumed in v5).
- The `diag4096` decision rules, and the default if it is late (3-point grid, cap 5,000, patience 6), are in spec §5.1.
 
### 2.3 Horizons
- Short only: M 12, W 8, D/B 30, H and sub-hourly 48, S/physiological 60; M4 uses its own H. Single-pass assertion at load time.
 
### 2.4 Data
- 25 real development datasets, 6 hold-out, synthetic controls (listed in `archive-reference-index.md` §2 until the dataset-ID table exists). One dataset-ID table in the spec **[v6]**.
- **[v6] Synthetic and control datasets:**
  - **nar_pos:** positive control (one configuration, as in the pilot); its λ × σ grid is used for signal validation.
  - **dysts:** **re-added as an exploratory dataset**, outside every confirmatory test, shown in the compression figure. It was dropped in v5 because TiRex-2 saw dysts in pretraining (1%); TiRex-2 is flagged on it.
  - **electricity/H:** a development dataset that also served as the pilot's negative control. Relabelled a **weak, in-distribution control**: descriptive criterion |median g_MASE at 512| < 0.02 per method, with no consequence for the grid.
- Budgets {64, 512, 4096, 32768}. A dataset enters "at 4096" analyses only if its effective budget is ≥ 2048.
- **Unseen series:** 20% of entities on eligible datasets (≤ 21 development). **[v6]** Coverage and group sizes per dataset × budget are computed from the frozen draws before stage 1 (spec §3.6).
- **Sealing:** two sealed areas (development-unseen, hold-out), unsealed in two stages. **[v6]** Sealed test targets are **encrypted**, keys held off the NAS by Coen until each unseal tag.
- **Data audit on all 25 datasets is a launch gate [v6]** (spec §14).
 
### 2.5 Compute and storage [v6]
- **The v5 figures (≈ 900 GPU-h, 3× packing, C7 ≈ 15–20 GPU-h) are stale.** Recompute from the `diag4096` step distributions: per hardware type, with the measured packing factor, the 19th model, the added LR points and the raised cap. C7a at the raised cap is more likely 60–125 GPU-h.
- **Storage table in bytes** (forecasts, ΔW, D14 checkpoints, sampled-index logs, L1 zero-shot forecasts on training-draw windows), with a free-space assertion at 1.5× the estimate before launch.
- **Forecasts are written at run time for every test entity** (primary, unseen into the sealed root, unsampled), so C4 stays computable after weights are discarded. Seed-0 forecasts at unselected LRs are kept (fixed-LR sensitivities).
- **D14 (approved):** all LoRA and head-only adapters; intermediate checkpoints (log-spaced, matched tier, 4096) if the storage budget allows; a frozen probe set.
- **Descoping order [v6]** (frozen; used if the grid is behind on 12-26): budget 64 → budget 32768 for non-Part-2 models → D14 intermediate checkpoints → C7 controls and Shapley. **Never cut:** budget 4096, any seed at 4096, Part 2 ΔW.
 
### 2.6 Freeze checklist and dates [v6]
**Before stage 1 (12-18):**
1. `diag4096` decisions applied by its rules; protocol table filled.
2. Kairos ID (`kairos-23m`), FlowState and Kairos adapter rows from the pilot code; Chronos-2-Synth gates and LR range test.
3. Coen reviews `data/contamination.csv` (needed for P2, D10 and the uncontaminated-pairs sensitivity) **by 12-17**.
4. C4 coverage table from the frozen draws.
5. Compute, storage and hardware projections; guard applied.
6. PCE/SIW definitions confirmed (Coen).
7. Disclosure section and predictions table (§6).
 
**Launch gates (12-18 → 12-19):** data audit; budget-64 smoke arm; bridge cells and packing determinism; resumable-worker kill-and-requeue test; seed-distinctness assertions on the pilot manifest; storage free-space assertion; smoke pass of all datasets on both clusters.
 
**Before stage 2 (12-26):** simulated dry-run at pilot scale (with the draw-noise estimate); independent g-recompute; power/MDE demotions; Shapley search output; module-group YAML.
 
**Dates:**
- stage-1 freeze 12-18; launch 12-19 (Denali arrays submitted that day);
- 12-19 → 12-25: Coen not actively working (quick checks and starting jobs only). The coding session runs markov-2, starts Part 2 as cells appear, writes and dry-runs the analysis code, and sends a daily status-only report;
- stage-2 freeze 12-26 (earlier if ready);
- unseal development-unseen after Families A/B are final; hold-out last;
- cut-off 01-08.
 
---
 
## 3. Part 1
 
### 3.1 Primary target
- Adaptation potential at budget 4096, MASE and WQL. **[v6]** 32768 is a named secondary budget for H-conv and the ladder.
 
### 3.2 Family A
Rows are tagged **primary** (P) or **secondary** (S) **[v6]**. Predictions are in §6.
 
| # | Tag | Hypothesis (direction tested) |
|---|---|---|
| H1 | P | ZS-rank regret < constant-ranking regret (the informative comparison) and > noise floor (a sanity bound) |
| H2–H3 | P | Dataset share > model share (variance ratio; shared draw noise separated) |
| **H-conv [v6.1]** | P | **Carry-over slope β** of log FT error on log ZS error within dataset, estimated from the two test halves with independent seeds: (a) β_full < 1; (b) β_full < β_head. Reported as an estimate with reading bands (upper CI < 0.5 "strong"; 0.5–0.9 "partial"; CI containing 1 "none"; CI above 1 "widening"), decomposed into κ (spread) and r (ranking). Per-dataset values, 32768 secondary |
| H4 | P | Interaction above seed + draw noise **and** replicates across independent seed × test-half combinations. **[v6]** Read against a tuning-resolution floor |
| **Depth-a [v6.1]** | P | LoRA gains more than head-only at 4096 (post-pilot; replicated on the datasets the pilot didn't touch) |
| **Depth-b [v6.1]** | P | Full FT and LoRA are equivalent at 4096 within ±0.02 log points (TOST; same provenance) |
| H6 | S | Harm rate falls with budget (MASE; deployed version given equal weight; second version with harm = g < −floor) |
| H-syn | S | Chronos-2-Synth gains more at 4096; the gap shrinks with budget |
| H-size | S | Within-family slope of g on log params (two-sided) |
| H-method | S | Full FT's advantage over the better constrained method grows with budget, and more for larger models, within family. **[v6]** "Constrained" is almost always LoRA; reported with a TOST equivalence test (full vs LoRA, ±0.02), the head-vs-LoRA selection frequency and a no-cap-hit sensitivity |
 
**[v6] Descriptive results reported with the headlines:**
- **Interaction explained by ZS error:** the share of σ²_model×dataset removed when within-dataset ZS validation error enters the decomposition; σ_dataset vs σ_model + σ_model×dataset in log points.
- **Head-only share:** median over cells at 4096 of g_head / max(g_LoRA, g_full), with a dataset-cluster bootstrap CI.
- **H-cal [v6.1: descriptive, no longer a test]:** how much of the WQL gain is calibration vs resolution, from the recalibration split; the L1 rung carries the calibration story.
- **Floor proxy:** fine-tuned error relative to the best reference model.
 
### 3.3 Model selection
- **Rules:** ZS rank, constant ranking, lasso, TEMPLATE, LogME/Linear-MSE, k-step probe, learning-curve extrapolation, cost-aware top-k. **TimeTic dropped [v6]** (no author code).
- Cross-model choices use WQL over the 9 common quantile levels. Cost reported in A5000-equivalent GPU-seconds.
 
### 3.4 Confirmatory structure [v6]
- **Families and Holm [v6.1]:** A-primary (14 rows), A-secondary (11), B split into **dataset-level (10)** and **pair-level (10)**, C (11), each with its own Holm correction. Bootstrap p-values use B = 2,000, extended to 10,000 near a threshold.
- **Composite tests** are one row with the larger p. **Single-metric tests** (H6, C6) are exempt from the two-metric same-sign rule.
- **Contamination and context sensitivities** for H2–H4 (P2-adjusted; uncontaminated pairs only; C = 512 datasets only) **[v6.1]**.
- **Provenance column** in the frozen Holm table: direction fixed pre-pilot (v4) / post-pilot / post-pilot informed.
- **Leave-out sensitivity:** every confirmatory row is re-estimated without ecg and electricity/H (seen in the pilot); the claim rule requires the same sign there.
- The Family B split and every other Holm decision are frozen at stage 1 and not changed after p-values are seen.
 
### 3.5 Family B signals [v6: D12 applied]
- 10 signals × 2 metrics, unchanged definitions (spec §7).
- **≤ 3 signals in the main text**, as effect sizes with MDEs; the rest in the appendix.
- **MDE demotion:** a dataset-level signal whose detectable correlation with the dataset effect exceeds 0.7 becomes exploratory. MDEs use the draw-noise estimate (§1.1).
- **I1** moves to the dataset-level family (it tests the D-noise coefficient).
- **D10:** a dataset-level contamination covariate (share of the roster that saw the dataset), as a sensitivity.
- D13 (Time-PEFT measure) **rejected**: spectral entropy ≈ D-entropy; multichannel complexity doesn't apply to univariate data.
 
---
 
## 4. Part 2: how far does the gain travel?
 
### 4.1 The specificity ladder
On the same cells (Part 2 models, full FT, budget 4096 primary, 32768 secondary with equal prominence **[v6]**, eligible development datasets), report what fraction of the trained-series gain each rung recovers on dataset B's test windows:
 
| Rung | What it is | Test |
|---|---|---|
| L0 | Zero-shot | — |
| L1 | Zero-shot + recalibration (fitted on the same training draw) | descriptive; defines H-cal |
| L2 | Generic correction: a model fine-tuned on pooled data from **other** datasets | **C7a** |
| L3 | Fine-tuned on B, evaluated on **unseen** series of B | **C4** |
| L4 | Fine-tuned on B, evaluated on trained series of B | reference |
 
- **Single transplants** sit beside L2 as **C5**. The averaged update (former C7b) sits beside L2 as **exploratory [v6]**.
- **[v6] Fractions** are ratios of sums over gain cells with dataset-cluster bootstrap CIs; the ladder is reported only for cells passing the gain-cell rule (floor 0.02).
- **Ordering:** datasets by Part 1's dataset effect. Exploratory regressions of rung fractions on D-atyp, D-noise, P-SIW, the contamination covariate, and **[pending] ZS MASE and ZS PCE** (to test the prediction that recalibration catches up where ZS is accurate but miscalibrated).
- **"Ordered, not additive":** L3 and L4 use different entities' windows.
- **Depth ladder (descriptive):** recalibration → head-only → LoRA → full FT on the same cells.
 
### 4.2 Scope
- **Models:** the matched tier (7; listed in `archive-reference-index.md` §2) plus the Timestral ladder. C4's confirmatory scope = Part 2 models (full FT and LoRA); all 19 models as a sensitivity **[v6]**.
- **Datasets:** C4, C5 and C7a use all eligible development datasets (≤ 21).
- **Gain-cell rule [v6.1]:** cells are chosen on **validation** gain (> 0.02, seeds 1–2), so the test windows that evaluate a contrast never select its cells. A test is "not evaluable" at 4096 if fewer than 30% of cells or 6 datasets qualify; it is then tested at 32768 in the same Holm row, labelled as such.
- **[v6.1] Exploratory rung L1.5:** a linear correction of the frozen ZS forecasts (the P3 ridge, already fitted on the pool), scored on test.
 
### 4.3 Family C (confirmatory) [v6.1: 11 rows]
| # | Hypothesis |
|---|---|
| C4 | Most of the gain is retained on **unseen** series vs trained series (series-specific vs dataset-level learning) |
| C5 | Most of the gain does **not** transfer from a single other dataset (horizon-covered pairs primary) |
| C6 | Harm cells show a larger SIW decrease (overconfidence) than gain cells |
| C7a | A **pooled fine-tune** on other datasets (excluding B's domain and its 3 nearest neighbours) (i) recovers more than half of B's gain; **[v6.1]** (ii) beats the average single transplant (pooling cancels the dataset-specific parts); (iii) gains more than 0.02 on B. The recovered fraction is reported with a CI |
 
**[v6] Symmetric reading** for C4, C5 and C7a: from the 90% CI of each contrast, "recovers / retained" if entirely above 0, "does not" if entirely below 0, otherwise "inconclusive". The one-sided Holm rows are unchanged.
 
**C7a [v6]:**
- donors are trained at their own horizon, as in C5 **[v6.1]**; horizon-covered targets are primary;
- each batch comes from one donor (seeded round-robin, equal quotas);
- the reported interval is a dataset jackknife.
- **Controls kept with C7a:** (1) generic-data fine-tune on a reference corpus (is the "generic" gain just adaptation to the setup?); (2) forecast averaging of the donor-tuned models; (4) the mean of single transplants; (9) donors chosen without excluding neighbours.
 
**Reading C7a:**
 
| C7a | Generic-data control | Reading |
|---|---|---|
| recovers | below C7a | a real generic correction from data |
| recovers | ≈ C7a | the shared part is adaptation to the protocol |
| does not | — | the gain is dataset-specific |
| inconclusive | — | say so |
 
### 4.4 Exploratory
- **Averaged update (former C7b) [v6]:** masked mean of the donors' full-FT updates, α = 1, with the α sweep, random direction, unit-normalised mean, own-update-scaled, seed-soup and forgetting checks. One mechanism figure.
- **C1/C2 location:** Shapley over depth groups on the 10-dataset subset; group-wise mean update.
- **C3:** transfer vs series similarity, domain and **context match [v6]**.
- **Also:** forgetting, the shape/calibration trajectory, the specific component; D6 cross-model per-series gain correlation against the seed-to-seed ceiling (descriptive); the nar_pos "share of headroom closed" figure; dysts.
 
---
 
## 5. Threats to validity
Carried from v5. **[v6] additions:**
- **Under-tuning read as a model effect:** settled at 4096 by the `diag4096` rules; cap-hit rate per run as a covariate; a sensitivity on cells that stopped on their own; a daily alarm on cap-hit and LR-edge rates (validation only).
- **Protocol differs by budget** (grid, cap): a common-protocol sensitivity for H6 and H-method (sub-grid {¼, 1, 4}, seed 0, cap 2000 emulated).
- **Seen development data** (ecg, electricity/H): disclosure and the leave-out sensitivity.
- **Compression as "catching up on exposure":** H-conv restricted to uncontaminated (N-coded) pairs, with P2 as a covariate.
- **Two GPU types:** bridge cells; hardware is constant within a model.
- **Tests that are near-certain at this noise level** (H4, H1(c), H-cal): reported with effect sizes and practical readings; H4 against a tuning-resolution floor.
- **Scope:** Chronos models run with cross-learning off; in-context adaptation is the obvious alternative to fine-tuning and is out of scope.
 
## 6. Disclosure and predictions [v6]
 
### 6.1 What was seen before the freeze
- The pilot (round 3, 12-13): 18 models × 3 methods × budgets {512, 32768} × {nar_pos, dysts, ecg, electricity/H}, test metrics included. ecg and electricity/H are **development datasets**; the electricity/H pipeline was fixed after its results were viewed.
- dysts was used in the pilot although it had been dropped from the plan (TiRex-2 contamination); it is re-added as exploratory.
- The LR range-test datasets (Electricity, M5, MIT-BIH) are development datasets.
- `diag4096` (budget 4096, ecg and nar_pos, seed 0): ecg decisions used validation quantities only; ecg test metrics at 4096 were not read before the freeze. *(If any were viewed, say so here.)*
- Hypotheses changed after the pilot: the thesis was reworded; H-conv became an estimand with reading bands; C7b was demoted; H-method gained an equivalence statement.
- The timing of v5 relative to the pilot results (both 12-13) is stated from the git and job timestamps.
 
### 6.2 Predictions
| Prediction | Pre-pilot (v4/v5) | Post-pilot (dated 2026-12-14) | Outcome |
|---|---|---|---|
| H-conv β at 4096 (head / LoRA / full) | Claude: full ≈ 0.1–0.4, head near 1 | Coen: 0.8 / 0.7 / 0.6 (after seeing the crude pilot slopes) | |
| H-conv β at 32768 | — | Coen: 0.8 / 0.7 / 0.6 | |
| κ (spread) at 4096 and 32768 | — | Coen: same as β, 0.8 / 0.7 / 0.6 (implies r ≈ 1: rankings survive) | |
| Per-dataset full-FT slopes at 4096 (25 datasets) | — | Coen: ~10 < 0.8, ~10 ≈ 1, ~5 > 1 | |
| H-method / depth | Coen: head-only ≥ 80% of potential. Claude: constrained small, full FT large | Coen: head-only share < 0.20; full − LoRA ≈ 0, little growth with budget | |
| Recalibration rung L1 | — | Coen: recovers 20% of the WQL gain and < 10% of the MASE gain; share constant across budgets; at 64 about +0.01 log points of WQL on average, inconsistent across datasets; ties head-only and LoRA where ZS MASE is low and PCE high; R3 5–10% better than R2 | |
| Depth ladder ordering | — | Coen: recalibration ≤ head-only ≤ LoRA ≈ full on most datasets | |
| H2–H3 shares | Coen: model 10–20%, dataset 30–60%. Claude: model 3–10%, dataset 50–70% | — | |
| H1 | Coen: ZS hard to beat. Claude: Spearman ≈ 0.6 → 0.4 | — | |
| H4 | Coen: yes. Claude: mainly at ≥ 4096 | — | |
| H6 | Coen: drift/noise. Claude: ~40% → ~20% | — | |
| H-syn | Coen: larger gain. Claude: +0.05 | — | |
| H-size | Coen: bigger → more. Claude: raw falls, adjusted flat | — | |
| Long-horizon note (D15, future work) | — | Coen: multi-pass models will diverge and improve less under fine-tuning | |
 
"Post-pilot" entries are **expectations**, not a priori predictions. The tests are directional and were frozen before the main grid.
 