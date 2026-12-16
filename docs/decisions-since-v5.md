# Decisions since v5 (2026-12-13 15:30 → 2026-12-14 17:25): to apply in v6
 
All items below are **approved by Coen** unless marked **[pending]**. These decisions are applied in v6/v6.1 (`research-plan-v6.md`, `protocol-v6.md`). v5 is archived; see `archive-reference-index.md` for where it is and for the round-3 decision IDs (D1–D15) cited below.
 
## A. Round-3 items still pending in v5, now settled
1. **TimeTic dropped.** No author code exists.
2. **D6 approved:** cross-model per-series gain correlation within a dataset, against the seed-to-seed ceiling. Descriptive.
3. **D10 approved:** dataset-level contamination covariate (share of the roster that saw the dataset). Sensitivity analysis.
4. **D12 approved:**
   - ≤ 3 Family B signals in the main text, as effect sizes with MDEs;
   - Holm for Family B split into dataset-level (8 rows) and pair-level (12 rows);
   - MDE demotion threshold = detectable correlation with the dataset effect > 0.7.
   - The split is frozen before the grid and will not be changed after p-values are seen.
5. **D13 rejected.** Time-PEFT's measures are spectral entropy (≈ D-entropy) and multichannel complexity (not relevant to univariate forecasting).
6. **D14 approved:** save intermediate checkpoints (plus adapters, probe set). The storage budget is still to be worked out before the main run.
7. **D15:** write the H = 720 teacher-forcing/inference divergence note. PI prediction for a future long-horizon study: multi-pass models will diverge and improve less under fine-tuning.
8. **H-conv addition:** the primary model regresses on **ZS validation** error (P1). Add an **exploratory** version on **ZS test** error, to see whether the two diverge.
 
## B. Pilot decisions (pilot report §9)
1. **Long-horizon teacher forcing:** moot (short horizons only).
2. **LR grid:**
   - budgets 64 and 512: (lr_div/100) × {1/16, ¼, 1, 4} (one point added below the old grid);
   - budget 32768: keep × {¼, 1, 4} (top-edge selection is attributed to the step cap; ×4 the top LR with a 10k cap was worse in 14/19 diagnostic runs);
   - budget 4096: **[pending]** decided by the `diag4096` diagnostic (below), applying the edge rule at 4096;
   - the §5.1 edge rule is rewritten to apply per budget (as written, both edge rules fired and the outcome was undefined).
3. **Step cap for budgets ≥ 4096: [pending]** raise from 2000; 5,000 vs 10,000 to be chosen from `diag4096`. Budgets 64/512 keep 2000. Cap-hit rates reported per method.
4. **Eval cadence:** every 25 steps, patience 6 (as in v5 spec; the pilot used 50/5).
5. **Hardware:** the large tier (≥ 150M params) + TiRex-2 run on the school cluster's RTX Pro 6000s (credits), submitted manually by Coen; the rest on markov-2 (8× A5000, 4–8 usable). A NAS is shared by both clusters. Rules: one model = one hardware type for all its runs, ZS included; rerun ZS parity (C4) and determinism (C5) on the Pro 6000 for moved models; pack small models (3–4 runs/GPU) with a determinism check under packing.
6. **Chronos-3 exact (math) SDPA kernel kept** in training (fused kernel gave up to 4% MASE nondeterminism, ~10× the seed SD).
7. **Data audit on all 25 datasets as a launch gate:** scale/NaN audits, leading-NaN share, zero-loss-weight window share, zero-scale MASE windows, exact train/test duplicate targets, §13.1 manifest asserts.
8. **Slurm:** a worker that resumes at run level (requeue, skip finished runs, restart unfinished runs from scratch, so results stay bit-identical).
9. **Negative control:** keep electricity/H, relabelled a weak, in-distribution control; pass criterion = median gain at 512 within noise. The leakage guard is the split/overlap checks in item 7.
 
## C. Pre-freeze diagnostic `diag4096` (submitted 2026-12-14, results pending)
- ecg and nar_pos only (already seen), 18 models × 3 methods, budget 4096, seed 0, 5-point LR grid × {1/16, ¼, 1, 4, 16}, eval 25 / patience 6, cap 10,000, with best-so-far snapshots at 2000 and 5000 to emulate those caps.
- Reports: edge rates on the 3-point sub-grid; regret of 3-point vs 5-point; best/stop step distributions; cap-hit rates; gains from 2000 → 5000 → 10000; distinct-window coverage; updated cost projection.
- Optional Arm B: ecg at 32768, pilot-selected LR, cap 10k.
 
## D. PI predictions (dated 2026-12-14, made **after** seeing the pilot report; H-conv also after seeing the crude pilot slopes in the pilot report's condensed appendix B)
- **H-conv** slope at 4096 (primary model, validation P1, disattenuated): head-only 0.8, LoRA 0.7, full FT 0.6.
- **H-method:** head-only gain share (median over cells at 4096 of g_head / max(g_LoRA, g_full)) < 0.20. Full FT's advantage over LoRA: ≈ 0, little growth with budget. (Pre-pilot prediction "head-only ≥ 80% of potential" is kept on record.)
- **Recalibration rung L1** (R2, fitted on the training draw): recovers 20% of the WQL gain and < 10% of the MASE gain; the share is constant across all budgets including 64; at 64 it beats nothing and ties only where a fine-tuning method fails to improve beyond noise; R3 (context-conditional) is 5–10% better than R2.
 
## E. Known corrections / flags for v6
- The plan's coverage figure (only 22–35% of the 32768 draw sampled) is stale: pilot 32768 runs ran ~1,100–2,000 steps × batch 32, i.e. roughly 66–86% distinct coverage. `diag4096` will measure it.
- The pilot ran 18 FMs; the plan's roster is 19 (Chronos-2-Synth not in the pilot).
- electricity/H and ecg are main-grid **development** datasets whose pilot results have been seen; the preregistration must say so.
- dysts was dropped from the plan in v4 but used as the pilot's OOD synthetic dataset.
- Kairos size: the pilot used kairos-23m.
 
## G. Round-4 review decisions (2026-12-14 18:19; see `review-round4-synthesis.md`)
- **`diag4096` amendment sent** to the pilot session: ecg reported on validation only; Arm C added; Arm B mandatory on 7 models.
- **Approved:**
  - D-R4-1 `diag4096` decision rules (to be sent before the report is read);
  - D-R4-2 thesis reworded ("fine-tuning compresses, but doesn't erase, zero-shot differences; how much and where");
  - D-R4-3 H-conv as an estimand (IV estimator primary, cluster bootstrap, per-dataset slopes, reading bands, placebo);
  - D-R4-6 C7b to exploratory (C7a keeps controls 1, 2, 4, 9);
  - D-R4-8 symmetric three-way reading for C4/C5/C7a;
  - D-R4-10 middle path: only C7b leaves the Holm tables; I1 moves to the dataset-level B family; rows tagged primary/secondary; three headline results named;
  - D-R4-11 two-stage freeze (stage-2 date: see pending);
  - D-R4-12 dysts back as an exploratory dataset;
  - D-R4-13 Part 2 pulled forward; queue by budget (4096 → 32768 → 512 → 64), Part 2 full FT first;
  - D-R4-14 private go/no-go date 01-10 (not in the preregistration);
  - D-R4-15 descoping order;
  - D-R4-16 contamination sensitivity for H-conv (Coen reviews `contamination.csv` before the freeze);
  - D-R4-17 floor proxy + nar_pos headroom figure (exploratory);
  - **all blocking fixes R4-E1–E9 and all important/minor fixes R4-E10–E38 (batch).**
- **Approved 18:30:**
  - D-R4-3 IV estimator (confirmed); D-R4-4 share of the interaction explained by ZS error (descriptive);
  - D-R4-5 practical floor: gain cell g > max(2·SE_tot, 0.02), SE_tot includes a test-window (entity) bootstrap;
  - D-R4-6 C7b exploratory with the small control set;
  - D-R4-7 C7a: donors trained at B's horizon where possible, one donor per batch (seeded round-robin, quotas), dataset jackknife interval; **no pooled 32768 arm**;
  - D-R4-9 option (a): keep H-method rows; add TOST equivalence full vs LoRA (±0.02), head-vs-LoRA selection frequency, no-cap-hit sensitivity, head-only share with CI as a headline descriptive;
  - D-R4-17 confirmed.
- **Dates:** stage-1 freeze 12-18; launch 12-19 with all Denali jobs submitted as resumable arrays that day; 12-19 → 12-25 the coding session runs markov-2, starts Part 2 as cells appear, writes and dry-runs the analysis code without reading development test metrics; daily status-only report; **stage-2 freeze 12-26** (earlier if progress allows). Coen is not actively working 12-19 → 12-25 (quick checks and starting jobs only).
- **dysts:** dropped from v5 because TiRex-2 saw dysts in pretraining (1%). Re-added as exploratory; TiRex-2 flagged on it.
- **New fact (coding session):** the pilot's seed SD (median 0.001–0.004) is initialisation/order/dropout noise only; **the pilot used one draw per budget**, so draw noise is unmeasured. Main-grid seeds include it.
- **Draw noise:** estimated for free from the main grid's validation losses in the first days (seeds 1–2 have their own draws); fed into the power/MDE simulation and the dry-run before stage 2. No outcome data read.
- **D-R4-18, PI predictions (2026-12-14 18:37; made after the pilot report, the crude pilot slopes and the round-4 reviews):**
  1. Per-dataset full-FT slope at 4096 across the 25 datasets: ~10 clear convergence (slope < 0.8), ~10 no convergence (slope ≈ 1), ~5 divergence (slope > 1).
  2. Depth ladder recalibration ≤ head-only ≤ LoRA ≈ full holds on most datasets; recalibration ties head-only and LoRA where ZS MASE is low and ZS PCE is high (accurate but miscalibrated ZS).
  3. Recalibration (L1) at budget 64 improves WQL by ~0.01 log points on average, inconsistently across datasets, varying with ZS MASE and PCE.
  4. Slopes at 32768: head-only 0.8, LoRA 0.7, full 0.6 (same as at 4096).
 
## H. Gemini review decisions (2026-12-14 22:20; see `review-round4-gemini-assessment.md`)
- **Approved and applied in v6.1:**
  - G1: β stays the headline (Coen); κ (spread) and r (ranking) reported, with the wording rule ("compresses" only if κ < 1, "reshuffles" only if r < 1); split-half estimator as [default]; dataset-cluster bootstrap; validation-IV a sensitivity. Coen: assume the β predictions hold for κ.
  - G2 reference corpus restored, with manifest and disjointness check. G3 Part 2 eligibility on validation gain. G5 unconditional early evaluations. G6 (1|f:dataset), test-noise-corrected interaction, A-primary/A-secondary, sequential bootstrap. G7 depth rows (A-primary) and H-cal descriptive; **B-dataset unchanged** (D12 rule stands). G8 contamination sensitivities. G9 audits (amplitude, offset ratio) and trainable-fraction logging; no series-normalised WQL sensitivity (MASE covers it). G10 bridge cells and container test by 12-17, extra bridge cell, locked matmul flags; chronos3-156m stays on Denali. G11 L1 storage; frozen eligibility counts; **if markov-2 > 7 days, move more models to Denali** (not cut budget 64). G12 context sensitivity and L1.5 rung. G13 main-text scope **not locked**.
- **Approved 22:27 and applied:** G3 shrunk seed SD (k = 4), symmetric ±0.02 harm floor, 3-seed g_BB. G4: **added** C7a rows "beats the average single transplant" and "> 0.02", keeping the "> half" row (Family C = 11 rows); donors at their own horizon. G9 audit only, act only if a dataset is extreme. G10: no hardware measures beyond the bridge cells approved in R4-E19 (extra bridge cell, matmul-flag lock and the 12-17 deadline withdrawn).
- **Still [default]:** the split-half β/κ/r estimator.
 
## F. Freeze items still open
FlowState/Kairos adapter rows; module-group YAML; H-cal check; PCE/SIW confirmation; Shapley-subset search; storage budget (D14); simulated dry-run; the §13 automated checks; the H = 720 note.
 
**Dates:** freeze 12-18 (hard limit 12-20), launch 12-19; ICML deadline 2027-01-22; experiments by ~01-08.
 