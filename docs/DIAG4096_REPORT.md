# diag4096: pre-freeze diagnostic (LR grid at 4096, step cap, coverage)

2026-12-15. Arms A (432 runs), C (14), B (14), all status ok. Jobs 43635/43636 (A), 43660 (C), 43661/43667 (B), markov-2.
Rules: frozen 2026-12-14 in `docs/DECISIONS.md` (commit ecb7af7), interpretations (i)–(vii) (ecb7af7, 0c2b1b3), all committed
before any rule input was computed. **No decision has been applied and no config changed.**

**ecg hygiene.** ecg test metrics are stored in the row files but are blanked at load (`scripts/diag4096_report.py: load`, asserted).
No ecg test number appears in this report, the tables, the figures or any printout. Every ecg quantity below is validation loss,
step counts or coverage. nar_pos test metrics are shown.

Tables: `results/diag4096/summary/` (`tables.md`, `rules.md`, `cost.md`, `numbers.json`, `armA_selection.csv`,
`arm{B,C}_emulation.csv`, `armC_vs_armA_check.csv`). Figures: `docs/figs/diag4096/`. Regenerate:
`CUDA_VISIBLE_DEVICES="" python scripts/diag4096_report.py && CUDA_VISIBLE_DEVICES="" python scripts/diag4096_cost.py`.

**Replay check.** Arm C replays Arm A's batch stream, because the sampler key uses the 5-point lr_idx. Replaying patience 6 on Arm C's
no-stop curves reproduces Arm A's best step in 14/14 runs. Validation loss agrees within 3e-5 (relative; bf16 nondeterminism).

## Decisions under the frozen rules

| decision | outcome | rule that fired |
|---|---|---|
| Patience | **6** | Rule 1: 6 is the smallest passing value. Pooled Arm C at cap 10000: median r 0.014%, p90 r 0.945% (LoRA alone p90 0.993%: borderline) |
| Step cap, 4096 | **2000** | Rule 2: cap-hit 0% (Arm C and Arm A, LoRA and full), r unchanged across caps |
| Step cap, 32768 | **5000** | Rule 2: no cap qualifies, so 10,000. Then the cost check: 10,000 puts markov-2 at 13.5 days on 4 GPUs (> 8), so 5,000 |
| LR grid at 4096, head | {×1/4, ×1, ×4} | Rule 3: neither edge fires |
| LR grid at 4096, LoRA | {×1/4, ×1, ×4} | Rule 3: neither edge fires |
| LR grid at 4096, full | {×1/4, ×1, ×4} | Rule 3: neither edge fires |

Rule 4 (default) did not fire anywhere. The full rule tables are in `results/diag4096/summary/rules.md`.

**Flags for you. These are not applied.**

1. **The 32768 failure is a patience effect, not a cap effect.** Under patience 6, no Arm B run gets anywhere near any cap. The median
   stop is at step 925, the latest best step at 1,700, and cap-hit is 0% at every cap. So r is identical at 2000, 5000 and 10000 (LoRA median
   1.85% / p90 5.56%; full 2.09% / 5.07%). Without early stopping, 5 of 14 runs are still improving at step 8,300 or later
   (chronos2-28m both methods, chronos3-25m LoRA, kairos-23m both methods). Even patience 20 fails rule 2 at 32768 (p90 1.7–2.0% at
   cap 5000). Rule 1 picks patience from 4096 only, so it cannot see this. Cap 5000 versus 2000 makes no difference at patience 6 for
   these 7 models.
2. **The cost check's fallback does not reach its target.** At cap 5000 the projection is 13.4 days for markov-2 (split scenario, plain,
   4 GPUs, context mix). 8 days is exceeded under every cap, because under patience 6 the cap barely changes run length.
   Only the 512-context projection with packing gets under 8 days (6.1).
3. **Patience 6 passes rule 1 by 0.007 pp on LoRA p90** (0.993% vs 1.0%). The pooled p90 is 0.945%.

## 1. LR selection at 4096 (Arm A, seed 0, patience 6)

**(a) Edge share on the 3-point sub-grid {×1/4, ×1, ×4}**, selection at cap 10000. The same at cap 2000 except nar_pos head (6% / 22%)
and full top (72%).

| dataset | subset | head bottom / top | LoRA bottom / top | full bottom / top | all |
|---|---|---|---|---|---|
| ecg | all 18 models | 50% / 6% | 33% / 33% | 39% / 22% | 41% / 20% |
| ecg | N-coded (13) | 38% / 8% | 23% / 46% | 31% / 31% | 31% / 28% |
| nar_pos | all 18 | 22% / 17% | 11% / 72% | 6% / 56% | 13% / 48% |

nar_pos is reported but does not enter rule 3. It ran only on the 3-point grid, because you dropped its edges.

**(b) 5-point grid on ecg.** Shares are the 5-point argmin outside {1/4, 1, 4}; regret = L(3-point choice) / L(5-point choice) − 1, in
validation loss.

| cap | method | outside 3-pt | at ×1/16 | at ×16 | regret median | regret max | share > 0.5% |
|---|---|---|---|---|---|---|---|
| 10000 | head | 22% | 22% (4) | 0% | 0.00% | 0.11% | 0% |
| 10000 | LoRA | 6% | 0% | 6% (1) | 0.00% | 0.97% | 6% |
| 10000 | full | 6% | 6% (1) | 0% | 0.00% | 0.04% | 0% |
| 2000 | head | 6% | 6% (1) | 0% | 0.00% | 0.06% | 0% |
| 2000 | LoRA | 6% | 0% | 6% (1) | 0.00% | 0.97% | 6% |
| 2000 | full | 6% | 6% (1) | 0% | 0.00% | 0.04% | 0% |

The rule 3 inputs at the chosen cap 2000 are ×1/16 share ≤ 6% (threshold 30%) and p90 one-sided regret 0.00% (threshold 1%), so
nothing fires. Head at cap 10000 is the closest case: 4 of 18 at ×1/16, still below 30%. The extra ×1/16 points only win when the
head is allowed to train past 2000 steps. In every case the regret is at most 0.11%.

**(c) Cap 2000 vs 10000.** The 3-point selection changes in 6 of 108 (dataset, model, method) pairs.

![ecg val vs LR](figs/diag4096/ecg_val_vs_lr.png)

## 2. Step cap

**Arm A (patience 6), at the LR selected on the 3-point grid (cap 10000).**

| dataset | method | best step median / p90 / max | stop step median / p90 / max | cap-hit 2000 / 5000 / 10000 |
|---|---|---|---|---|
| ecg | head | 825 / 1733 / 2975 | 975 / 1883 / 3125 | 11% / 0% / 0% |
| ecg | LoRA | 400 / 1048 / 1625 | 550 / 1198 / 1775 | 0 / 0 / 0 |
| ecg | full | 275 / 868 / 1525 | 425 / 1018 / 1675 | 0 / 0 / 0 |
| nar_pos | head | 1700 / 3055 / 6050 | 1850 / 3205 / 6200 | 44% / 6% / 0% |
| nar_pos | LoRA | 800 / 1228 / 1400 | 950 / 1378 / 1550 | 0 / 0 / 0 |
| nar_pos | full | 388 / 2168 / 2925 | 538 / 2318 / 3075 | 17% / 0% / 0% |

Gain from raising the cap, as the log ratio of the shorter cap's loss to the longer one's (median / max over models):

| | 2000 → 5000 | 5000 → 10000 | 2000 → 10000, share > 0.5% |
|---|---|---|---|
| ecg head (val) | 0.00% / +0.16% | 0 / 0 | 0% |
| ecg LoRA, full (val) | 0 / 0 | 0 / 0 | 0% |
| nar_pos head (test MASE) | 0.00% / +2.42% | 0.00% / +0.37% | 28% |
| nar_pos full (test MASE) | 0.00% / +1.28% | 0 / 0 | 11% |
| nar_pos LoRA | 0 / 0 | 0 / 0 | 0% |

On the 5-point grid's selection, ecg head hits cap 2000 in 28% of runs and gains up to +1.29% (val) from 2000 → 10000. In 0 of 162
nar_pos runs is a longer cap's checkpoint more than 0.5% worse on test.

![best step](figs/diag4096/best_step_by_method.png)

**Arms C (4096) and B (32768): no early stopping to 10,000 steps, patience and cap replayed offline.**
r = L(cap, patience) / L(10000, no stop) − 1, validation loss. Rows show cap 10000; cap-hit is shown where it is nonzero.

| arm | method | patience 6: r median / p90 | patience 12 | patience 20 | median stop (p6 / p12 / p20) | cap-hit at 2000 (p6 / p12 / p20) |
|---|---|---|---|---|---|---|
| C 4096 | LoRA | 0.03% / 0.99% | 0.00% / 0.44% | 0.00% / 0.22% | 950 / 1125 / 1375 | 0 / 14% / 14% |
| C 4096 | full | 0.00% / 0.73% | 0.00% / 0.13% | 0.00% / 0.08% | 400 / 550 / 750 | 0 / 0 / 29% |
| B 32768 | LoRA | 1.85% / 5.56% | 1.77% / 3.96% | 0.23% / 1.98% | 925 / 1850 / 3050 | 0 / 14% / 86% |
| B 32768 | full | 2.09% / 5.07% | 0.71% / 3.31% | 0.11% / 1.66% | 925 / 1675 / 2425 | 0 / 29% / 86% |

At 5000 and 10000 the cap-hit is 0% for every arm and patience. Best step without early stopping:
- Arm C: 150 to 4,800 steps; only kairos-23m LoRA is past 3,000.
- Arm B: 1,275 to 9,925 steps; 7 of 14 runs are past 3,000.

Per-model detail is in `arm{B,C}_emulation.csv`.

![Arm C](figs/diag4096/armC_patience_cap.png) ![Arm B](figs/diag4096/armB_patience_cap.png)

## 3. Coverage (v5 with-replacement sampler)

Distinct sampled windows up to the ft_effect step, as a share of the budget draw. Entities = MIT-BIH records (ecg) or series (nar_pos)
with at least one sampled window. Selected-LR runs.

| budget | dataset | method | ft_effect step median | window coverage median (min–max) | entity coverage |
|---|---|---|---|---|---|
| 4096 | ecg | head | 825 | 99.8% (54.6–100%) | 100% |
| 4096 | ecg | LoRA | 400 | 95.5% (44.6–100%) | 100% |
| 4096 | ecg | full | 275 | 88.3% (32.3–100%) | 100% |
| 4096 | nar_pos | head / LoRA / full | 1700 / 800 / 388 | 100.0% / 99.8% / 95.6% | 100% |
| 32768 | ecg (Arm B, p6) | LoRA | 775 | 53.3% (44.2–68.3%) | 100% |
| 32768 | ecg (Arm B, p6) | full | 775 | 53.0% (28.9–80.9%) | 100% |

The measured coverage matches the with-replacement expectation 1 − exp(−32·step/b) to within 0.4 pp. Every entity is seen in every run.
At 32768, about half of the drawn windows are seen before the ft_effect step under patience 6.

The pilot's epoch-shuffled sampler, by contrast, saw 100% of the draw at its ft_effect step at both 512 and 32768. At the pilot's 32768
best steps, the v5 sampler would have covered 67–84%. Full table: `tables.md` §3.

## 4. Cost projection (A8 model, measured steps)

The A8 fits and calibration are unchanged. The inputs that change:
- steps at 4096: Arm A (patience 6) at the cap;
- steps at 32768: the 4096 steps × (Arm B / Arm C) median stop ratio: LoRA and head 0.90, full 2.31;
- steps at 64 and 512: the A8 fit × 0.8, with a floor of 175;
- eval every 25;
- grid: {1/16, 1/4, 1, 4} at 64 and 512, 3 or 5 points at 4096, 3 points at 32768, plus 2 seeds per cell;
- 25 datasets, horizon 48.

Plain days at packing 0.85, packed days in brackets. One cap applies to both 4096 and 32768.

| cap | 4096 grid | context | all on A5000: GPU-h / days on 4 GPUs | split, markov-2 part: GPU-h / days on 4 GPUs | offloaded tier GPU-h |
|---|---|---|---|---|---|
| 5000 | 3-pt | 512 | 1,248 / 15.3 (10.8) | 865 / 10.6 (6.1) | 383 |
| 5000 | 3-pt | 2048 | 2,093 / 25.6 (19.4) | 1,328 / 16.3 (10.0) | 765 |
| 5000 | 3-pt | mix | 1,671 / 20.5 (15.1) | 1,096 / 13.4 (8.0) | 574 |
| 5000 | 5-pt | mix | 2,042 / 25.0 (18.4) | 1,343 / 16.5 (9.8) | 699 |
| 10000 | 3-pt | mix | 1,688 / 20.7 (15.3) | 1,099 / 13.5 (8.1) | 589 |
| 10000 | 5-pt | mix | 2,082 / 25.5 (18.8) | 1,353 / 16.6 (9.9) | 728 |

On 8 GPUs the split markov-2 part is 6.7 days (3-pt, mix). The 5-point grid at 4096 adds about 22% to the GPU-hours.

The previous A8 estimate (1,049 GPU-h) was for context 512 only, with cap 2000 and cadence 50/5. Here the comparable 512 figure is
1,248–1,264 GPU-h, higher because of the 25/6 cadence and the measured step counts. All rows: `results/diag4096/summary/cost.md`.

## 5. Anomalies

- Divergences:
  - Arm A: kairos-23m full at ×16, non-finite loss at step 144.
  - Arm C: kairos-23m full at ×1, non-finite loss at step 8,246 in the no-stop run, long after its best at 2,750. Under any replayed
    patience it would have stopped first.
  - Arm B: none.
- One stale-claim event: 4 tirex2 ecg tasks were claimed by low.p workers that were then preempted. The workers released the claims
  on requeue and all 4 tasks completed.
- Arm B's LRs come from the pilot's selection, made at cap 2000 with eval 50 / patience 5 and the epoch sampler. Arm C's come from
  Arm A's 3-point selection.
- Not a diag4096 issue, reported earlier: the pilot used data_seed 0 for all seeds, so its seed-sd underestimates v5's SE_seed.
