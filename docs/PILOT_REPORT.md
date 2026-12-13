# Pilot report (round 3, 2026-12-13)

18 foundation models × {head, LoRA, full} × budgets {512, 32768} × 4 datasets, with the full run structure per cell (3 LRs at seed 0 → the LR with the best ft_effect validation loss → seeds 1 and 2 at that LR). References: N-BEATS trained from scratch (full only) and capped AutoARIMA. **440 cells, 2,200 runs, 89.9 A5000 GPU-h** (jobs 43536, 43549, 43557; positive-control diagnostic 43565). Tables and figures come from `scripts/pilot_report.py` → `results/pilot/summary/` (`tables.md`: every cell; `breakdown.md`; `numbers.json`; `cells.csv`/`runs.csv`) and `docs/figs/pilot/`.

**Headline.** Fine-tuning helps on both OOD datasets for every model, far above seed noise. **Go criterion: PASS**: 99% (dysts) and 98% (ecg) of foundation-model cells are positive by more than 2 seed-sd, and 18/18 models are majority-positive on each. The positive control is learned by every model but plateaus about 20% above the oracle (diagnosed below; not a bug). The negative control is ~0 at budget 512 and +5–8% at 32768, with no leakage found. Two data-pipeline bugs surfaced during the pilot, both on electricity/H only; they were fixed and the dataset rerun (see "Pilot incidents").

Definitions (fixed before the pilot ran): gain g = log(err_ZS / err_FT), > 0 = FT helps. "deployed" = best validation checkpoint including step 0 (= ZS); "ft_effect" = best over steps > 0. Cell gain = mean ± sd over the 3 seeds at the selected LR. "Above noise" = |mean gain| > 2 × seed sd. Medians over foundation-model cells exclude N-BEATS: its step 0 is a random init, so its "gain" is meaningless (its absolute MASE is reported as a reference instead).

## 1. Gate table

| Gate | Status | Evidence |
|---|---|---|
| C1 grad / param audit | PASS 55/55 | `results/r3/gates/summary.md`, rows `results/r3/gates/c1/`. Structural zero-grad patterns are declared per adapter and verified ≤1e-6 of the max grad; frozen params are bit-identical after 20 steps; LoRA merge reproduces the forward to <1e-3; head-only touches only the head |
| C2 overfit 32 windows | PASS: 51 pass + 17 head plateaus (allowed, reported); 2 long-horizon misses | `results/r3/gates/summary.md`. Every H 48 case passes on both conditions. Misses at H 720: kairos LoRA (TF −84% / inference −88%; rank-8 capacity) and moirai2 full (inference transfer 0.73, the C3 TF/AR gap) |
| C3 TF vs inference | PASS 8/12 at H 720; not relevant to the pilot | `results/r3/gates/summary.md` (job 43527). Every pilot horizon (48/60) is a single pass for every model, where TF ≡ inference. Long-horizon TF for rollout models is an open decision (§9) |
| C4 ZS reproduction | PASS | `results/gates/c4_parity.md` (library predict: rel. diff 0, ≤2.7e-7 for TimesFM-2.5 at H 480); `results/gates/c4_published.md` (published GIFT-Eval numbers reproduced, e.g. TimesFM-2.5 m4_hourly 0.734 = 0.734, Moirai-2 0.809 = 0.809) |
| C5 determinism | PASS 55/55 | Same seed → bit-identical test MASE; seed 1 differs. Chronos-3 needed the SDPA math kernel in training (the fused backward with dropout was nondeterministic, up to 4% MASE) |
| C6 LR sanity | PASS on selection; 34/55 interior U, 21 edge on near-flat curves | The 3-point grid's best is within 0.5% of the full sweep's best in 54/55 (max 0.98%; this regret criterion was added post hoc). Divergence is detected, logged and never selected. Led to the LR rule change /10 → /100 |
| A1–A8 | PASS | `docs/HANDOFF.md` gate log |

Pilot-wide sanity: 2 of 2,200 runs diverged (kairos-23m full at its top LR, 32768, dysts and ecg: non-finite gradient at step ~600). Both were excluded by selection. No cell is "all diverged".

## 2. Results per dataset

| dataset (role) | cells | median g_ft (MASE) | median g_dep | median g_ft (WQL) | cells above noise | positive above noise | models majority-positive | median seed sd | GPU-h |
|---|---|---|---|---|---|---|---|---|---|
| nar_pos (positive control) | 110 | +0.212 | +0.212 | +0.197 | 100% | 100% | 18/18 | 0.0033 | 29.2 |
| dysts (OOD synthetic) | 110 | +0.070 | +0.070 | +0.070 | 99% | 99% | 18/18 | 0.0038 | 26.1 |
| ecg (OOD real) | 110 | +0.058 | +0.058 | +0.059 | 98% | 98% | 18/18 | 0.0014 | 23.4 |
| electricity/H (negative control) | 110 | +0.008 | +0.004 | +0.009 | 65% | 50% | 7/18 | 0.0026 | 11.2 |

By method × budget (median g_ft; share positive above noise), from `breakdown.md`:

| dataset | head 512 | LoRA 512 | full 512 | head 32768 | LoRA 32768 | full 32768 |
|---|---|---|---|---|---|---|
| nar_pos | +0.032 (100%) | +0.165 (100%) | +0.162 (100%) | +0.096 (100%) | +0.322 (100%) | +0.328 (100%) |
| dysts | +0.009 (94%) | +0.059 (100%) | +0.052 (100%) | +0.044 (100%) | +0.247 (100%) | +0.259 (100%) |
| ecg | +0.010 (89%) | +0.047 (100%) | +0.048 (100%) | +0.028 (100%) | +0.142 (100%) | +0.141 (100%) |
| electricity/H | −0.002 (22%) | +0.005 (67%) | +0.016 (61%) | +0.002 (33%) | +0.057 (72%) | +0.080 (44%) |

![gain heatmap](figs/pilot/gain_heatmap.png)

(Each panel has its own colour scale; N-BEATS is omitted because its step 0 is a random init.)

Gains grow with budget for every method; LoRA ≈ full ≫ head. Deployed equals ft_effect on every OOD and positive-control cell (deployed was never the ZS checkpoint there); on electricity/H, 34% of cells deploy the ZS weights.

![gain vs size](figs/pilot/gain_vs_size.png)

Absolute test MASE references (`breakdown.md`):

| dataset | FM ZS median / best | FM ft 512 median / best | FM ft 32768 median / best | N-BEATS 512 / 32768 | AutoARIMA |
|---|---|---|---|---|---|
| nar_pos | 0.483 / 0.414 | 0.425 / 0.379 | 0.354 / 0.334 | 0.554 / 0.391 | 0.670 |
| dysts | 2.359 / 1.992 | 2.258 / 1.783 | 1.942 / 1.167 | 3.180 / 2.574 | 3.057 |
| ecg | 1.609 / 1.410 | 1.547 / 1.338 | 1.435 / 1.230 | 2.549 / 1.864 | 1.918 |
| electricity/H | 1.004 / 0.854 | 0.977 / 0.857 | 0.943 / 0.839 | 1.440 / 1.149 | 1.134 |

Fine-tuned foundation models beat N-BEATS from scratch at both budgets on every dataset, and zero-shot foundation models already beat N-BEATS and AutoARIMA everywhere except nar_pos at 32768, where N-BEATS (0.391) beats the median ZS model (0.483) but not the fine-tuned ones.

The per-cell table (ZS / deployed / ft_effect test MASE, gains for both checkpoints with seed mean ± sd, WQL gain, ZS/ft PCE, selected LR and grid index, steps, GPU-min) is in the appendix and in `results/pilot/summary/tables.md`; mean 80% interval widths are in `cells.csv`.

## 3. Seed-noise floor

![gain vs seed noise](figs/pilot/gain_vs_seed_noise.png)

The seed sd of a cell's gain is small: median 0.001–0.004 per dataset, and up to ~0.02–0.03 for LoRA/full at 32768 on dysts and electricity, where training is longest. Fraction of foundation-model cells with |mean gain| > 2 sd: nar_pos 100%, dysts 99%, ecg 98%, electricity/H 65%. The only OOD cells not clearly positive are three head-only cells at budget 512 (tirex2 dysts +0.001, timesfm3 ecg −0.0004, timestral-5m ecg +0.001), where head-only changes little.

## 4. Positive control vs the oracle

![positive control](figs/pilot/positive_control.png)

The Monte-Carlo oracle (the true process) reaches MASE 0.279. At budget 32768 the best LoRA/full model per family reaches 0.334–0.372 (median 0.354, i.e. 20–33% above the oracle); head-only reaches 0.396–0.503 (42–80% above). From ZS (median 0.483), every model × method improves above noise. So **no model reaches "near" the floor in a strict sense**, and none is singled out either: all 18 models and N-BEATS from scratch (0.391) land in the same band.

Diagnosis (spec: list non-reachers as suspected bugs with a diagnosis). At 32768, 66% of selected-LR runs hit the 2000-step cap and the selected LR was the grid top in 63% (full) / 85% (LoRA) of foundation-model cells, so under-training was the first suspect. Diagnostic (job 43565, `configs/pilot_pctrl.yaml`, phase `pctrl`): 7 models (one per family plus N-BEATS) × 3 methods, seed 0, step cap 10,000, patience 20, LR = grid top × {1, 4}:

| model | method | pilot ft MASE (3 seeds) | pilot steps | x1: ft MASE / steps | x4: ft MASE / steps |
|---|---|---|---|---|---|
| chronos2-28m | full | 0.351 | 1817 | 0.343 / 4600 | 0.346 / 6100 |
| chronos2-28m | head | 0.495 | 2000 | 0.485 / 4750 | 0.503 / 3450 |
| chronos2-28m | lora | 0.354 | 2000 | 0.343 / 7050 | 0.366 / 3800 |
| chronos3-25m | full | 0.337 | 1950 | 0.335 / 4000 | 0.333 / 4650 |
| chronos3-25m | head | 0.436 | 2000 | 0.411 / 6050 | 0.407 / 5750 |
| chronos3-25m | lora | 0.344 | 2000 | 0.334 / 6550 | 0.333 / 5900 |
| kairos-23m | full | 0.368 | 2000 | 0.346 / 7550 | 0.368 / 2696 |
| kairos-23m | head | 0.503 | 1900 | 0.501 / 5300 | 0.521 / 3950 |
| kairos-23m | lora | 0.437 | 2000 | 0.405 / 10000 (cap) | 0.441 / 3000 |
| moirai2-11m | full | 0.348 | 1933 | 0.345 / 4800 | 0.340 / 5950 |
| moirai2-11m | head | 0.397 | 1833 | 0.376 / 7600 | 0.405 / 3400 |
| moirai2-11m | lora | 0.354 | 2000 | 0.345 / 7150 | 0.364 / 3500 |
| nbeats | full | 0.391 | 2000 | 0.368 / 8200 | 0.398 / 6950 |
| timestral-28m | full | 0.347 | 1433 | 0.340 / 3950 | 0.344 / 4650 |
| timestral-28m | head | 0.422 | 2000 | 0.403 / 10000 (cap) | 0.407 / 7850 |
| timestral-28m | lora | 0.350 | 1833 | 0.343 / 4650 | 0.347 / 7150 |
| toto2-22m | full | 0.358 | 2000 | 0.346 / 7750 | 0.350 / 5700 |
| toto2-22m | head | 0.427 | 1700 | 0.416 / 6050 | 0.415 / 8800 |
| toto2-22m | lora | 0.360 | 1867 | 0.349 / 5700 | 0.354 / 7150 |

(ft MASE / steps at stop; all runs early-stopped except the two marked (cap). 38 runs, 4.5 GPU-h.)

Conclusion: the gap is a shared plateau, not a model-specific bug, and only marginally under-training. With 5× the step cap, 36/38 runs early-stop on their own at 2.7–8.8k steps, gaining a median of only 2.9% MASE per (model, method) (best 0.333 vs the oracle's 0.279). 4× the LR is no better and usually worse; it was caught as divergence once (kairos full, non-finite gradient at step 2696, correctly flagged). All models, and N-BEATS from scratch (0.368 at 8.2k steps), plateau at 0.33–0.37 with LoRA/full. A plausible reason is that the oracle knows the exact nonlinear map and integrates it with Monte Carlo over 48 steps, while a model has to learn it from 32768 windows of 64 series; any error in the learned map compounds over the horizon. The head-only gap (0.38–0.50) is expected: head-only cannot change how the encoder represents the context. Flagged for attention but not a bug: **kairos-23m LoRA** (0.437 vs its full 0.368 in the pilot). It is slow rather than broken: with 10k steps it was still improving at the cap (0.405), consistent with C2's rank-8 capacity finding and its 16/128 structurally dead LoRA tensors (decoder self-attention q/k). timestral-28m head also hit the 10k cap (0.403).

## 5. Negative control (electricity/H)

Gains are ≈ 0 at budget 512 (median head −0.002, LoRA +0.005, full +0.016; 34% of cells deploy ZS) and modest at 32768 (LoRA +0.057, full +0.080, max +0.17 for toto2-4m/22m). Per-model medians range from −0.006 (moirai2-11m) to +0.059 (chronos3-25m); 7/18 models are majority-positive above noise.

Is +5–8% at 32768 suspicious? Checks (CPU, on the 32768 training draw):
- **Splits:** every training target ends ≤ val_start; val targets tile [val_start, test_start); test = the last 20 × 48 points of each series, identical to GIFT-Eval.
- **Overlap:** 139 training targets are identical to some test target. 138 are constant (all-zero meter readings), and 1 is a repeated pattern from the same series. No two series share their last 1000 points.
- **ZS level:** ZS models reproduce published GIFT numbers (C4), so the baseline is not artificially weak.

Conclusion: no leakage. The 32768 gains come from adapting to these 370 meters' own histories. The dataset may be in the pretraining corpora, but the test period is held out of GIFT-pretrain, so a small gain from more in-domain data is plausible. It is a weaker negative control than "≈0 everywhere". At 512 it behaves as a negative control should.

## 6. Skeptic section

Not triggered: no model has a median OOD gain < 0. The smallest per-model median over dysts + ecg cells is timestral-28m at +0.033 (toto2-4m +0.033, timestral-5m +0.035, tirex2 +0.038); the largest is chronos2-120m at +0.117. The OOD cells that are negative or within noise are the 3 head-only 512 cells listed in §3. Checks already in place for every model regardless: normalisation audit (no double RevIN, DECISIONS 2026-12-13), C4 library parity (quantile levels and output transforms, including Chronos-3 softplus/sinh, go through the library's own predict path at eval), dropout in training mode only, the C6 LR sweep, and the C5 determinism rerun.

## 7. Go criterion

"On the OOD datasets, gains clearly above seed noise for most models": **PASS.**
- dysts: 107/108 foundation-model cells (99%) positive above 2 seed-sd; 18/18 models majority-positive; median g_ft +0.070 (≈ 7% MASE).
- ecg: 106/108 (98%); 18/18 models; median g_ft +0.058.

## 8. Grid cost (A8, `results/timing/summary/grid_cost_r3.md`)

18 models × 25 datasets × 4 budgets × 3 methods × 5 runs = 27,000 runs. Calibrated by a backtest at 1.07; the pilot's measured cost per short run (~1.4 GPU-min) agrees with the model's ~1.5.

| scenario | GPU-h | days on 4 GPUs (plain / packed) | days on 8 GPUs (plain / packed) |
|---|---|---|---|
| all 18 on A5000 | 1,049 | 12.9 / 9.9 | 6.4 / 5.0 |
| large tier (≥150M) + TiRex-2 moved off: A5000 remainder | 583 | 7.1 / 4.2 | 3.6 / 2.1 |
| ↳ moved-off tier, A5000-equivalent | 465 | | |
| short-only mix | 694 | 8.5 / 6.4 | 4.2 / 3.2 |

Caveats for the estimate. The A5 cadence change (every 25 / patience 6, ×0.77) is not applied, so the estimate is conservative. If you raise the step cap or the LR grid (§9, items 3–4), the 32768 cells get more expensive. The pilot's 32768 runs used a median of 2.3 GPU-min and 28–66% of them hit the cap.

## 9. Decisions for you

1. **Long-horizon teacher forcing for rollout models (C3)**: keep the pretraining-faithful TF (Moirai-2's TF/AR gap at H 720; TF and inference losses only weakly correlated over checkpoints for kairos full/LoRA (Spearman 0.43/0.68) and tirex2 LoRA (0.25), and anti-correlated for timesfm25 head (−0.77)), or switch to block-wise TF that reproduces AR's scaler update (H/64 passes). Affects only medium/long-term datasets.
2. **LR rule /100 (post hoc on C6)**: keep it? At budget 512 the selected LR is the grid bottom in 54% (full) / 76% (head) of cells; at 32768 it is the grid top in 47% (full) / 68% (LoRA). One rule is mildly too high for small budgets and too low for large ones. Options: keep as is (the diagnostic shows ×4 LR does not help at 32768 on nar_pos), or widen the grid to 4–5 points (+33–67% cost).
3. **Step cap at large budgets**: 66% / 40% / 28% of selected runs hit the 2000-step cap at 32768 (nar_pos / dysts / ecg). With 5× the cap they early-stop at 3.5–7.5k steps for a median 2.9% MASE gain. A cap of ~5000 for budget ≥ 4096 would remove the truncation at roughly ×2 the cost of those cells.
4. **Eval cadence**: A5 recommends every 25 / patience 6 for the main grid (−23% GPU time, no quality change); the pilot kept 50/5.
5. **Hardware split / packing**: whether to move the large tier + TiRex-2 off the A5000s (583 vs 1,049 GPU-h), and whether to pack small models (×1.9–3.6 measured).
6. **Chronos-3 SDPA math kernel** in training (+9–16% step time) for exact reproducibility: keep? (I recommend yes.)
7. **Per-dataset data audit before the main grid**: the pilot found two data issues on electricity/H only, both now fixed: (a) the loss scale for near-zero contexts; (b) training windows whose context lay entirely in leading-NaN padding. Run `scale`/NaN audits on all 25 main-grid datasets (CPU, minutes) before launch.
8. **Slurm time limit**: one TiRex-2 ecg cell took ~2 h and a worker hit the 12 h limit; longer limits or a resumable worker for TiRex-2/FlowState cells.
9. **Negative control**: accept electricity/H as is (≈0 at 512, +5–8% at 32768), or pick a dataset whose test period is known to be inside the pretraining corpora if you want a stricter control.

## Pilot incidents (all fixed, logged in DECISIONS.md)
- **Loss scale (electricity/H):** windows with near-zero context got weight up to 3e4×. New per-window scale max(mean|ctx|, 0.1·mean|target|) (commit 640c14a). Other datasets' losses are unchanged bit for bit.
- **All-NaN contexts (electricity/H):** 212/370 series start with up to 31k NaN. The training pool counted from index 0, so 20.6% of training windows had no observed context; Chronos-2 produced ±1.7e5 forecasts on them and every 32768 run was flagged diverged at step 17. The pool now starts at each series' first observed value, and the loss gives zero weight to windows with no observed context (commit f61313c). nar_pos/ecg window hashes are unchanged; electricity was rerun (job 43557). Superseded rows: `results/pilot/superseded_elec_loss/`, `results/pilot/superseded_elec_nan/`.
- **Timeout:** one TiRex-2 ecg cell rerun alone (job 43549).

## Appendix: every cell

### nar_pos (positive control)

| model | method | budget | ZS MASE | deployed MASE | ft_effect MASE | g_dep (MASE) | g_ft (MASE) mean ± sd | g_ft (WQL) | ZS / ft PCE | LR (grid idx) | steps | GPU-min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chronos2-28m | full | 512 | 0.536 | 0.409 | 0.409 | +0.270 | +0.270 ± 0.003 * | +0.255 | 0.011 / 0.044 | 1.5e-06 (0) | 1183 | 3.1 |
| chronos2-28m | full | 32768 | 0.536 | 0.351 | 0.351 | +0.424 | +0.424 ± 0.010 * | +0.427 | 0.011 / 0.008 | 2.3e-05 (2) | 1817 | 6.1 |
| chronos2-28m | head | 512 | 0.536 | 0.520 | 0.520 | +0.030 | +0.030 ± 0.001 * | +0.038 | 0.011 / 0.016 | 2.1e-05 (0) | 1950 | 2.3 |
| chronos2-28m | head | 32768 | 0.536 | 0.495 | 0.495 | +0.080 | +0.080 ± 0.001 * | +0.089 | 0.011 / 0.006 | 8.5e-05 (1) | 2000 | 2.7 |
| chronos2-28m | lora | 512 | 0.536 | 0.409 | 0.409 | +0.271 | +0.271 ± 0.001 * | +0.262 | 0.011 / 0.035 | 1.9e-05 (0) | 1867 | 5.5 |
| chronos2-28m | lora | 32768 | 0.536 | 0.354 | 0.354 | +0.414 | +0.414 ± 0.002 * | +0.412 | 0.011 / 0.011 | 0.0003 (2) | 2000 | 8.4 |
| chronos2-120m | full | 512 | 0.482 | 0.408 | 0.408 | +0.166 | +0.166 ± 0.005 * | +0.161 | 0.018 / 0.040 | 1.9e-06 (0) | 733 | 3.8 |
| chronos2-120m | full | 32768 | 0.482 | 0.350 | 0.350 | +0.319 | +0.319 ± 0.013 * | +0.328 | 0.018 / 0.009 | 3e-05 (2) | 1567 | 10.5 |
| chronos2-120m | head | 512 | 0.482 | 0.472 | 0.472 | +0.020 | +0.020 ± 0.001 * | +0.027 | 0.018 / 0.016 | 3.4e-05 (0) | 1000 | 2.1 |
| chronos2-120m | head | 32768 | 0.482 | 0.459 | 0.459 | +0.048 | +0.048 ± 0.010 * | +0.056 | 0.018 / 0.009 | 0.00054 (2) | 1250 | 3.5 |
| chronos2-120m | lora | 512 | 0.482 | 0.404 | 0.404 | +0.176 | +0.176 ± 0.003 * | +0.175 | 0.018 / 0.032 | 1.9e-05 (0) | 1333 | 7.6 |
| chronos2-120m | lora | 32768 | 0.482 | 0.350 | 0.350 | +0.318 | +0.318 ± 0.004 * | +0.325 | 0.018 / 0.011 | 0.0003 (2) | 1933 | 16.6 |
| chronos3-25m | full | 512 | 0.464 | 0.396 | 0.396 | +0.158 | +0.158 ± 0.006 * | +0.152 | 0.010 / 0.015 | 1.3e-05 (2) | 300 | 3.2 |
| chronos3-25m | full | 32768 | 0.464 | 0.337 | 0.337 | +0.320 | +0.320 ± 0.001 * | +0.311 | 0.010 / 0.006 | 1.3e-05 (2) | 1950 | 17.9 |
| chronos3-25m | head | 512 | 0.464 | 0.449 | 0.449 | +0.032 | +0.032 ± 0.000 * | +0.034 | 0.010 / 0.010 | 8.4e-06 (0) | 2000 | 6.2 |
| chronos3-25m | head | 32768 | 0.464 | 0.436 | 0.436 | +0.062 | +0.062 ± 0.001 * | +0.068 | 0.010 / 0.004 | 3.4e-05 (1) | 2000 | 7.5 |
| chronos3-25m | lora | 512 | 0.464 | 0.397 | 0.397 | +0.156 | +0.156 ± 0.004 * | +0.148 | 0.010 / 0.017 | 0.00017 (2) | 350 | 5.0 |
| chronos3-25m | lora | 32768 | 0.464 | 0.344 | 0.344 | +0.299 | +0.299 ± 0.003 * | +0.294 | 0.010 / 0.005 | 0.00017 (2) | 2000 | 20.4 |
| chronos3-46m | full | 512 | 0.435 | 0.388 | 0.388 | +0.114 | +0.114 ± 0.003 * | +0.110 | 0.015 / 0.021 | 8.3e-06 (2) | 300 | 4.9 |
| chronos3-46m | full | 32768 | 0.435 | 0.341 | 0.341 | +0.243 | +0.243 ± 0.002 * | +0.244 | 0.015 / 0.008 | 2.1e-06 (1) | 2000 | 25.9 |
| chronos3-46m | head | 512 | 0.435 | 0.424 | 0.424 | +0.025 | +0.025 ± 0.000 * | +0.026 | 0.015 / 0.010 | 1.9e-05 (1) | 1050 | 7.2 |
| chronos3-46m | head | 32768 | 0.435 | 0.412 | 0.412 | +0.054 | +0.054 ± 0.008 * | +0.061 | 0.015 / 0.005 | 7.5e-05 (2) | 1483 | 10.5 |
| chronos3-46m | lora | 512 | 0.435 | 0.391 | 0.391 | +0.105 | +0.105 ± 0.002 * | +0.101 | 0.015 / 0.013 | 0.00017 (2) | 317 | 6.1 |
| chronos3-46m | lora | 32768 | 0.435 | 0.340 | 0.340 | +0.247 | +0.247 ± 0.005 * | +0.245 | 0.015 / 0.008 | 0.00017 (2) | 1750 | 29.0 |
| chronos3-156m | full | 512 | 0.414 | 0.380 | 0.380 | +0.087 | +0.087 ± 0.009 * | +0.086 | 0.024 / 0.028 | 4.6e-06 (2) | 300 | 13.4 |
| chronos3-156m | full | 32768 | 0.414 | 0.335 | 0.335 | +0.214 | +0.214 ± 0.009 * | +0.217 | 0.024 / 0.007 | 1.2e-06 (1) | 1717 | 69.8 |
| chronos3-156m | head | 512 | 0.414 | 0.406 | 0.406 | +0.021 | +0.021 ± 0.001 * | +0.030 | 0.024 / 0.009 | 1.3e-05 (1) | 883 | 18.0 |
| chronos3-156m | head | 32768 | 0.414 | 0.396 | 0.396 | +0.046 | +0.046 ± 0.005 * | +0.060 | 0.024 / 0.004 | 5.3e-05 (2) | 1483 | 29.0 |
| chronos3-156m | lora | 512 | 0.414 | 0.379 | 0.379 | +0.088 | +0.088 ± 0.006 * | +0.095 | 0.024 / 0.009 | 9.5e-05 (2) | 300 | 16.4 |
| chronos3-156m | lora | 32768 | 0.414 | 0.334 | 0.334 | +0.214 | +0.214 ± 0.010 * | +0.218 | 0.024 / 0.006 | 9.5e-05 (2) | 1700 | 83.6 |
| toto2-4m | full | 512 | 0.536 | 0.446 | 0.446 | +0.184 | +0.184 ± 0.002 * | +0.167 | 0.010 / 0.026 | 0.0087 (2) | 367 | 2.6 |
| toto2-4m | full | 32768 | 0.536 | 0.370 | 0.370 | +0.371 | +0.371 ± 0.003 * | +0.357 | 0.010 / 0.006 | 0.0087 (2) | 2000 | 6.7 |
| toto2-4m | head | 512 | 0.536 | 0.500 | 0.500 | +0.069 | +0.069 ± 0.000 * | +0.063 | 0.010 / 0.021 | 0.0035 (0) | 2000 | 3.0 |
| toto2-4m | head | 32768 | 0.536 | 0.457 | 0.457 | +0.159 | +0.159 ± 0.002 * | +0.148 | 0.010 / 0.007 | 0.014 (1) | 2000 | 3.9 |
| toto2-4m | lora | 512 | 0.536 | 0.432 | 0.432 | +0.215 | +0.215 ± 0.004 * | +0.201 | 0.010 / 0.019 | 0.0031 (2) | 417 | 2.8 |
| toto2-4m | lora | 32768 | 0.536 | 0.372 | 0.372 | +0.364 | +0.364 ± 0.003 * | +0.347 | 0.010 / 0.005 | 0.0031 (2) | 2000 | 6.5 |
| toto2-22m | full | 512 | 0.463 | 0.419 | 0.419 | +0.101 | +0.101 ± 0.002 * | +0.095 | 0.009 / 0.027 | 0.0039 (2) | 350 | 3.1 |
| toto2-22m | full | 32768 | 0.463 | 0.358 | 0.358 | +0.257 | +0.257 ± 0.002 * | +0.256 | 0.009 / 0.008 | 0.0039 (2) | 2000 | 9.8 |
| toto2-22m | head | 512 | 0.463 | 0.455 | 0.455 | +0.019 | +0.019 ± 0.001 * | +0.015 | 0.009 / 0.021 | 0.0088 (1) | 867 | 2.5 |
| toto2-22m | head | 32768 | 0.463 | 0.427 | 0.427 | +0.082 | +0.082 ± 0.010 * | +0.077 | 0.009 / 0.009 | 0.035 (2) | 1700 | 4.9 |
| toto2-22m | lora | 512 | 0.463 | 0.409 | 0.409 | +0.125 | +0.125 ± 0.003 * | +0.121 | 0.009 / 0.021 | 0.00048 (1) | 450 | 2.6 |
| toto2-22m | lora | 32768 | 0.463 | 0.360 | 0.360 | +0.253 | +0.253 ± 0.008 * | +0.251 | 0.009 / 0.009 | 0.0019 (2) | 1867 | 10.3 |
| toto2-313m | full | 512 | 0.424 | 0.406 | 0.406 | +0.043 | +0.043 ± 0.001 * | +0.039 | 0.007 / 0.014 | 0.0011 (1) | 300 | 5.8 |
| toto2-313m | full | 32768 | 0.424 | 0.348 | 0.348 | +0.196 | +0.196 ± 0.011 * | +0.193 | 0.007 / 0.013 | 0.0043 (2) | 1833 | 32.8 |
| toto2-313m | head | 512 | 0.424 | 0.423 | 0.423 | +0.001 | +0.001 ± 0.000 * | +0.002 | 0.007 / 0.004 | 0.0019 (0) | 500 | 4.0 |
| toto2-313m | head | 32768 | 0.424 | 0.405 | 0.405 | +0.046 | +0.046 ± 0.001 * | +0.043 | 0.007 / 0.007 | 0.031 (2) | 1933 | 16.0 |
| toto2-313m | lora | 512 | 0.424 | 0.399 | 0.399 | +0.061 | +0.061 ± 0.002 * | +0.060 | 0.007 / 0.018 | 0.0012 (2) | 300 | 5.9 |
| toto2-313m | lora | 32768 | 0.424 | 0.349 | 0.349 | +0.194 | +0.194 ± 0.007 * | +0.191 | 0.007 / 0.015 | 0.0012 (2) | 1533 | 28.1 |
| timestral-5m | full | 512 | 0.610 | 0.433 | 0.433 | +0.342 | +0.342 ± 0.003 * | +0.308 | 0.015 / 0.027 | 0.00086 (2) | 300 | 2.2 |
| timestral-5m | full | 32768 | 0.610 | 0.353 | 0.353 | +0.546 | +0.546 ± 0.009 * | +0.516 | 0.015 / 0.009 | 0.00086 (2) | 1867 | 11.1 |
| timestral-5m | head | 512 | 0.610 | 0.533 | 0.533 | +0.134 | +0.134 ± 0.007 * | +0.111 | 0.015 / 0.024 | 0.00038 (1) | 800 | 3.3 |
| timestral-5m | head | 32768 | 0.610 | 0.465 | 0.465 | +0.271 | +0.271 ± 0.007 * | +0.255 | 0.015 / 0.005 | 0.0015 (2) | 1900 | 6.5 |
| timestral-5m | lora | 512 | 0.610 | 0.439 | 0.439 | +0.330 | +0.330 ± 0.001 * | +0.304 | 0.015 / 0.018 | 0.00027 (1) | 583 | 6.1 |
| timestral-5m | lora | 32768 | 0.610 | 0.366 | 0.366 | +0.512 | +0.512 ± 0.005 * | +0.488 | 0.015 / 0.006 | 0.0011 (2) | 2000 | 16.1 |
| timestral-28m | full | 512 | 0.497 | 0.426 | 0.426 | +0.155 | +0.155 ± 0.006 * | +0.139 | 0.004 / 0.041 | 0.00038 (2) | 300 | 2.8 |
| timestral-28m | full | 32768 | 0.497 | 0.347 | 0.347 | +0.360 | +0.360 ± 0.003 * | +0.354 | 0.004 / 0.003 | 0.00038 (2) | 1433 | 13.9 |
| timestral-28m | head | 512 | 0.497 | 0.464 | 0.464 | +0.069 | +0.069 ± 0.002 * | +0.074 | 0.004 / 0.020 | 0.00024 (1) | 633 | 3.4 |
| timestral-28m | head | 32768 | 0.497 | 0.422 | 0.422 | +0.165 | +0.165 ± 0.003 * | +0.183 | 0.004 / 0.004 | 0.00096 (2) | 2000 | 8.2 |
| timestral-28m | lora | 512 | 0.497 | 0.430 | 0.430 | +0.146 | +0.146 ± 0.002 * | +0.142 | 0.004 / 0.016 | 6.8e-05 (0) | 650 | 6.2 |
| timestral-28m | lora | 32768 | 0.497 | 0.350 | 0.350 | +0.353 | +0.353 ± 0.010 * | +0.349 | 0.004 / 0.008 | 0.0011 (2) | 1833 | 22.1 |
| timestral-123m | full | 512 | 0.449 | 0.414 | 0.414 | +0.081 | +0.081 ± 0.004 * | +0.072 | 0.010 / 0.028 | 6.7e-05 (1) | 300 | 4.5 |
| timestral-123m | full | 32768 | 0.449 | 0.345 | 0.345 | +0.265 | +0.265 ± 0.012 * | +0.260 | 0.010 / 0.007 | 0.00027 (2) | 1500 | 22.6 |
| timestral-123m | head | 512 | 0.449 | 0.437 | 0.437 | +0.026 | +0.026 ± 0.001 * | +0.030 | 0.010 / 0.021 | 0.00015 (1) | 983 | 6.0 |
| timestral-123m | head | 32768 | 0.449 | 0.406 | 0.406 | +0.101 | +0.101 ± 0.003 * | +0.117 | 0.010 / 0.004 | 0.0006 (2) | 2000 | 11.8 |
| timestral-123m | lora | 512 | 0.449 | 0.412 | 0.412 | +0.086 | +0.086 ± 0.003 * | +0.079 | 0.010 / 0.023 | 0.00086 (2) | 300 | 7.4 |
| timestral-123m | lora | 32768 | 0.449 | 0.345 | 0.345 | +0.264 | +0.264 ± 0.008 * | +0.261 | 0.010 / 0.005 | 0.00086 (2) | 1900 | 36.5 |
| timestral-209m | full | 512 | 0.439 | 0.409 | 0.409 | +0.072 | +0.072 ± 0.004 * | +0.059 | 0.010 / 0.032 | 6.7e-05 (1) | 300 | 5.4 |
| timestral-209m | full | 32768 | 0.439 | 0.343 | 0.343 | +0.246 | +0.246 ± 0.008 * | +0.238 | 0.010 / 0.004 | 6.7e-05 (1) | 1650 | 31.8 |
| timestral-209m | head | 512 | 0.439 | 0.432 | 0.432 | +0.016 | +0.016 ± 0.001 * | +0.014 | 0.010 / 0.016 | 0.00014 (1) | 733 | 6.1 |
| timestral-209m | head | 32768 | 0.439 | 0.401 | 0.401 | +0.091 | +0.091 ± 0.007 * | +0.100 | 0.010 / 0.003 | 0.00054 (2) | 1900 | 13.1 |
| timestral-209m | lora | 512 | 0.439 | 0.404 | 0.404 | +0.084 | +0.084 ± 0.004 * | +0.075 | 0.010 / 0.024 | 0.00086 (2) | 300 | 7.8 |
| timestral-209m | lora | 32768 | 0.439 | 0.343 | 0.343 | +0.247 | +0.247 ± 0.005 * | +0.239 | 0.010 / 0.003 | 0.00086 (2) | 1900 | 46.6 |
| moirai2-11m | full | 512 | 0.582 | 0.444 | 0.444 | +0.271 | +0.271 ± 0.003 * | +0.250 | 0.020 / 0.033 | 0.00027 (2) | 300 | 1.0 |
| moirai2-11m | full | 32768 | 0.582 | 0.348 | 0.348 | +0.516 | +0.516 ± 0.004 * | +0.501 | 0.020 / 0.005 | 0.00027 (2) | 1933 | 6.3 |
| moirai2-11m | head | 512 | 0.582 | 0.471 | 0.471 | +0.211 | +0.211 ± 0.002 * | +0.194 | 0.020 / 0.040 | 0.0003 (1) | 900 | 1.5 |
| moirai2-11m | head | 32768 | 0.582 | 0.397 | 0.397 | +0.383 | +0.383 ± 0.009 * | +0.375 | 0.020 / 0.008 | 0.0012 (2) | 1833 | 2.9 |
| moirai2-11m | lora | 512 | 0.582 | 0.451 | 0.451 | +0.255 | +0.255 ± 0.003 * | +0.235 | 0.020 / 0.027 | 0.00086 (2) | 333 | 1.7 |
| moirai2-11m | lora | 32768 | 0.582 | 0.354 | 0.354 | +0.497 | +0.497 ± 0.001 * | +0.471 | 0.020 / 0.004 | 0.00086 (2) | 2000 | 7.6 |
| flowstate-r1.1 | full | 512 | 0.749 | 0.396 | 0.396 | +0.637 | +0.637 ± 0.013 * | +0.545 | 0.024 / 0.031 | 7.5e-05 (2) | 317 | 14.1 |
| flowstate-r1.1 | full | 32768 | 0.749 | 0.342 | 0.342 | +0.783 | +0.783 ± 0.003 * | +0.692 | 0.024 / 0.012 | 7.5e-05 (2) | 983 | 49.2 |
| flowstate-r1.1 | head | 512 | 0.749 | 0.513 | 0.513 | +0.378 | +0.378 ± 0.001 * | +0.303 | 0.024 / 0.015 | 0.00048 (1) | 1583 | 27.7 |
| flowstate-r1.1 | head | 32768 | 0.749 | 0.485 | 0.485 | +0.434 | +0.434 ± 0.001 * | +0.357 | 0.024 / 0.007 | 0.00048 (1) | 2000 | 37.0 |
| flowstate-r1.1 | lora | 512 | 0.749 | 0.390 | 0.390 | +0.651 | +0.651 ± 0.003 * | +0.564 | 0.024 / 0.024 | 0.00014 (1) | 633 | 23.5 |
| flowstate-r1.1 | lora | 32768 | 0.749 | 0.339 | 0.339 | +0.791 | +0.791 ± 0.011 * | +0.705 | 0.024 / 0.008 | 0.00054 (2) | 1533 | 57.1 |
| kairos-23m | full | 512 | 0.769 | 0.438 | 0.438 | +0.563 | +0.563 ± 0.008 * | +0.475 | 0.038 / 0.031 | 0.00068 (2) | 700 | 17.1 |
| kairos-23m | full | 32768 | 0.769 | 0.368 | 0.368 | +0.736 | +0.736 ± 0.003 * | +0.657 | 0.038 / 0.005 | 0.00068 (2) | 2000 | 30.7 |
| kairos-23m | head | 512 | 0.769 | 0.537 | 0.537 | +0.358 | +0.358 ± 0.001 * | +0.294 | 0.038 / 0.011 | 0.00061 (0) | 1967 | 11.7 |
| kairos-23m | head | 32768 | 0.769 | 0.503 | 0.503 | +0.424 | +0.424 ± 0.002 * | +0.358 | 0.038 / 0.015 | 0.0024 (1) | 1900 | 14.1 |
| kairos-23m | lora | 512 | 0.769 | 0.468 | 0.468 | +0.496 | +0.496 ± 0.003 * | +0.415 | 0.038 / 0.005 | 0.00038 (1) | 1017 | 15.1 |
| kairos-23m | lora | 32768 | 0.769 | 0.437 | 0.437 | +0.565 | +0.565 ± 0.001 * | +0.486 | 0.038 / 0.008 | 0.0015 (2) | 2000 | 31.0 |
| timesfm25-200m | full | 512 | 0.573 | 0.437 | 0.437 | +0.271 | +0.271 ± 0.002 * | +0.227 | 0.013 / 0.036 | 3.4e-05 (1) | 300 | 3.4 |
| timesfm25-200m | full | 32768 | 0.573 | 0.353 | 0.353 | +0.485 | +0.485 ± 0.012 * | +0.452 | 0.013 / 0.009 | 0.00013 (2) | 1950 | 21.4 |
| timesfm25-200m | head | 512 | 0.573 | 0.468 | 0.468 | +0.204 | +0.204 ± 0.004 * | +0.187 | 0.013 / 0.034 | 6.7e-05 (1) | 533 | 2.9 |
| timesfm25-200m | head | 32768 | 0.573 | 0.432 | 0.432 | +0.283 | +0.283 ± 0.002 * | +0.304 | 0.013 / 0.005 | 6.7e-05 (1) | 2000 | 7.9 |
| timesfm25-200m | lora | 512 | 0.573 | 0.439 | 0.439 | +0.267 | +0.267 ± 0.004 * | +0.229 | 0.013 / 0.026 | 0.00068 (2) | 300 | 3.7 |
| timesfm25-200m | lora | 32768 | 0.573 | 0.357 | 0.357 | +0.474 | +0.474 ± 0.011 * | +0.425 | 0.013 / 0.003 | 0.00068 (2) | 1800 | 17.9 |
| timesfm3-331m | full | 512 | 0.461 | 0.423 | 0.423 | +0.087 | +0.087 ± 0.004 * | +0.076 | 0.001 / 0.020 | 6e-05 (1) | 300 | 8.3 |
| timesfm3-331m | full | 32768 | 0.461 | 0.352 | 0.352 | +0.269 | +0.269 ± 0.005 * | +0.264 | 0.001 / 0.010 | 0.00024 (2) | 1867 | 49.6 |
| timesfm3-331m | head | 512 | 0.461 | 0.434 | 0.434 | +0.061 | +0.061 ± 0.002 * | +0.059 | 0.001 / 0.025 | 0.00048 (1) | 417 | 6.2 |
| timesfm3-331m | head | 32768 | 0.461 | 0.401 | 0.401 | +0.141 | +0.141 ± 0.002 * | +0.135 | 0.001 / 0.006 | 0.00048 (1) | 2000 | 21.9 |
| timesfm3-331m | lora | 512 | 0.461 | 0.419 | 0.419 | +0.095 | +0.095 ± 0.001 * | +0.085 | 0.001 / 0.013 | 0.00096 (2) | 300 | 8.4 |
| timesfm3-331m | lora | 32768 | 0.461 | 0.355 | 0.355 | +0.263 | +0.263 ± 0.004 * | +0.258 | 0.001 / 0.006 | 0.00096 (2) | 2000 | 44.9 |
| tirex2-83m | full | 512 | 0.483 | 0.407 | 0.407 | +0.173 | +0.173 ± 0.003 * | +0.162 | 0.004 / 0.022 | 0.00054 (2) | 300 | 19.4 |
| tirex2-83m | full | 32768 | 0.483 | 0.345 | 0.345 | +0.337 | +0.337 ± 0.009 * | +0.330 | 0.004 / 0.006 | 0.00014 (1) | 1833 | 101.9 |
| tirex2-83m | head | 512 | 0.483 | 0.468 | 0.468 | +0.032 | +0.032 ± 0.002 * | +0.034 | 0.004 / 0.010 | 0.0003 (1) | 950 | 18.4 |
| tirex2-83m | head | 32768 | 0.483 | 0.451 | 0.451 | +0.069 | +0.069 ± 0.004 * | +0.070 | 0.004 / 0.005 | 0.0003 (1) | 1867 | 29.6 |
| tirex2-83m | lora | 512 | 0.483 | 0.406 | 0.406 | +0.174 | +0.174 ± 0.003 * | +0.161 | 0.004 / 0.020 | 0.00034 (1) | 400 | 24.9 |
| tirex2-83m | lora | 32768 | 0.483 | 0.349 | 0.349 | +0.325 | +0.325 ± 0.009 * | +0.317 | 0.004 / 0.007 | 0.0014 (2) | 1767 | 111.9 |
| nbeats | full | 512 | 1.199 | 0.554 | 0.554 | +0.772 | +0.772 ± 0.008 * | +0.961 | 0.225 / 0.100 | 0.00048 (2) | 633 | 0.5 |
| nbeats | full | 32768 | 1.199 | 0.391 | 0.391 | +1.120 | +1.120 ± 0.005 * | +1.365 | 0.225 / 0.020 | 0.00048 (2) | 2000 | 1.5 |

### dysts (OOD synthetic)

| model | method | budget | ZS MASE | deployed MASE | ft_effect MASE | g_dep (MASE) | g_ft (MASE) mean ± sd | g_ft (WQL) | ZS / ft PCE | LR (grid idx) | steps | GPU-min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chronos2-28m | full | 512 | 2.580 | 2.365 | 2.365 | +0.087 | +0.087 ± 0.003 * | +0.059 | 0.016 / 0.014 | 5.9e-06 (1) | 317 | 1.1 |
| chronos2-28m | full | 32768 | 2.580 | 1.947 | 1.947 | +0.282 | +0.282 ± 0.020 * | +0.276 | 0.016 / 0.015 | 2.3e-05 (2) | 1450 | 5.2 |
| chronos2-28m | head | 512 | 2.580 | 2.474 | 2.474 | +0.042 | +0.042 ± 0.001 * | +0.013 | 0.016 / 0.010 | 8.5e-05 (1) | 1000 | 1.5 |
| chronos2-28m | head | 32768 | 2.580 | 2.447 | 2.447 | +0.053 | +0.053 ± 0.004 * | +0.027 | 0.016 / 0.016 | 0.00034 (2) | 1250 | 2.1 |
| chronos2-28m | lora | 512 | 2.580 | 2.305 | 2.305 | +0.113 | +0.113 ± 0.000 * | +0.081 | 0.016 / 0.017 | 1.9e-05 (0) | 767 | 2.5 |
| chronos2-28m | lora | 32768 | 2.580 | 1.976 | 1.976 | +0.267 | +0.267 ± 0.036 * | +0.263 | 0.016 / 0.010 | 0.0003 (2) | 1700 | 7.7 |
| chronos2-120m | full | 512 | 2.513 | 2.210 | 2.210 | +0.128 | +0.128 ± 0.005 * | +0.088 | 0.024 / 0.030 | 7.4e-06 (1) | 300 | 2.1 |
| chronos2-120m | full | 32768 | 2.513 | 1.843 | 1.843 | +0.310 | +0.310 ± 0.015 * | +0.317 | 0.024 / 0.017 | 3e-05 (2) | 1133 | 9.2 |
| chronos2-120m | head | 512 | 2.513 | 2.408 | 2.408 | +0.042 | +0.042 ± 0.003 * | +0.021 | 0.024 / 0.012 | 3.4e-05 (0) | 1300 | 2.5 |
| chronos2-120m | head | 32768 | 2.513 | 2.341 | 2.341 | +0.071 | +0.071 ± 0.006 * | +0.051 | 0.024 / 0.017 | 0.00014 (1) | 1733 | 3.9 |
| chronos2-120m | lora | 512 | 2.513 | 2.175 | 2.175 | +0.144 | +0.144 ± 0.008 * | +0.105 | 0.024 / 0.017 | 7.6e-05 (1) | 383 | 3.5 |
| chronos2-120m | lora | 32768 | 2.513 | 1.859 | 1.859 | +0.302 | +0.302 ± 0.027 * | +0.306 | 0.024 / 0.016 | 0.0003 (2) | 1183 | 11.7 |
| chronos3-25m | full | 512 | 2.287 | 2.077 | 2.077 | +0.096 | +0.096 ± 0.001 * | +0.079 | 0.006 / 0.005 | 3.3e-06 (1) | 300 | 2.9 |
| chronos3-25m | full | 32768 | 2.287 | 1.707 | 1.707 | +0.293 | +0.293 ± 0.031 * | +0.341 | 0.006 / 0.013 | 1.3e-05 (2) | 1317 | 14.5 |
| chronos3-25m | head | 512 | 2.287 | 2.262 | 2.262 | +0.011 | +0.011 ± 0.001 * | +0.010 | 0.006 / 0.017 | 0.00013 (2) | 383 | 3.2 |
| chronos3-25m | head | 32768 | 2.287 | 2.163 | 2.163 | +0.056 | +0.056 ± 0.010 * | +0.060 | 0.006 / 0.018 | 0.00013 (2) | 1700 | 7.7 |
| chronos3-25m | lora | 512 | 2.287 | 2.075 | 2.075 | +0.097 | +0.097 ± 0.006 * | +0.078 | 0.006 / 0.007 | 0.00017 (2) | 300 | 3.7 |
| chronos3-25m | lora | 32768 | 2.287 | 1.731 | 1.731 | +0.279 | +0.279 ± 0.044 * | +0.333 | 0.006 / 0.005 | 0.00017 (2) | 1817 | 19.4 |
| chronos3-46m | full | 512 | 2.191 | 1.987 | 1.987 | +0.098 | +0.098 ± 0.021 * | +0.114 | 0.005 / 0.018 | 8.3e-06 (2) | 300 | 4.6 |
| chronos3-46m | full | 32768 | 2.191 | 1.469 | 1.469 | +0.400 | +0.400 ± 0.026 * | +0.487 | 0.005 / 0.013 | 8.3e-06 (2) | 1700 | 25.3 |
| chronos3-46m | head | 512 | 2.191 | 2.163 | 2.163 | +0.013 | +0.013 ± 0.000 * | +0.012 | 0.005 / 0.008 | 4.7e-06 (0) | 2000 | 9.0 |
| chronos3-46m | head | 32768 | 2.191 | 2.091 | 2.091 | +0.047 | +0.047 ± 0.002 * | +0.051 | 0.005 / 0.018 | 7.5e-05 (2) | 2000 | 12.5 |
| chronos3-46m | lora | 512 | 2.191 | 1.953 | 1.953 | +0.115 | +0.115 ± 0.011 * | +0.131 | 0.005 / 0.009 | 0.00017 (2) | 300 | 5.7 |
| chronos3-46m | lora | 32768 | 2.191 | 1.466 | 1.466 | +0.402 | +0.402 ± 0.014 * | +0.450 | 0.005 / 0.013 | 0.00017 (2) | 2000 | 31.5 |
| chronos3-156m | full | 512 | 2.001 | 1.850 | 1.850 | +0.078 | +0.078 ± 0.000 * | +0.110 | 0.012 / 0.009 | 2.9e-07 (0) | 300 | 13.0 |
| chronos3-156m | full | 32768 | 2.001 | 1.167 | 1.167 | +0.543 | +0.543 ± 0.119 * | +0.607 | 0.012 / 0.019 | 4.6e-06 (2) | 1650 | 72.6 |
| chronos3-156m | head | 512 | 2.001 | 1.987 | 1.987 | +0.007 | +0.007 ± 0.000 * | +0.009 | 0.012 / 0.004 | 3.3e-06 (0) | 2000 | 24.8 |
| chronos3-156m | head | 32768 | 2.001 | 1.931 | 1.931 | +0.036 | +0.036 ± 0.003 * | +0.044 | 0.012 / 0.013 | 5.3e-05 (2) | 2000 | 32.4 |
| chronos3-156m | lora | 512 | 2.001 | 1.783 | 1.783 | +0.115 | +0.115 ± 0.015 * | +0.150 | 0.012 / 0.019 | 9.5e-05 (2) | 300 | 14.9 |
| chronos3-156m | lora | 32768 | 2.001 | 1.246 | 1.246 | +0.475 | +0.475 ± 0.065 * | +0.538 | 0.012 / 0.010 | 9.5e-05 (2) | 1467 | 77.0 |
| toto2-4m | full | 512 | 2.458 | 2.385 | 2.385 | +0.030 | +0.030 ± 0.002 * | +0.014 | 0.009 / 0.006 | 0.0022 (1) | 300 | 1.2 |
| toto2-4m | full | 32768 | 2.458 | 2.117 | 2.117 | +0.149 | +0.149 ± 0.005 * | +0.131 | 0.009 / 0.008 | 0.0087 (2) | 2000 | 6.5 |
| toto2-4m | head | 512 | 2.458 | 2.448 | 2.448 | +0.004 | +0.004 ± 0.000 * | +0.001 | 0.009 / 0.003 | 0.0035 (0) | 350 | 0.8 |
| toto2-4m | head | 32768 | 2.458 | 2.339 | 2.339 | +0.050 | +0.050 ± 0.004 * | +0.031 | 0.009 / 0.016 | 0.056 (2) | 1667 | 3.5 |
| toto2-4m | lora | 512 | 2.458 | 2.373 | 2.373 | +0.035 | +0.035 ± 0.003 * | +0.017 | 0.009 / 0.008 | 0.00077 (1) | 317 | 1.2 |
| toto2-4m | lora | 32768 | 2.458 | 2.139 | 2.139 | +0.139 | +0.139 ± 0.017 * | +0.113 | 0.009 / 0.013 | 0.0031 (2) | 1550 | 6.0 |
| toto2-22m | full | 512 | 2.343 | 2.254 | 2.254 | +0.039 | +0.039 ± 0.000 * | +0.029 | 0.016 / 0.013 | 0.00024 (0) | 600 | 2.5 |
| toto2-22m | full | 32768 | 2.343 | 1.990 | 1.990 | +0.164 | +0.164 ± 0.017 * | +0.142 | 0.016 / 0.010 | 0.0039 (2) | 1717 | 9.5 |
| toto2-22m | head | 512 | 2.343 | 2.329 | 2.329 | +0.006 | +0.006 ± 0.000 * | +0.004 | 0.016 / 0.005 | 0.0022 (0) | 400 | 1.1 |
| toto2-22m | head | 32768 | 2.343 | 2.250 | 2.250 | +0.041 | +0.041 ± 0.002 * | +0.026 | 0.016 / 0.011 | 0.035 (2) | 1700 | 5.1 |
| toto2-22m | lora | 512 | 2.343 | 2.238 | 2.238 | +0.046 | +0.046 ± 0.000 * | +0.029 | 0.016 / 0.012 | 0.00012 (0) | 483 | 2.3 |
| toto2-22m | lora | 32768 | 2.343 | 2.015 | 2.015 | +0.151 | +0.151 ± 0.012 * | +0.120 | 0.016 / 0.014 | 0.0019 (2) | 1050 | 6.1 |
| toto2-313m | full | 512 | 2.131 | 2.030 | 2.030 | +0.049 | +0.049 ± 0.003 * | +0.055 | 0.006 / 0.016 | 0.0011 (1) | 300 | 5.5 |
| toto2-313m | full | 32768 | 2.131 | 1.874 | 1.874 | +0.129 | +0.129 ± 0.028 * | +0.173 | 0.006 / 0.008 | 0.0043 (2) | 1133 | 22.3 |
| toto2-313m | head | 512 | 2.131 | 2.129 | 2.129 | +0.001 | +0.001 ± 0.000 * | -0.000 | 0.006 / 0.008 | 0.0019 (0) | 333 | 3.0 |
| toto2-313m | head | 32768 | 2.131 | 2.101 | 2.101 | +0.014 | +0.014 ± 0.001 * | +0.011 | 0.006 / 0.010 | 0.0078 (1) | 1950 | 15.6 |
| toto2-313m | lora | 512 | 2.131 | 2.020 | 2.020 | +0.054 | +0.054 ± 0.002 * | +0.059 | 0.006 / 0.008 | 0.0003 (1) | 300 | 5.5 |
| toto2-313m | lora | 32768 | 2.131 | 1.757 | 1.757 | +0.193 | +0.193 ± 0.022 * | +0.186 | 0.006 / 0.014 | 0.0003 (1) | 1550 | 25.9 |
| timestral-5m | full | 512 | 2.332 | 2.236 | 2.236 | +0.042 | +0.042 ± 0.000 * | +0.023 | 0.005 / 0.010 | 5.4e-05 (0) | 300 | 2.7 |
| timestral-5m | full | 32768 | 2.332 | 1.821 | 1.821 | +0.247 | +0.247 ± 0.006 * | +0.241 | 0.005 / 0.015 | 0.00021 (1) | 2000 | 12.5 |
| timestral-5m | head | 512 | 2.332 | 2.313 | 2.313 | +0.008 | +0.008 ± 0.001 * | -0.002 | 0.005 / 0.013 | 0.00038 (1) | 550 | 2.4 |
| timestral-5m | head | 32768 | 2.332 | 2.268 | 2.268 | +0.028 | +0.028 ± 0.005 * | +0.028 | 0.005 / 0.020 | 0.0015 (2) | 1733 | 5.9 |
| timestral-5m | lora | 512 | 2.332 | 2.236 | 2.236 | +0.042 | +0.042 ± 0.001 * | +0.022 | 0.005 / 0.008 | 6.8e-05 (0) | 533 | 5.2 |
| timestral-5m | lora | 32768 | 2.332 | 1.891 | 1.891 | +0.210 | +0.210 ± 0.019 * | +0.210 | 0.005 / 0.014 | 0.0011 (2) | 1917 | 16.6 |
| timestral-28m | full | 512 | 2.200 | 2.121 | 2.121 | +0.037 | +0.037 ± 0.001 * | +0.039 | 0.006 / 0.006 | 2.4e-05 (0) | 300 | 2.7 |
| timestral-28m | full | 32768 | 2.200 | 1.715 | 1.715 | +0.250 | +0.250 ± 0.041 * | +0.269 | 0.006 / 0.012 | 0.00038 (2) | 1567 | 14.0 |
| timestral-28m | head | 512 | 2.200 | 2.192 | 2.192 | +0.003 | +0.003 ± 0.000 * | +0.001 | 0.006 / 0.009 | 6e-05 (0) | 750 | 2.5 |
| timestral-28m | head | 32768 | 2.200 | 2.146 | 2.146 | +0.025 | +0.025 ± 0.002 * | +0.037 | 0.006 / 0.020 | 0.00096 (2) | 1917 | 7.9 |
| timestral-28m | lora | 512 | 2.200 | 2.110 | 2.110 | +0.042 | +0.042 ± 0.001 * | +0.042 | 0.006 / 0.003 | 0.00027 (1) | 300 | 4.2 |
| timestral-28m | lora | 32768 | 2.200 | 1.773 | 1.773 | +0.216 | +0.216 ± 0.010 * | +0.203 | 0.006 / 0.004 | 0.00027 (1) | 1933 | 22.7 |
| timestral-123m | full | 512 | 2.046 | 1.945 | 1.945 | +0.050 | +0.050 ± 0.002 * | +0.061 | 0.011 / 0.008 | 1.7e-05 (0) | 300 | 4.8 |
| timestral-123m | full | 32768 | 2.046 | 1.648 | 1.648 | +0.216 | +0.216 ± 0.021 * | +0.236 | 0.011 / 0.017 | 6.7e-05 (1) | 1433 | 21.8 |
| timestral-123m | head | 512 | 2.046 | 2.038 | 2.038 | +0.004 | +0.004 ± 0.000 * | +0.001 | 0.011 / 0.009 | 3.8e-05 (0) | 633 | 3.8 |
| timestral-123m | head | 32768 | 2.046 | 2.004 | 2.004 | +0.020 | +0.020 ± 0.003 * | +0.024 | 0.011 / 0.018 | 0.0006 (2) | 1717 | 10.4 |
| timestral-123m | lora | 512 | 2.046 | 1.933 | 1.933 | +0.056 | +0.056 ± 0.002 * | +0.060 | 0.011 / 0.012 | 0.00021 (1) | 300 | 7.6 |
| timestral-123m | lora | 32768 | 2.046 | 1.613 | 1.613 | +0.238 | +0.238 ± 0.036 * | +0.254 | 0.011 / 0.011 | 0.00086 (2) | 1650 | 34.2 |
| timestral-209m | full | 512 | 1.992 | 1.876 | 1.876 | +0.060 | +0.060 ± 0.000 * | +0.083 | 0.012 / 0.011 | 1.7e-05 (0) | 300 | 5.9 |
| timestral-209m | full | 32768 | 1.992 | 1.582 | 1.582 | +0.231 | +0.231 ± 0.030 * | +0.236 | 0.012 / 0.012 | 1.7e-05 (0) | 1617 | 25.3 |
| timestral-209m | head | 512 | 1.992 | 1.989 | 1.989 | +0.002 | +0.002 ± 0.000 * | +0.001 | 0.012 / 0.009 | 0.00014 (1) | 367 | 3.0 |
| timestral-209m | head | 32768 | 1.992 | 1.954 | 1.954 | +0.020 | +0.020 ± 0.001 * | +0.029 | 0.012 / 0.013 | 0.00054 (2) | 2000 | 13.4 |
| timestral-209m | lora | 512 | 1.992 | 1.858 | 1.858 | +0.070 | +0.070 ± 0.002 * | +0.085 | 0.012 / 0.006 | 0.00021 (1) | 300 | 7.8 |
| timestral-209m | lora | 32768 | 1.992 | 1.527 | 1.527 | +0.266 | +0.266 ± 0.008 * | +0.286 | 0.012 / 0.004 | 0.00086 (2) | 1767 | 40.0 |
| moirai2-11m | full | 512 | 2.487 | 2.298 | 2.298 | +0.079 | +0.079 ± 0.004 * | +0.093 | 0.040 / 0.012 | 6.7e-05 (1) | 300 | 1.0 |
| moirai2-11m | full | 32768 | 2.487 | 1.861 | 1.861 | +0.290 | +0.290 ± 0.016 * | +0.347 | 0.040 / 0.015 | 0.00027 (2) | 1700 | 5.3 |
| moirai2-11m | head | 512 | 2.487 | 2.417 | 2.417 | +0.028 | +0.028 ± 0.000 * | +0.042 | 0.040 / 0.011 | 7.6e-05 (0) | 983 | 1.1 |
| moirai2-11m | head | 32768 | 2.487 | 2.258 | 2.258 | +0.096 | +0.096 ± 0.001 * | +0.123 | 0.040 / 0.013 | 0.0012 (2) | 2000 | 3.0 |
| moirai2-11m | lora | 512 | 2.487 | 2.298 | 2.298 | +0.079 | +0.079 ± 0.001 * | +0.096 | 0.040 / 0.007 | 0.00021 (1) | 350 | 1.6 |
| moirai2-11m | lora | 32768 | 2.487 | 1.925 | 1.925 | +0.256 | +0.256 ± 0.025 * | +0.293 | 0.040 / 0.011 | 0.00086 (2) | 1783 | 7.7 |
| flowstate-r1.1 | full | 512 | 2.594 | 2.449 | 2.449 | +0.057 | +0.057 ± 0.007 * | +0.086 | 0.013 / 0.022 | 1.9e-05 (1) | 300 | 13.3 |
| flowstate-r1.1 | full | 32768 | 2.594 | 2.154 | 2.154 | +0.186 | +0.186 ± 0.016 * | +0.202 | 0.013 / 0.027 | 7.5e-05 (2) | 533 | 32.8 |
| flowstate-r1.1 | head | 512 | 2.594 | 2.537 | 2.537 | +0.022 | +0.022 ± 0.000 * | +0.033 | 0.013 / 0.014 | 0.00012 (0) | 1717 | 27.7 |
| flowstate-r1.1 | head | 32768 | 2.594 | 2.489 | 2.489 | +0.042 | +0.042 ± 0.003 * | +0.062 | 0.013 / 0.020 | 0.0019 (2) | 1350 | 35.7 |
| flowstate-r1.1 | lora | 512 | 2.594 | 2.452 | 2.452 | +0.056 | +0.056 ± 0.013 * | +0.087 | 0.013 / 0.014 | 0.00054 (2) | 300 | 14.5 |
| flowstate-r1.1 | lora | 32768 | 2.594 | 2.129 | 2.129 | +0.198 | +0.198 ± 0.025 * | +0.194 | 0.013 / 0.027 | 0.00054 (2) | 883 | 48.7 |
| kairos-23m | full | 512 | 2.637 | 2.514 | 2.514 | +0.048 | +0.048 ± 0.009 * | +0.071 | 0.016 / 0.015 | 0.00068 (2) | 300 | 5.0 |
| kairos-23m | full | 32768 | 2.637 | 2.266 | 2.266 | +0.152 | +0.152 ± 0.007 * | +0.149 | 0.016 / 0.022 | 0.00017 (1) | 1283 | 19.3 |
| kairos-23m | head | 512 | 2.637 | 2.529 | 2.529 | +0.042 | +0.042 ± 0.001 * | +0.053 | 0.016 / 0.021 | 0.00061 (0) | 1083 | 6.5 |
| kairos-23m | head | 32768 | 2.637 | 2.326 | 2.326 | +0.125 | +0.125 ± 0.008 * | +0.143 | 0.016 / 0.024 | 0.0024 (1) | 1917 | 13.9 |
| kairos-23m | lora | 512 | 2.637 | 2.484 | 2.484 | +0.060 | +0.060 ± 0.002 * | +0.070 | 0.016 / 0.013 | 9.6e-05 (0) | 1033 | 12.4 |
| kairos-23m | lora | 32768 | 2.637 | 2.210 | 2.210 | +0.177 | +0.177 ± 0.019 * | +0.164 | 0.016 / 0.020 | 0.0015 (2) | 1267 | 22.2 |
| timesfm25-200m | full | 512 | 2.537 | 2.403 | 2.403 | +0.054 | +0.054 ± 0.001 * | +0.064 | 0.026 / 0.009 | 8.4e-06 (0) | 300 | 3.4 |
| timesfm25-200m | full | 32768 | 2.537 | 1.925 | 1.925 | +0.276 | +0.276 ± 0.015 * | +0.297 | 0.026 / 0.032 | 0.00013 (2) | 1450 | 14.9 |
| timesfm25-200m | head | 512 | 2.537 | 2.514 | 2.514 | +0.009 | +0.009 ± 0.000 * | +0.012 | 0.026 / 0.012 | 1.7e-05 (0) | 450 | 1.9 |
| timesfm25-200m | head | 32768 | 2.537 | 2.337 | 2.337 | +0.082 | +0.082 ± 0.004 * | +0.063 | 0.026 / 0.033 | 0.00027 (2) | 1867 | 8.4 |
| timesfm25-200m | lora | 512 | 2.537 | 2.393 | 2.393 | +0.058 | +0.058 ± 0.009 * | +0.070 | 0.026 / 0.012 | 0.00068 (2) | 300 | 3.5 |
| timesfm25-200m | lora | 32768 | 2.537 | 1.936 | 1.936 | +0.271 | +0.271 ± 0.039 * | +0.291 | 0.026 / 0.021 | 0.00068 (2) | 1717 | 15.9 |
| timesfm3-331m | full | 512 | 2.402 | 2.297 | 2.297 | +0.045 | +0.045 ± 0.001 * | +0.034 | 0.013 / 0.007 | 1.5e-05 (0) | 300 | 8.1 |
| timesfm3-331m | full | 32768 | 2.402 | 1.828 | 1.828 | +0.273 | +0.273 ± 0.010 * | +0.296 | 0.013 / 0.022 | 6e-05 (1) | 1750 | 43.5 |
| timesfm3-331m | head | 512 | 2.402 | 2.377 | 2.377 | +0.010 | +0.010 ± 0.000 * | +0.010 | 0.013 / 0.007 | 0.00012 (0) | 583 | 5.7 |
| timesfm3-331m | head | 32768 | 2.402 | 2.237 | 2.237 | +0.071 | +0.071 ± 0.002 * | +0.060 | 0.013 / 0.022 | 0.00048 (1) | 2000 | 21.9 |
| timesfm3-331m | lora | 512 | 2.402 | 2.232 | 2.232 | +0.073 | +0.073 ± 0.003 * | +0.055 | 0.013 / 0.017 | 0.00024 (1) | 350 | 8.7 |
| timesfm3-331m | lora | 32768 | 2.402 | 1.931 | 1.931 | +0.218 | +0.218 ± 0.010 * | +0.238 | 0.013 / 0.016 | 0.00024 (1) | 1933 | 40.2 |
| tirex2-83m | full | 512 | 2.375 | 2.296 | 2.296 | +0.033 | +0.033 ± 0.001 * | +0.028 | 0.009 / 0.009 | 3.4e-05 (0) | 300 | 19.6 |
| tirex2-83m | full | 32768 | 2.375 | 1.817 | 1.817 | +0.268 | +0.268 ± 0.023 * | +0.304 | 0.009 / 0.013 | 0.00014 (1) | 1617 | 92.9 |
| tirex2-83m | head | 512 | 2.375 | 2.372 | 2.372 | +0.001 | +0.001 ± 0.001 | +0.003 | 0.009 / 0.006 | 7.6e-05 (0) | 550 | 8.4 |
| tirex2-83m | head | 32768 | 2.375 | 2.350 | 2.350 | +0.010 | +0.010 ± 0.004 * | +0.014 | 0.009 / 0.011 | 0.0003 (1) | 1700 | 29.8 |
| tirex2-83m | lora | 512 | 2.375 | 2.287 | 2.287 | +0.038 | +0.038 ± 0.000 * | +0.035 | 0.009 / 0.010 | 8.5e-05 (0) | 450 | 23.4 |
| tirex2-83m | lora | 32768 | 2.375 | 1.785 | 1.785 | +0.286 | +0.286 ± 0.015 * | +0.297 | 0.009 / 0.006 | 0.0014 (2) | 1783 | 113.3 |
| nbeats | full | 512 | 4.272 | 3.180 | 3.180 | +0.295 | +0.295 ± 0.002 * | +0.540 | 0.230 / 0.053 | 3e-05 (0) | 600 | 0.3 |
| nbeats | full | 32768 | 4.272 | 2.574 | 2.574 | +0.507 | +0.507 ± 0.002 * | +0.784 | 0.230 / 0.021 | 0.00048 (2) | 1967 | 1.5 |

### ecg (OOD real)

| model | method | budget | ZS MASE | deployed MASE | ft_effect MASE | g_dep (MASE) | g_ft (MASE) mean ± sd | g_ft (WQL) | ZS / ft PCE | LR (grid idx) | steps | GPU-min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chronos2-28m | full | 512 | 1.727 | 1.569 | 1.569 | +0.096 | +0.096 ± 0.004 * | +0.114 | 0.036 / 0.032 | 5.9e-06 (1) | 300 | 1.0 |
| chronos2-28m | full | 32768 | 1.727 | 1.386 | 1.386 | +0.220 | +0.220 ± 0.004 * | +0.253 | 0.036 / 0.020 | 5.9e-06 (1) | 1833 | 5.4 |
| chronos2-28m | head | 512 | 1.727 | 1.660 | 1.660 | +0.039 | +0.039 ± 0.001 * | +0.051 | 0.036 / 0.019 | 2.1e-05 (0) | 650 | 0.8 |
| chronos2-28m | head | 32768 | 1.727 | 1.619 | 1.619 | +0.064 | +0.064 ± 0.002 * | +0.077 | 0.036 / 0.010 | 8.5e-05 (1) | 1200 | 2.0 |
| chronos2-28m | lora | 512 | 1.727 | 1.547 | 1.547 | +0.110 | +0.110 ± 0.000 * | +0.127 | 0.036 / 0.022 | 1.9e-05 (0) | 517 | 1.9 |
| chronos2-28m | lora | 32768 | 1.727 | 1.408 | 1.408 | +0.204 | +0.204 ± 0.006 * | +0.237 | 0.036 / 0.017 | 0.0003 (2) | 1483 | 7.2 |
| chronos2-120m | full | 512 | 1.633 | 1.504 | 1.504 | +0.083 | +0.083 ± 0.011 * | +0.099 | 0.040 / 0.050 | 3e-05 (2) | 300 | 2.1 |
| chronos2-120m | full | 32768 | 1.633 | 1.336 | 1.336 | +0.201 | +0.201 ± 0.005 * | +0.239 | 0.040 / 0.021 | 7.4e-06 (1) | 1717 | 11.0 |
| chronos2-120m | head | 512 | 1.633 | 1.577 | 1.577 | +0.035 | +0.035 ± 0.001 * | +0.052 | 0.040 / 0.019 | 3.4e-05 (0) | 533 | 1.2 |
| chronos2-120m | head | 32768 | 1.633 | 1.536 | 1.536 | +0.061 | +0.061 ± 0.001 * | +0.084 | 0.040 / 0.011 | 3.4e-05 (0) | 1967 | 4.2 |
| chronos2-120m | lora | 512 | 1.633 | 1.470 | 1.470 | +0.105 | +0.105 ± 0.009 * | +0.124 | 0.040 / 0.038 | 0.0003 (2) | 300 | 3.3 |
| chronos2-120m | lora | 32768 | 1.633 | 1.354 | 1.354 | +0.187 | +0.187 ± 0.001 * | +0.220 | 0.040 / 0.022 | 7.6e-05 (1) | 1483 | 12.8 |
| chronos3-25m | full | 512 | 1.535 | 1.434 | 1.434 | +0.068 | +0.068 ± 0.002 * | +0.070 | 0.010 / 0.023 | 3.3e-06 (1) | 300 | 2.9 |
| chronos3-25m | full | 32768 | 1.535 | 1.317 | 1.317 | +0.153 | +0.153 ± 0.004 * | +0.165 | 0.010 / 0.014 | 3.3e-06 (1) | 1267 | 12.4 |
| chronos3-25m | head | 512 | 1.535 | 1.513 | 1.513 | +0.014 | +0.014 ± 0.001 * | +0.015 | 0.010 / 0.011 | 8.4e-06 (0) | 800 | 2.7 |
| chronos3-25m | head | 32768 | 1.535 | 1.490 | 1.490 | +0.030 | +0.030 ± 0.014 * | +0.032 | 0.010 / 0.009 | 0.00013 (2) | 1200 | 6.0 |
| chronos3-25m | lora | 512 | 1.535 | 1.439 | 1.439 | +0.064 | +0.064 ± 0.001 * | +0.067 | 0.010 / 0.015 | 1.1e-05 (0) | 467 | 4.3 |
| chronos3-25m | lora | 32768 | 1.535 | 1.323 | 1.323 | +0.148 | +0.148 ± 0.002 * | +0.161 | 0.010 / 0.009 | 0.00017 (2) | 1150 | 15.1 |
| chronos3-46m | full | 512 | 1.472 | 1.393 | 1.393 | +0.055 | +0.055 ± 0.001 * | +0.048 | 0.014 / 0.029 | 2.1e-06 (1) | 300 | 4.5 |
| chronos3-46m | full | 32768 | 1.472 | 1.282 | 1.282 | +0.138 | +0.138 ± 0.010 * | +0.149 | 0.014 / 0.013 | 8.3e-06 (2) | 1567 | 23.9 |
| chronos3-46m | head | 512 | 1.472 | 1.457 | 1.457 | +0.010 | +0.010 ± 0.001 * | +0.012 | 0.014 / 0.014 | 4.7e-06 (0) | 800 | 4.1 |
| chronos3-46m | head | 32768 | 1.472 | 1.443 | 1.443 | +0.020 | +0.020 ± 0.005 * | +0.022 | 0.014 / 0.020 | 7.5e-05 (2) | 633 | 6.4 |
| chronos3-46m | lora | 512 | 1.472 | 1.386 | 1.386 | +0.060 | +0.060 ± 0.003 * | +0.055 | 0.014 / 0.027 | 0.00017 (2) | 300 | 5.3 |
| chronos3-46m | lora | 32768 | 1.472 | 1.272 | 1.272 | +0.146 | +0.146 ± 0.002 * | +0.153 | 0.014 / 0.005 | 4.2e-05 (1) | 2000 | 29.7 |
| chronos3-156m | full | 512 | 1.410 | 1.343 | 1.343 | +0.049 | +0.049 ± 0.002 * | +0.053 | 0.015 / 0.018 | 2.9e-07 (0) | 300 | 13.3 |
| chronos3-156m | full | 32768 | 1.410 | 1.238 | 1.238 | +0.130 | +0.130 ± 0.006 * | +0.144 | 0.015 / 0.008 | 4.6e-06 (2) | 1633 | 70.5 |
| chronos3-156m | head | 512 | 1.410 | 1.400 | 1.400 | +0.007 | +0.007 ± 0.001 * | +0.012 | 0.015 / 0.015 | 3.3e-06 (0) | 583 | 8.9 |
| chronos3-156m | head | 32768 | 1.410 | 1.380 | 1.380 | +0.022 | +0.022 ± 0.006 * | +0.027 | 0.015 / 0.013 | 5.3e-05 (2) | 1017 | 19.4 |
| chronos3-156m | lora | 512 | 1.410 | 1.338 | 1.338 | +0.053 | +0.053 ± 0.001 * | +0.058 | 0.015 / 0.013 | 2.4e-05 (1) | 300 | 14.9 |
| chronos3-156m | lora | 32768 | 1.410 | 1.230 | 1.230 | +0.136 | +0.136 ± 0.011 * | +0.149 | 0.015 / 0.011 | 9.5e-05 (2) | 1450 | 65.4 |
| toto2-4m | full | 512 | 1.678 | 1.639 | 1.639 | +0.024 | +0.024 ± 0.000 * | +0.022 | 0.008 / 0.010 | 0.00054 (0) | 400 | 1.2 |
| toto2-4m | full | 32768 | 1.678 | 1.558 | 1.558 | +0.074 | +0.074 ± 0.002 * | +0.090 | 0.008 / 0.017 | 0.0087 (2) | 1400 | 5.1 |
| toto2-4m | head | 512 | 1.678 | 1.661 | 1.661 | +0.010 | +0.010 ± 0.000 * | +0.008 | 0.008 / 0.008 | 0.0035 (0) | 350 | 0.7 |
| toto2-4m | head | 32768 | 1.678 | 1.639 | 1.639 | +0.024 | +0.024 ± 0.001 * | +0.029 | 0.008 / 0.011 | 0.0035 (0) | 2000 | 3.5 |
| toto2-4m | lora | 512 | 1.678 | 1.635 | 1.635 | +0.026 | +0.026 ± 0.000 * | +0.025 | 0.008 / 0.010 | 0.00019 (0) | 450 | 1.5 |
| toto2-4m | lora | 32768 | 1.678 | 1.541 | 1.541 | +0.086 | +0.086 ± 0.010 * | +0.104 | 0.008 / 0.020 | 0.0031 (2) | 1583 | 6.3 |
| toto2-22m | full | 512 | 1.583 | 1.536 | 1.536 | +0.030 | +0.030 ± 0.000 * | +0.035 | 0.023 / 0.013 | 0.00097 (1) | 300 | 1.6 |
| toto2-22m | full | 32768 | 1.583 | 1.431 | 1.431 | +0.101 | +0.101 ± 0.005 * | +0.116 | 0.023 / 0.012 | 0.0039 (2) | 1333 | 7.9 |
| toto2-22m | head | 512 | 1.583 | 1.565 | 1.565 | +0.012 | +0.012 ± 0.000 * | +0.012 | 0.023 / 0.012 | 0.0022 (0) | 417 | 1.0 |
| toto2-22m | head | 32768 | 1.583 | 1.533 | 1.533 | +0.032 | +0.032 ± 0.003 * | +0.034 | 0.023 / 0.011 | 0.0088 (1) | 1400 | 4.2 |
| toto2-22m | lora | 512 | 1.583 | 1.523 | 1.523 | +0.039 | +0.039 ± 0.001 * | +0.042 | 0.023 / 0.013 | 0.00012 (0) | 483 | 2.3 |
| toto2-22m | lora | 32768 | 1.583 | 1.427 | 1.427 | +0.104 | +0.104 ± 0.009 * | +0.116 | 0.023 / 0.020 | 0.00048 (1) | 1633 | 8.2 |
| toto2-313m | full | 512 | 1.435 | 1.408 | 1.408 | +0.019 | +0.019 ± 0.001 * | +0.019 | 0.019 / 0.019 | 0.00027 (0) | 350 | 6.0 |
| toto2-313m | full | 32768 | 1.435 | 1.325 | 1.325 | +0.079 | +0.079 ± 0.009 * | +0.087 | 0.019 / 0.016 | 0.0011 (1) | 1217 | 21.4 |
| toto2-313m | head | 512 | 1.435 | 1.430 | 1.430 | +0.003 | +0.003 ± 0.000 * | +0.002 | 0.019 / 0.016 | 0.0019 (0) | 300 | 2.8 |
| toto2-313m | head | 32768 | 1.435 | 1.421 | 1.421 | +0.010 | +0.010 ± 0.001 * | +0.009 | 0.019 / 0.006 | 0.0078 (1) | 950 | 9.3 |
| toto2-313m | lora | 512 | 1.435 | 1.390 | 1.390 | +0.032 | +0.032 ± 0.001 * | +0.032 | 0.019 / 0.015 | 7.6e-05 (0) | 400 | 6.1 |
| toto2-313m | lora | 32768 | 1.435 | 1.317 | 1.317 | +0.086 | +0.086 ± 0.007 * | +0.091 | 0.019 / 0.022 | 0.0003 (1) | 1083 | 20.3 |
| timestral-5m | full | 512 | 1.586 | 1.549 | 1.549 | +0.024 | +0.024 ± 0.001 * | +0.024 | 0.004 / 0.009 | 5.4e-05 (0) | 300 | 1.9 |
| timestral-5m | full | 32768 | 1.586 | 1.439 | 1.439 | +0.098 | +0.098 ± 0.003 * | +0.117 | 0.004 / 0.006 | 0.00021 (1) | 1750 | 10.2 |
| timestral-5m | head | 512 | 1.586 | 1.584 | 1.584 | +0.001 | +0.001 ± 0.001 | +0.001 | 0.004 / 0.006 | 9.6e-05 (0) | 400 | 1.3 |
| timestral-5m | head | 32768 | 1.586 | 1.568 | 1.568 | +0.012 | +0.012 ± 0.002 * | +0.016 | 0.004 / 0.009 | 0.00038 (1) | 1533 | 5.6 |
| timestral-5m | lora | 512 | 1.586 | 1.548 | 1.548 | +0.025 | +0.025 ± 0.000 * | +0.025 | 0.004 / 0.007 | 6.8e-05 (0) | 500 | 3.9 |
| timestral-5m | lora | 32768 | 1.586 | 1.447 | 1.447 | +0.092 | +0.092 ± 0.007 * | +0.108 | 0.004 / 0.012 | 0.0011 (2) | 1783 | 16.4 |
| timestral-28m | full | 512 | 1.512 | 1.473 | 1.473 | +0.026 | +0.026 ± 0.000 * | +0.026 | 0.012 / 0.012 | 2.4e-05 (0) | 300 | 2.9 |
| timestral-28m | full | 32768 | 1.512 | 1.388 | 1.388 | +0.085 | +0.085 ± 0.004 * | +0.100 | 0.012 / 0.011 | 0.00038 (2) | 1133 | 11.9 |
| timestral-28m | head | 512 | 1.512 | 1.511 | 1.511 | +0.000 | +0.000 ± 0.000 * | +0.000 | 0.012 / 0.013 | 6e-05 (0) | 300 | 1.3 |
| timestral-28m | head | 32768 | 1.512 | 1.495 | 1.495 | +0.011 | +0.011 ± 0.001 * | +0.015 | 0.012 / 0.014 | 0.00024 (1) | 1583 | 6.2 |
| timestral-28m | lora | 512 | 1.512 | 1.470 | 1.470 | +0.029 | +0.029 ± 0.000 * | +0.027 | 0.012 / 0.009 | 6.8e-05 (0) | 400 | 4.6 |
| timestral-28m | lora | 32768 | 1.512 | 1.368 | 1.368 | +0.100 | +0.100 ± 0.008 * | +0.111 | 0.012 / 0.010 | 0.0011 (2) | 1400 | 17.4 |
| timestral-123m | full | 512 | 1.445 | 1.391 | 1.391 | +0.038 | +0.038 ± 0.000 * | +0.037 | 0.011 / 0.012 | 1.7e-05 (0) | 300 | 4.7 |
| timestral-123m | full | 32768 | 1.445 | 1.304 | 1.304 | +0.103 | +0.103 ± 0.009 * | +0.112 | 0.011 / 0.015 | 6.7e-05 (1) | 1100 | 16.0 |
| timestral-123m | head | 512 | 1.445 | 1.441 | 1.441 | +0.002 | +0.002 ± 0.000 * | -0.001 | 0.011 / 0.014 | 3.8e-05 (0) | 700 | 3.3 |
| timestral-123m | head | 32768 | 1.445 | 1.430 | 1.430 | +0.010 | +0.010 ± 0.001 * | +0.012 | 0.011 / 0.009 | 0.00015 (1) | 1517 | 8.1 |
| timestral-123m | lora | 512 | 1.445 | 1.386 | 1.386 | +0.042 | +0.042 ± 0.001 * | +0.041 | 0.011 / 0.010 | 0.00021 (1) | 300 | 6.9 |
| timestral-123m | lora | 32768 | 1.445 | 1.310 | 1.310 | +0.098 | +0.098 ± 0.008 * | +0.106 | 0.011 / 0.016 | 0.00086 (2) | 1117 | 27.7 |
| timestral-209m | full | 512 | 1.417 | 1.377 | 1.377 | +0.029 | +0.029 ± 0.001 * | +0.026 | 0.010 / 0.015 | 1.7e-05 (0) | 300 | 5.5 |
| timestral-209m | full | 32768 | 1.417 | 1.293 | 1.293 | +0.092 | +0.092 ± 0.004 * | +0.101 | 0.010 / 0.009 | 6.7e-05 (1) | 1217 | 20.4 |
| timestral-209m | head | 512 | 1.417 | 1.413 | 1.413 | +0.003 | +0.003 ± 0.000 * | +0.002 | 0.010 / 0.006 | 3.4e-05 (0) | 333 | 2.3 |
| timestral-209m | head | 32768 | 1.417 | 1.407 | 1.407 | +0.007 | +0.007 ± 0.000 * | +0.009 | 0.010 / 0.010 | 0.00014 (1) | 1250 | 8.3 |
| timestral-209m | lora | 512 | 1.417 | 1.369 | 1.369 | +0.035 | +0.035 ± 0.001 * | +0.032 | 0.010 / 0.007 | 0.00021 (1) | 300 | 8.3 |
| timestral-209m | lora | 32768 | 1.417 | 1.295 | 1.295 | +0.090 | +0.090 ± 0.003 * | +0.095 | 0.010 / 0.009 | 0.00021 (1) | 1300 | 31.8 |
| moirai2-11m | full | 512 | 1.761 | 1.635 | 1.635 | +0.074 | +0.074 ± 0.000 * | +0.074 | 0.022 / 0.009 | 1.7e-05 (0) | 300 | 1.0 |
| moirai2-11m | full | 32768 | 1.761 | 1.458 | 1.458 | +0.189 | +0.189 ± 0.008 * | +0.226 | 0.022 / 0.026 | 0.00027 (2) | 1533 | 5.3 |
| moirai2-11m | head | 512 | 1.761 | 1.722 | 1.722 | +0.023 | +0.023 ± 0.000 * | +0.016 | 0.022 / 0.014 | 7.6e-05 (0) | 517 | 0.7 |
| moirai2-11m | head | 32768 | 1.761 | 1.648 | 1.648 | +0.066 | +0.066 ± 0.007 * | +0.076 | 0.022 / 0.015 | 0.0012 (2) | 1850 | 2.9 |
| moirai2-11m | lora | 512 | 1.761 | 1.601 | 1.601 | +0.095 | +0.095 ± 0.001 * | +0.096 | 0.022 / 0.026 | 0.00086 (2) | 300 | 1.5 |
| moirai2-11m | lora | 32768 | 1.761 | 1.461 | 1.461 | +0.187 | +0.187 ± 0.010 * | +0.218 | 0.022 / 0.015 | 0.00086 (2) | 1783 | 7.3 |
| flowstate-r1.1 | full | 512 | 1.884 | 1.792 | 1.792 | +0.050 | +0.050 ± 0.003 * | +0.053 | 0.012 / 0.043 | 7.5e-05 (2) | 300 | 9.2 |
| flowstate-r1.1 | full | 32768 | 1.884 | 1.465 | 1.465 | +0.251 | +0.251 ± 0.017 * | +0.301 | 0.012 / 0.019 | 7.5e-05 (2) | 1717 | 52.1 |
| flowstate-r1.1 | head | 512 | 1.884 | 1.854 | 1.854 | +0.016 | +0.016 ± 0.000 * | +0.015 | 0.012 / 0.010 | 0.00012 (0) | 633 | 7.4 |
| flowstate-r1.1 | head | 32768 | 1.884 | 1.825 | 1.825 | +0.032 | +0.032 ± 0.001 * | +0.038 | 0.012 / 0.006 | 0.00048 (1) | 1550 | 20.1 |
| flowstate-r1.1 | lora | 512 | 1.884 | 1.808 | 1.808 | +0.041 | +0.041 ± 0.001 * | +0.040 | 0.012 / 0.015 | 0.00054 (2) | 300 | 9.2 |
| flowstate-r1.1 | lora | 32768 | 1.884 | 1.522 | 1.522 | +0.213 | +0.213 ± 0.009 * | +0.256 | 0.012 / 0.013 | 0.00054 (2) | 1917 | 46.1 |
| kairos-23m | full | 512 | 1.930 | 1.783 | 1.783 | +0.079 | +0.079 ± 0.005 * | +0.099 | 0.014 / 0.018 | 0.00068 (2) | 317 | 5.5 |
| kairos-23m | full | 32768 | 1.930 | 1.597 | 1.597 | +0.190 | +0.190 ± 0.002 * | +0.228 | 0.014 / 0.009 | 0.00017 (1) | 2000 | 29.2 |
| kairos-23m | head | 512 | 1.930 | 1.893 | 1.893 | +0.019 | +0.019 ± 0.002 * | +0.032 | 0.014 / 0.008 | 0.0024 (1) | 300 | 2.7 |
| kairos-23m | head | 32768 | 1.930 | 1.802 | 1.802 | +0.069 | +0.069 ± 0.005 * | +0.100 | 0.014 / 0.004 | 0.0024 (1) | 1883 | 14.4 |
| kairos-23m | lora | 512 | 1.930 | 1.808 | 1.808 | +0.065 | +0.065 ± 0.001 * | +0.090 | 0.014 / 0.009 | 9.6e-05 (0) | 883 | 10.2 |
| kairos-23m | lora | 32768 | 1.930 | 1.612 | 1.612 | +0.180 | +0.180 ± 0.011 * | +0.212 | 0.014 / 0.014 | 0.0015 (2) | 1950 | 28.2 |
| timesfm25-200m | full | 512 | 1.758 | 1.642 | 1.642 | +0.068 | +0.068 ± 0.003 * | +0.063 | 0.012 / 0.014 | 8.4e-06 (0) | 300 | 3.5 |
| timesfm25-200m | full | 32768 | 1.758 | 1.498 | 1.498 | +0.160 | +0.160 ± 0.005 * | +0.170 | 0.012 / 0.019 | 0.00013 (2) | 1250 | 13.8 |
| timesfm25-200m | head | 512 | 1.758 | 1.755 | 1.755 | +0.002 | +0.002 ± 0.000 * | +0.002 | 0.012 / 0.003 | 1.7e-05 (0) | 300 | 1.5 |
| timesfm25-200m | head | 32768 | 1.758 | 1.689 | 1.689 | +0.040 | +0.040 ± 0.000 * | +0.062 | 0.012 / 0.009 | 6.7e-05 (1) | 2000 | 8.0 |
| timesfm25-200m | lora | 512 | 1.758 | 1.624 | 1.624 | +0.080 | +0.080 ± 0.000 * | +0.074 | 0.012 / 0.009 | 0.00017 (1) | 300 | 3.7 |
| timesfm25-200m | lora | 32768 | 1.758 | 1.479 | 1.479 | +0.173 | +0.173 ± 0.011 * | +0.178 | 0.012 / 0.010 | 0.00068 (2) | 1500 | 16.0 |
| timesfm3-331m | full | 512 | 1.631 | 1.557 | 1.557 | +0.046 | +0.046 ± 0.000 * | +0.044 | 0.014 / 0.042 | 6e-05 (1) | 300 | 8.2 |
| timesfm3-331m | full | 32768 | 1.631 | 1.413 | 1.413 | +0.144 | +0.144 ± 0.003 * | +0.154 | 0.014 / 0.014 | 6e-05 (1) | 1533 | 40.8 |
| timesfm3-331m | head | 512 | 1.631 | 1.632 | 1.632 | -0.000 | -0.000 ± 0.000 | +0.002 | 0.014 / 0.010 | 0.00012 (0) | 417 | 4.6 |
| timesfm3-331m | head | 32768 | 1.631 | 1.567 | 1.567 | +0.040 | +0.040 ± 0.001 * | +0.045 | 0.014 / 0.008 | 0.00048 (1) | 2000 | 21.7 |
| timesfm3-331m | lora | 512 | 1.631 | 1.533 | 1.533 | +0.062 | +0.062 ± 0.004 * | +0.059 | 0.014 / 0.025 | 0.00096 (2) | 300 | 8.2 |
| timesfm3-331m | lora | 32768 | 1.631 | 1.416 | 1.416 | +0.141 | +0.141 ± 0.008 * | +0.151 | 0.014 / 0.015 | 0.00096 (2) | 1333 | 33.4 |
| tirex2-83m | full | 512 | 1.658 | 1.595 | 1.595 | +0.039 | +0.039 ± 0.000 * | +0.040 | 0.009 / 0.007 | 3.4e-05 (0) | 300 | 19.4 |
| tirex2-83m | full | 32768 | 1.658 | 1.409 | 1.409 | +0.163 | +0.163 ± 0.006 * | +0.191 | 0.009 / 0.014 | 0.00014 (1) | 1900 | 114.1 |
| tirex2-83m | head | 512 | 1.658 | 1.631 | 1.631 | +0.016 | +0.016 ± 0.000 * | +0.015 | 0.009 / 0.010 | 7.6e-05 (0) | 733 | 10.5 |
| tirex2-83m | head | 32768 | 1.658 | 1.616 | 1.616 | +0.026 | +0.026 ± 0.001 * | +0.035 | 0.009 / 0.007 | 0.0012 (2) | 1967 | 31.2 |
| tirex2-83m | lora | 512 | 1.658 | 1.593 | 1.593 | +0.040 | +0.040 ± 0.001 * | +0.042 | 0.009 / 0.009 | 0.00034 (1) | 300 | 19.1 |
| tirex2-83m | lora | 32768 | 1.658 | 1.439 | 1.439 | +0.142 | +0.142 ± 0.015 * | +0.165 | 0.009 / 0.011 | 0.0014 (2) | 1500 | 93.6 |
| nbeats | full | 512 | 2.870 | 2.549 | 2.549 | +0.119 | +0.119 ± 0.011 * | +0.305 | 0.223 / 0.051 | 0.00012 (1) | 367 | 0.3 |
| nbeats | full | 32768 | 2.870 | 1.864 | 1.864 | +0.432 | +0.432 ± 0.009 * | +0.632 | 0.223 / 0.009 | 0.00048 (2) | 2000 | 1.4 |

### electricity/H (negative control)

| model | method | budget | ZS MASE | deployed MASE | ft_effect MASE | g_dep (MASE) | g_ft (MASE) mean ± sd | g_ft (WQL) | ZS / ft PCE | LR (grid idx) | steps | GPU-min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chronos2-28m | full | 512 | 1.021 | 1.021 | 0.994 | +0.000 | +0.026 ± 0.004 * | +0.032 | 0.029 / 0.034 | 1.5e-06 (0) | 300 | 1.0 |
| chronos2-28m | full | 32768 | 1.021 | 0.963 | 0.963 | +0.058 | +0.058 ± 0.020 * | +0.079 | 0.029 / 0.028 | 1.5e-06 (0) | 483 | 1.5 |
| chronos2-28m | head | 512 | 1.021 | 1.021 | 1.023 | +0.000 | -0.002 ± 0.003 | -0.004 | 0.029 / 0.033 | 2.1e-05 (0) | 300 | 0.5 |
| chronos2-28m | head | 32768 | 1.021 | 1.015 | 1.014 | +0.006 | +0.007 ± 0.004 | +0.009 | 0.029 / 0.032 | 2.1e-05 (0) | 517 | 1.0 |
| chronos2-28m | lora | 512 | 1.021 | 1.021 | 1.015 | +0.000 | +0.005 ± 0.002 * | +0.007 | 0.029 / 0.034 | 1.9e-05 (0) | 300 | 1.4 |
| chronos2-28m | lora | 32768 | 1.021 | 0.961 | 0.961 | +0.060 | +0.060 ± 0.026 * | +0.085 | 0.029 / 0.028 | 7.6e-05 (1) | 483 | 2.2 |
| chronos2-120m | full | 512 | 0.894 | 0.894 | 0.892 | +0.000 | +0.002 ± 0.001 | +0.002 | 0.020 / 0.028 | 1.9e-06 (0) | 300 | 2.0 |
| chronos2-120m | full | 32768 | 0.894 | 0.890 | 0.890 | +0.005 | +0.004 ± 0.006 | +0.009 | 0.020 / 0.023 | 1.9e-06 (0) | 417 | 3.2 |
| chronos2-120m | head | 512 | 0.894 | 0.894 | 0.899 | +0.000 | -0.006 ± 0.006 | -0.009 | 0.020 / 0.029 | 3.4e-05 (0) | 300 | 0.8 |
| chronos2-120m | head | 32768 | 0.894 | 0.894 | 0.897 | +0.000 | -0.003 ± 0.007 | -0.003 | 0.020 / 0.021 | 3.4e-05 (0) | 317 | 1.3 |
| chronos2-120m | lora | 512 | 0.894 | 0.894 | 0.896 | +0.000 | -0.002 ± 0.000 * | -0.001 | 0.020 / 0.023 | 1.9e-05 (0) | 300 | 2.4 |
| chronos2-120m | lora | 32768 | 0.894 | 0.894 | 0.892 | +0.000 | +0.003 ± 0.000 * | +0.006 | 0.020 / 0.023 | 7.6e-05 (1) | 383 | 3.0 |
| chronos3-25m | full | 512 | 0.999 | 0.936 | 0.936 | +0.065 | +0.065 ± 0.007 * | +0.065 | 0.024 / 0.024 | 8.2e-07 (0) | 300 | 2.8 |
| chronos3-25m | full | 32768 | 0.999 | 0.914 | 0.914 | +0.091 | +0.091 ± 0.083 | +0.128 | 0.024 / 0.016 | 3.3e-06 (1) | 800 | 6.8 |
| chronos3-25m | head | 512 | 0.999 | 1.002 | 1.002 | -0.003 | -0.003 ± 0.002 | +0.004 | 0.024 / 0.025 | 8.4e-06 (0) | 350 | 1.5 |
| chronos3-25m | head | 32768 | 0.999 | 0.994 | 0.994 | +0.005 | +0.005 ± 0.005 | +0.015 | 0.024 / 0.019 | 8.4e-06 (0) | 583 | 2.9 |
| chronos3-25m | lora | 512 | 0.999 | 0.924 | 0.924 | +0.078 | +0.078 ± 0.005 * | +0.062 | 0.024 / 0.023 | 1.1e-05 (0) | 467 | 4.1 |
| chronos3-25m | lora | 32768 | 0.999 | 0.948 | 0.948 | +0.052 | +0.052 ± 0.006 * | +0.070 | 0.024 / 0.020 | 1.1e-05 (0) | 883 | 7.4 |
| chronos3-46m | full | 512 | 1.035 | 1.026 | 1.026 | +0.009 | +0.009 ± 0.002 * | -0.007 | 0.022 / 0.025 | 5.2e-07 (0) | 300 | 4.4 |
| chronos3-46m | full | 32768 | 1.035 | 0.985 | 0.985 | +0.051 | +0.051 ± 0.050 | +0.077 | 0.022 / 0.023 | 5.2e-07 (0) | 383 | 6.3 |
| chronos3-46m | head | 512 | 1.035 | 1.036 | 1.036 | -0.000 | -0.000 ± 0.001 | +0.002 | 0.022 / 0.021 | 4.7e-06 (0) | 317 | 2.0 |
| chronos3-46m | head | 32768 | 1.035 | 1.034 | 1.034 | +0.002 | +0.002 ± 0.006 | +0.004 | 0.022 / 0.017 | 4.7e-06 (0) | 550 | 3.7 |
| chronos3-46m | lora | 512 | 1.035 | 1.031 | 1.031 | +0.004 | +0.004 ± 0.000 * | +0.004 | 0.022 / 0.019 | 1.1e-05 (0) | 300 | 4.9 |
| chronos3-46m | lora | 32768 | 1.035 | 1.010 | 1.010 | +0.025 | +0.025 ± 0.029 | +0.040 | 0.022 / 0.019 | 1.1e-05 (0) | 417 | 7.7 |
| chronos3-156m | full | 512 | 1.013 | 1.009 | 0.990 | +0.004 | +0.023 ± 0.010 * | -0.001 | 0.017 / 0.023 | 2.9e-07 (0) | 300 | 13.0 |
| chronos3-156m | full | 32768 | 1.013 | 0.933 | 0.933 | +0.084 | +0.084 ± 0.062 | +0.104 | 0.017 / 0.021 | 2.9e-07 (0) | 467 | 21.4 |
| chronos3-156m | head | 512 | 1.013 | 1.016 | 1.016 | -0.003 | -0.003 ± 0.001 * | -0.003 | 0.017 / 0.017 | 3.3e-06 (0) | 317 | 5.5 |
| chronos3-156m | head | 32768 | 1.013 | 1.011 | 1.011 | +0.002 | +0.002 ± 0.002 | +0.003 | 0.017 / 0.016 | 3.3e-06 (0) | 700 | 11.8 |
| chronos3-156m | lora | 512 | 1.013 | 1.009 | 1.009 | +0.004 | +0.004 ± 0.001 * | +0.004 | 0.017 / 0.013 | 5.9e-06 (0) | 300 | 14.1 |
| chronos3-156m | lora | 32768 | 1.013 | 0.963 | 0.963 | +0.051 | +0.051 ± 0.019 * | +0.069 | 0.017 / 0.017 | 5.9e-06 (0) | 633 | 25.7 |
| toto2-4m | full | 512 | 1.182 | 1.145 | 1.145 | +0.032 | +0.032 ± 0.002 * | +0.049 | 0.016 / 0.026 | 0.00054 (0) | 433 | 1.3 |
| toto2-4m | full | 32768 | 1.182 | 1.068 | 1.068 | +0.101 | +0.101 ± 0.007 * | +0.176 | 0.016 / 0.027 | 0.00054 (0) | 2000 | 4.7 |
| toto2-4m | head | 512 | 1.182 | 1.179 | 1.179 | +0.003 | +0.003 ± 0.001 * | +0.003 | 0.016 / 0.021 | 0.0035 (0) | 300 | 0.7 |
| toto2-4m | head | 32768 | 1.182 | 1.160 | 1.160 | +0.019 | +0.019 ± 0.003 * | +0.031 | 0.016 / 0.024 | 0.0035 (0) | 1017 | 1.9 |
| toto2-4m | lora | 512 | 1.182 | 1.132 | 1.132 | +0.043 | +0.043 ± 0.002 * | +0.085 | 0.016 / 0.025 | 0.00019 (0) | 567 | 1.7 |
| toto2-4m | lora | 32768 | 1.182 | 1.001 | 1.001 | +0.167 | +0.167 ± 0.053 * | +0.256 | 0.016 / 0.023 | 0.00077 (1) | 1017 | 3.9 |
| toto2-22m | full | 512 | 1.128 | 1.100 | 1.100 | +0.025 | +0.025 ± 0.003 * | +0.024 | 0.014 / 0.021 | 0.00024 (0) | 367 | 1.7 |
| toto2-22m | full | 32768 | 1.128 | 0.980 | 0.980 | +0.141 | +0.141 ± 0.038 * | +0.199 | 0.014 / 0.025 | 0.00097 (1) | 833 | 3.9 |
| toto2-22m | head | 512 | 1.128 | 1.123 | 1.121 | +0.004 | +0.006 ± 0.001 * | +0.005 | 0.014 / 0.018 | 0.0022 (0) | 317 | 0.9 |
| toto2-22m | head | 32768 | 1.128 | 1.113 | 1.113 | +0.013 | +0.013 ± 0.003 * | +0.017 | 0.014 / 0.021 | 0.0022 (0) | 800 | 2.1 |
| toto2-22m | lora | 512 | 1.128 | 1.078 | 1.078 | +0.045 | +0.045 ± 0.002 * | +0.047 | 0.014 / 0.021 | 0.00012 (0) | 400 | 1.8 |
| toto2-22m | lora | 32768 | 1.128 | 0.953 | 0.953 | +0.168 | +0.168 ± 0.005 * | +0.233 | 0.014 / 0.016 | 0.00012 (0) | 1317 | 5.0 |
| toto2-313m | full | 512 | 1.075 | 1.072 | 1.064 | +0.003 | +0.011 ± 0.001 * | +0.015 | 0.020 / 0.019 | 0.00027 (0) | 300 | 5.2 |
| toto2-313m | full | 32768 | 1.075 | 0.993 | 0.993 | +0.081 | +0.081 ± 0.059 | +0.150 | 0.020 / 0.028 | 0.00027 (0) | 567 | 9.7 |
| toto2-313m | head | 512 | 1.075 | 1.075 | 1.075 | +0.000 | +0.000 ± 0.000 | -0.000 | 0.020 / 0.017 | 0.0019 (0) | 317 | 2.9 |
| toto2-313m | head | 32768 | 1.075 | 1.073 | 1.073 | +0.001 | +0.002 ± 0.001 | +0.005 | 0.020 / 0.024 | 0.0019 (0) | 550 | 4.7 |
| toto2-313m | lora | 512 | 1.075 | 1.064 | 1.064 | +0.010 | +0.010 ± 0.005 | +0.015 | 0.020 / 0.022 | 7.6e-05 (0) | 333 | 5.5 |
| toto2-313m | lora | 32768 | 1.075 | 0.970 | 0.970 | +0.103 | +0.103 ± 0.031 * | +0.183 | 0.020 / 0.024 | 7.6e-05 (0) | 750 | 11.3 |
| timestral-5m | full | 512 | 1.014 | 1.014 | 0.963 | +0.000 | +0.052 ± 0.007 * | +0.053 | 0.025 / 0.016 | 5.4e-05 (0) | 300 | 2.0 |
| timestral-5m | full | 32768 | 1.014 | 0.921 | 0.921 | +0.097 | +0.097 ± 0.027 * | +0.105 | 0.025 / 0.020 | 5.4e-05 (0) | 883 | 5.0 |
| timestral-5m | head | 512 | 1.014 | 1.014 | 1.013 | +0.000 | +0.001 ± 0.000 * | +0.004 | 0.025 / 0.021 | 9.6e-05 (0) | 300 | 1.1 |
| timestral-5m | head | 32768 | 1.014 | 1.005 | 1.005 | +0.009 | +0.009 ± 0.003 * | +0.020 | 0.025 / 0.021 | 9.6e-05 (0) | 883 | 2.4 |
| timestral-5m | lora | 512 | 1.014 | 1.007 | 1.004 | +0.007 | +0.010 ± 0.002 * | +0.012 | 0.025 / 0.022 | 6.8e-05 (0) | 300 | 2.5 |
| timestral-5m | lora | 32768 | 1.014 | 0.945 | 0.945 | +0.071 | +0.071 ± 0.013 * | +0.074 | 0.025 / 0.017 | 0.00027 (1) | 1017 | 7.9 |
| timestral-28m | full | 512 | 0.932 | 0.932 | 0.901 | +0.000 | +0.034 ± 0.003 * | +0.030 | 0.012 / 0.018 | 2.4e-05 (0) | 300 | 2.8 |
| timestral-28m | full | 32768 | 0.932 | 0.869 | 0.869 | +0.070 | +0.070 ± 0.021 * | +0.078 | 0.012 / 0.018 | 2.4e-05 (0) | 783 | 5.6 |
| timestral-28m | head | 512 | 0.932 | 0.932 | 0.934 | +0.000 | -0.002 ± 0.001 * | -0.001 | 0.012 / 0.008 | 6e-05 (0) | 300 | 1.3 |
| timestral-28m | head | 32768 | 0.932 | 0.932 | 0.930 | +0.000 | +0.002 ± 0.001 | +0.007 | 0.012 / 0.015 | 6e-05 (0) | 633 | 2.3 |
| timestral-28m | lora | 512 | 0.932 | 0.932 | 0.925 | +0.000 | +0.007 ± 0.001 * | +0.008 | 0.012 / 0.008 | 6.8e-05 (0) | 300 | 3.6 |
| timestral-28m | lora | 32768 | 0.932 | 0.877 | 0.877 | +0.061 | +0.061 ± 0.016 * | +0.069 | 0.012 / 0.014 | 0.00027 (1) | 750 | 9.9 |
| timestral-123m | full | 512 | 0.945 | 0.945 | 0.921 | +0.000 | +0.026 ± 0.004 * | +0.019 | 0.013 / 0.019 | 1.7e-05 (0) | 300 | 4.2 |
| timestral-123m | full | 32768 | 0.945 | 0.898 | 0.898 | +0.051 | +0.051 ± 0.026 | +0.058 | 0.013 / 0.017 | 1.7e-05 (0) | 433 | 6.6 |
| timestral-123m | head | 512 | 0.945 | 0.945 | 0.948 | +0.000 | -0.003 ± 0.000 * | -0.002 | 0.013 / 0.009 | 3.8e-05 (0) | 300 | 1.8 |
| timestral-123m | head | 32768 | 0.945 | 0.945 | 0.945 | +0.000 | +0.001 ± 0.001 | +0.003 | 0.013 / 0.015 | 3.8e-05 (0) | 400 | 2.2 |
| timestral-123m | lora | 512 | 0.945 | 0.945 | 0.943 | +0.000 | +0.002 ± 0.001 * | +0.002 | 0.013 / 0.010 | 5.4e-05 (0) | 300 | 6.2 |
| timestral-123m | lora | 32768 | 0.945 | 0.884 | 0.884 | +0.067 | +0.067 ± 0.019 * | +0.078 | 0.013 / 0.015 | 0.00021 (1) | 650 | 12.6 |
| timestral-209m | full | 512 | 0.914 | 0.914 | 0.915 | +0.000 | -0.001 ± 0.003 | -0.008 | 0.010 / 0.019 | 1.7e-05 (0) | 300 | 5.2 |
| timestral-209m | full | 32768 | 0.914 | 0.870 | 0.870 | +0.050 | +0.050 ± 0.035 | +0.065 | 0.010 / 0.012 | 1.7e-05 (0) | 833 | 12.9 |
| timestral-209m | head | 512 | 0.914 | 0.914 | 0.917 | +0.000 | -0.004 ± 0.000 * | -0.004 | 0.010 / 0.006 | 3.4e-05 (0) | 300 | 2.1 |
| timestral-209m | head | 32768 | 0.914 | 0.914 | 0.914 | +0.000 | +0.000 ± 0.000 | +0.002 | 0.010 / 0.014 | 3.4e-05 (0) | 400 | 3.1 |
| timestral-209m | lora | 512 | 0.914 | 0.914 | 0.913 | +0.000 | +0.001 ± 0.001 | +0.001 | 0.010 / 0.009 | 5.4e-05 (0) | 300 | 7.4 |
| timestral-209m | lora | 32768 | 0.914 | 0.955 | 0.955 | -0.042 | -0.042 ± 0.080 | -0.062 | 0.010 / 0.021 | 0.00086 (2) | 367 | 11.9 |
| moirai2-11m | full | 512 | 0.854 | 0.859 | 0.862 | -0.005 | -0.008 ± 0.001 * | -0.007 | 0.015 / 0.021 | 1.7e-05 (0) | 300 | 1.0 |
| moirai2-11m | full | 32768 | 0.854 | 0.856 | 0.856 | -0.002 | -0.002 ± 0.001 * | +0.004 | 0.015 / 0.012 | 1.7e-05 (0) | 567 | 1.8 |
| moirai2-11m | head | 512 | 0.854 | 0.854 | 0.862 | +0.000 | -0.008 ± 0.001 * | -0.009 | 0.015 / 0.017 | 7.6e-05 (0) | 300 | 0.5 |
| moirai2-11m | head | 32768 | 0.854 | 0.858 | 0.858 | -0.004 | -0.004 ± 0.002 * | -0.005 | 0.015 / 0.014 | 7.6e-05 (0) | 317 | 0.6 |
| moirai2-11m | lora | 512 | 0.854 | 0.857 | 0.857 | -0.003 | -0.003 ± 0.001 * | -0.002 | 0.015 / 0.011 | 5.4e-05 (0) | 400 | 1.5 |
| moirai2-11m | lora | 32768 | 0.854 | 0.883 | 0.883 | -0.032 | -0.032 ± 0.017 | -0.035 | 0.015 / 0.016 | 0.00086 (2) | 550 | 2.7 |
| flowstate-r1.1 | full | 512 | 0.933 | 0.933 | 0.960 | +0.000 | -0.028 ± 0.004 * | -0.044 | 0.014 / 0.023 | 4.7e-06 (0) | 300 | 8.4 |
| flowstate-r1.1 | full | 32768 | 0.933 | 0.859 | 0.859 | +0.083 | +0.083 ± 0.045 | +0.072 | 0.014 / 0.015 | 1.9e-05 (1) | 500 | 15.8 |
| flowstate-r1.1 | head | 512 | 0.933 | 0.933 | 0.940 | +0.000 | -0.008 ± 0.001 * | -0.007 | 0.014 / 0.025 | 0.00012 (0) | 300 | 4.2 |
| flowstate-r1.1 | head | 32768 | 0.933 | 0.933 | 0.926 | +0.000 | +0.008 ± 0.005 | +0.011 | 0.014 / 0.017 | 0.00012 (0) | 683 | 7.7 |
| flowstate-r1.1 | lora | 512 | 0.933 | 0.936 | 0.936 | -0.003 | -0.003 ± 0.001 * | -0.005 | 0.014 / 0.025 | 3.4e-05 (0) | 300 | 7.0 |
| flowstate-r1.1 | lora | 32768 | 0.933 | 0.839 | 0.839 | +0.107 | +0.107 ± 0.011 * | +0.124 | 0.014 / 0.012 | 3.4e-05 (0) | 1317 | 23.6 |
| kairos-23m | full | 512 | 1.024 | 1.006 | 1.002 | +0.018 | +0.021 ± 0.010 * | +0.023 | 0.015 / 0.027 | 4.3e-05 (0) | 417 | 5.6 |
| kairos-23m | full | 32768 | 1.024 | 0.941 | 0.941 | +0.085 | +0.085 ± 0.030 * | +0.090 | 0.015 / 0.015 | 0.00017 (1) | 1083 | 14.1 |
| kairos-23m | head | 512 | 1.024 | 1.024 | 1.022 | +0.000 | +0.002 ± 0.001 | -0.002 | 0.015 / 0.024 | 0.00061 (0) | 300 | 2.4 |
| kairos-23m | head | 32768 | 1.024 | 1.006 | 1.006 | +0.018 | +0.018 ± 0.002 * | +0.017 | 0.015 / 0.028 | 0.00061 (0) | 967 | 7.0 |
| kairos-23m | lora | 512 | 1.024 | 1.012 | 1.012 | +0.012 | +0.012 ± 0.001 * | +0.009 | 0.015 / 0.020 | 9.6e-05 (0) | 350 | 5.1 |
| kairos-23m | lora | 32768 | 1.024 | 0.973 | 0.973 | +0.052 | +0.052 ± 0.029 | +0.067 | 0.015 / 0.011 | 0.00038 (1) | 950 | 14.7 |
| timesfm25-200m | full | 512 | 0.939 | 0.939 | 0.934 | +0.000 | +0.005 ± 0.004 | +0.015 | 0.017 / 0.028 | 8.4e-06 (0) | 300 | 3.5 |
| timesfm25-200m | full | 32768 | 0.939 | 0.868 | 0.868 | +0.079 | +0.079 ± 0.020 * | +0.111 | 0.017 / 0.013 | 8.4e-06 (0) | 550 | 6.0 |
| timesfm25-200m | head | 512 | 0.939 | 0.939 | 0.941 | +0.000 | -0.002 ± 0.000 * | -0.010 | 0.017 / 0.026 | 1.7e-05 (0) | 300 | 1.5 |
| timesfm25-200m | head | 32768 | 0.939 | 0.938 | 0.938 | +0.002 | +0.002 ± 0.001 * | -0.002 | 0.017 / 0.022 | 1.7e-05 (0) | 683 | 3.4 |
| timesfm25-200m | lora | 512 | 0.939 | 0.929 | 0.929 | +0.011 | +0.011 ± 0.002 * | +0.022 | 0.017 / 0.018 | 4.3e-05 (0) | 400 | 3.7 |
| timesfm25-200m | lora | 32768 | 0.939 | 0.891 | 0.891 | +0.054 | +0.054 ± 0.080 | +0.064 | 0.017 / 0.027 | 0.00068 (2) | 417 | 5.3 |
| timesfm3-331m | full | 512 | 1.009 | 1.009 | 1.012 | +0.000 | -0.002 ± 0.001 * | +0.001 | 0.014 / 0.026 | 1.5e-05 (0) | 300 | 8.2 |
| timesfm3-331m | full | 32768 | 1.009 | 0.916 | 0.916 | +0.098 | +0.098 ± 0.043 * | +0.122 | 0.014 / 0.024 | 1.5e-05 (0) | 450 | 13.7 |
| timesfm3-331m | head | 512 | 1.009 | 1.009 | 1.017 | +0.000 | -0.007 ± 0.000 * | -0.007 | 0.014 / 0.022 | 0.00012 (0) | 300 | 3.8 |
| timesfm3-331m | head | 32768 | 1.009 | 1.011 | 1.011 | -0.002 | -0.002 ± 0.001 | -0.001 | 0.014 / 0.024 | 0.00012 (0) | 417 | 5.1 |
| timesfm3-331m | lora | 512 | 1.009 | 1.008 | 1.008 | +0.001 | +0.001 ± 0.001 | +0.001 | 0.014 / 0.013 | 6e-05 (0) | 333 | 7.6 |
| timesfm3-331m | lora | 32768 | 1.009 | 0.952 | 0.952 | +0.059 | +0.059 ± 0.011 * | +0.074 | 0.014 / 0.013 | 6e-05 (0) | 617 | 11.9 |
| tirex2-83m | full | 512 | 0.881 | 0.881 | 0.885 | +0.000 | -0.005 ± 0.005 | -0.004 | 0.017 / 0.015 | 3.4e-05 (0) | 300 | 17.9 |
| tirex2-83m | full | 32768 | 0.881 | 0.865 | 0.865 | +0.018 | +0.018 ± 0.009 | +0.014 | 0.017 / 0.015 | 3.4e-05 (0) | 567 | 35.8 |
| tirex2-83m | head | 512 | 0.881 | 0.879 | 0.879 | +0.003 | +0.003 ± 0.001 * | +0.002 | 0.017 / 0.016 | 7.6e-05 (0) | 317 | 6.0 |
| tirex2-83m | head | 32768 | 0.881 | 0.875 | 0.875 | +0.007 | +0.007 ± 0.002 * | +0.007 | 0.017 / 0.016 | 7.6e-05 (0) | 583 | 10.8 |
| tirex2-83m | lora | 512 | 0.881 | 0.878 | 0.878 | +0.004 | +0.004 ± 0.001 * | +0.004 | 0.017 / 0.012 | 8.5e-05 (0) | 350 | 18.3 |
| tirex2-83m | lora | 32768 | 0.881 | 0.870 | 0.870 | +0.013 | +0.013 ± 0.003 * | +0.011 | 0.017 / 0.016 | 8.5e-05 (0) | 550 | 26.6 |
| nbeats | full | 512 | 4.082 | 1.440 | 1.440 | +1.042 | +1.042 ± 0.012 * | +1.150 | 0.234 / 0.091 | 0.00048 (2) | 600 | 0.6 |
| nbeats | full | 32768 | 4.082 | 1.149 | 1.149 | +1.268 | +1.268 ± 0.004 * | +1.443 | 0.234 / 0.021 | 0.00012 (1) | 1633 | 1.3 |
