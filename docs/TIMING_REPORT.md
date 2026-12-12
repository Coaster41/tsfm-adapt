# Fine-tuning cost benchmark (markov-2, 2026-12-12)

## Bottom line

- **The main grid fits on 4 GPUs.** Base grid: 6 models × 25 datasets × 4 budgets × 3 methods × 3 HP trials × 3 seeds, 16,200 FT runs.
  - Estimated cost: about 860 GPU-h, or 10.5 days of wall-clock on 4 GPUs (5.3 days on 8).
  - The compute window is 2026-12-14 → 2027-01-08, 25 days. HP 3 × seeds 5 (or HP 5 × seeds 3) takes 17.5 days on 4 GPUs.
  - HP 5 × seeds 5 needs 8 GPUs (14.6 days); on 4 it would take 29 days.
- **Moirai-2 is about 58% of that cost**, even though it is the smallest model (11M).
  - Cause: autoregressive decoding at medium and long horizons. At H=480, batch 32 OOMs for LoRA and full FT, so they micro-batch at 8 and take ~2.5 s/step. Other models take 0.05–0.3 s/step there.
  - Dropping it lets 5 models run with HP 5 × seeds 5 in 1,000 GPU-h (12.3 days on 4 GPUs).
- **Early stopping is quick, so cost barely depends on budget.**
  - Median steps-to-stop is 250–350. The floor is 250: patience 5 × eval every 50. Only 1 of 444 runs hit the 2000-step cap.
  - Median GPU-min per run grows only ~1–2× from budget 64 to 16384, so adding budget levels is cheap. Cost scales with models × HP trials × seeds.

## Per model × method (Phase A + B)

Columns:
- **step:** seconds per optimizer step at batch 32, bf16, compute only. Short / medium / long are (ctx, H) = (512, 48), (2048, 480) and (4096, 720).
  - `*` means batch 32 OOMs. The value is then the largest batch that fit, scaled to 32, which is what the FT loop's micro-batching runs.
  - OOM means even batch 8 failed.
- **max batch (M):** the largest power-of-two batch that fits at the medium setting.
- **peak GB:** peak memory at medium, at batch 32 or the largest batch ≤ 32 that fit.
- **steps@B and GPU-min@B:** Phase B median (max) over the 4 datasets. GPU-min covers the whole FT run: model load, data prep, ZS and FT test passes, training and validation.
- **Blank B cells:** models timed only in Phase A, i.e. the extra sizes.

| model | method | step short | step medium | step long | max batch (M) | peak GB (M, largest ok bs≤32) | trainable | steps@64 | GPU-min@64 | steps@1024 | GPU-min@1024 | steps@16384 | GPU-min@16384 |
|:---------------|:---------|-------------:|:--------------|:------------|----------------:|--------------------------------:|:------------|-----------:|:-------------|-------------:|:---------------|--------------:|:----------------|
| chronos2-120m | full | 0.072 | 0.138 | 0.246 | 128 | 4.9 | 119.48M | 250 | 0.7 (1.0) | 325 | 0.9 (1.3) | 325 | 0.9 (1.4) |
| chronos2-120m | head | 0.031 | 0.047 | 0.084 | 2048 | 0.6 | 3.65M | 250 | 0.5 (0.6) | 275 | 0.5 (0.8) | 350 | 0.6 (0.9) |
| chronos2-120m | lora | 0.123 | 0.159 | 0.291 | 256 | 3.4 | 1.62M | 250 | 0.8 (1.1) | 325 | 1.0 (1.4) | 625 | 1.5 (1.9) |
| chronos2-28m | full | 0.043 | 0.046 | 0.074 | 512 | 1.4 | 27.93M | 250 | 0.5 (0.6) | 350 | 0.7 (0.8) | 575 | 0.8 (1.1) |
| chronos2-28m | head | 0.017 | 0.017 | 0.027 | 4096 | 0.2 | 1.58M | 250 | 0.4 (0.5) | 275 | 0.5 (0.5) | 350 | 0.5 (0.5) |
| chronos2-28m | lora | 0.061 | 0.068 | 0.095 | 512 | 1.1 | 0.54M | 250 | 0.5 (0.7) | 275 | 0.7 (1.1) | 425 | 0.8 (0.9) |
| chronos3-156m | full | 0.264 | 0.289 | 0.512 | 64 | 10.5 | 155.65M | 250 | 2.0 (3.4) | 325 | 2.7 (6.6) | 250 | 2.8 (4.4) |
| chronos3-156m | head | 0.09 | 0.097 | 0.166 | 2048 | 0.9 | 8.69M | 250 | 0.9 (1.2) | 425 | 1.4 (2.5) | 425 | 1.4 (3.8) |
| chronos3-156m | lora | 0.281 | 0.307 | 0.558 | 64 | 7.2 | 1.62M | 250 | 2.1 (3.4) | 275 | 2.5 (5.2) | 350 | 3.1 (4.7) |
| chronos3-25m | full | 0.077 | 0.075 | 0.096 | 256 | 1.9 | 24.74M | | | | | | |
| chronos3-25m | head | 0.033 | 0.037 | 0.048 | 4096 | 0.3 | 3.76M | | | | | | |
| chronos3-25m | lora | 0.093 | 0.089 | 0.112 | 512 | 1.3 | 0.29M | | | | | | |
| chronos3-46m | full | 0.091 | 0.097 | 0.159 | 256 | 3.3 | 46.43M | 250 | 1.0 (1.1) | 350 | 1.3 (1.6) | 425 | 1.4 (1.9) |
| chronos3-46m | head | 0.049 | 0.042 | 0.061 | 4096 | 0.4 | 5.27M | 250 | 0.6 (0.7) | 400 | 0.8 (1.5) | 725 | 1.1 (2.0) |
| chronos3-46m | lora | 0.106 | 0.110 | 0.184 | 256 | 2.3 | 0.54M | 250 | 1.1 (1.2) | 275 | 1.3 (1.6) | 350 | 1.5 (1.9) |
| moirai2-11m | full | 0.035 | 2.50* | OOM | 8 | 18 | 11.39M | 250 | 0.6 (11.2) | 300 | 0.6 (13.3) | 375 | 0.9 (17.5) |
| moirai2-11m | head | 0.015 | 0.912 | 3.399 | 256 | 2.2 | 0.59M | 250 | 0.5 (4.6) | 425 | 0.5 (11.1) | 500 | 0.5 (14.4) |
| moirai2-11m | lora | 0.046 | 2.73* | OOM | 8 | 14.6 | 0.35M | 250 | 0.6 (14.7) | 350 | 0.7 (24.1) | 375 | 0.8 (19.2) |
| moiraix-dec | full | 0.05 | 0.082 | 0.168 | 256 | 2.7 | 34.71M | 250 | 0.6 (0.8) | 300 | 0.6 (0.8) | 450 | 0.9 (1.4) |
| moiraix-dec | head | 0.019 | 0.032 | 0.067 | 2048 | 0.3 | 0.85M | 250 | 0.5 (0.6) | 375 | 0.5 (1.2) | 650 | 0.6 (1.2) |
| moiraix-dec | lora | 0.061 | 0.087 | 0.173 | 256 | 2 | 0.75M | 250 | 0.7 (0.8) | 300 | 0.8 (1.2) | 425 | 0.9 (1.6) |
| timesfm25-200m | full | 0.126 | 1.66* | OOM | 16 | 12.4 | 231.29M | 250 | 1.1 (7.0) | 275 | 1.3 (8.2) | 325 | 1.6 (9.3) |
| timesfm25-200m | head | 0.049 | 0.402 | 1.122 | 512 | 2 | 32.77M | 250 | 0.7 (2.3) | 250 | 0.6 (2.9) | 250 | 0.6 (5.4) |
| timesfm25-200m | lora | 0.113 | 1.78* | 3.89* | 16 | 8.1 | 2.05M | 250 | 0.9 (5.8) | 325 | 1.1 (7.9) | 325 | 1.4 (7.9) |
| timesfm3-331m | full | 0.29 | 1.87* | 3.14* | 32 | 8.2 | 330.71M | 250 | 1.8 (6.0) | 275 | 2.3 (7.1) | 350 | 3.6 (9.1) |
| timesfm3-331m | head | 0.108 | 0.484 | 0.904 | 2048 | 1.5 | 0.74M | 250 | 1.1 (2.6) | 250 | 1.1 (2.6) | 325 | 2.3 (3.8) |
| timesfm3-331m | lora | 0.243 | 1.048 | 2.94* | 32 | 16.7 | 3.28M | 250 | 1.9 (4.9) | 350 | 2.7 (7.5) | 575 | 3.7 (7.6) |
| timestral-123m | full | 0.181 | 0.219 | 0.374 | 128 | 6.4 | 122.61M | | | | | | |
| timestral-123m | head | 0.07 | 0.112 | 0.172 | 1024 | 0.6 | 3.79M | | | | | | |
| timestral-123m | lora | 0.283 | 0.328 | 0.418 | 128 | 4.6 | 2.05M | | | | | | |
| timestral-209m | full | 0.207 | 0.316 | 0.541 | 64 | 9.6 | 209.31M | 250 | 1.3 (1.7) | 275 | 1.4 (2.0) | 425 | 1.9 (3.0) |
| timestral-209m | head | 0.07 | 0.125 | 0.210 | 1024 | 1 | 4.94M | 250 | 0.6 (1.0) | 250 | 0.7 (1.0) | 250 | 0.8 (1.9) |
| timestral-209m | lora | 0.279 | 0.322 | 0.582 | 64 | 6.8 | 2.95M | 250 | 1.6 (1.9) | 300 | 1.9 (2.3) | 500 | 2.9 (3.5) |
| timestral-28m | full | 0.106 | 0.139 | 0.158 | 256 | 2.1 | 27.82M | 250 | 0.8 (1.0) | 275 | 1.0 (1.1) | 600 | 1.5 (1.7) |
| timestral-28m | head | 0.047 | 0.076 | 0.092 | 1024 | 0.2 | 1.88M | 250 | 0.5 (0.7) | 250 | 0.6 (0.7) | 275 | 0.7 (0.8) |
| timestral-28m | lora | 0.156 | 0.184 | 0.202 | 256 | 1.6 | 0.74M | 250 | 0.9 (1.2) | 325 | 1.3 (1.6) | 600 | 1.9 (2.2) |
| timestral-5m | full | 0.077 | 0.105 | 0.116 | 512 | 0.7 | 5.21M | | | | | | |
| timestral-5m | head | 0.037 | 0.062 | 0.078 | 2048 | 0.1 | 0.79M | | | | | | |
| timestral-5m | lora | 0.111 | 0.135 | 0.153 | 1024 | 0.5 | 0.25M | | | | | | |
| tirex2-83m | full | 0.752 | 1.762 | 2.390 | 128 | 4.4 | 82.51M | 250 | 3.7 (7.3) | 300 | 4.3 (10.7) | 450 | 6.6 (22.1) |
| tirex2-83m | head | 0.227 | 0.472 | 0.669 | 4096 | 0.4 | 1.79M | 250 | 1.3 (2.8) | 250 | 1.4 (12.2) | 250 | 1.4 (9.6) |
| tirex2-83m | lora | 0.741 | 1.455 | 2.185 | 256 | 3.7 | 0.70M | 250 | 3.6 (8.4) | 300 | 4.0 (11.7) | 325 | 4.5 (19.7) |
| toto2-22m | full | 0.058 | 0.059 | 0.065 | 512 | 1.3 | 21.92M | 275 | 0.7 (0.7) | 650 | 1.0 (2.0) | 1175 | 1.5 (2.1) |
| toto2-22m | head | 0.032 | 0.031 | 0.032 | 4096 | 0.2 | 1.79M | 250 | 0.5 (0.6) | 675 | 0.7 (1.2) | 775 | 0.9 (1.1) |
| toto2-22m | lora | 0.062 | 0.062 | 0.068 | 1024 | 1.1 | 0.39M | 250 | 0.7 (0.7) | 500 | 0.9 (1.2) | 625 | 1.0 (1.4) |
| toto2-313m | full | 0.235 | 0.264 | 0.369 | 128 | 8.6 | 312.68M | | | | | | |
| toto2-313m | head | 0.106 | 0.111 | 0.123 | 4096 | 1.4 | 5.67M | | | | | | |
| toto2-313m | lora | 0.223 | 0.235 | 0.353 | 128 | 6 | 3.15M | | | | | | |
| toto2-4m | full | 0.04 | 0.040 | 0.042 | 2048 | 0.5 | 4.14M | | | | | | |
| toto2-4m | head | 0.026 | 0.026 | 0.025 | 4096 | 0.1 | 0.63M | | | | | | |
| toto2-4m | lora | 0.039 | 0.044 | 0.041 | 2048 | 0.5 | 0.13M | | | | | | |


Reading the table:

- **Phase B datasets 1, 3 and 4 have short horizons** (m4_hourly H=48, hospital H=12, us_births H=30). The medians, taken over all 4 datasets, are ≤ 3.7 GPU-min per run for every model except TiRex-2 (3.6–6.6).
- **ett1/15T (H=480) holds the maxima.** Moirai-2 takes 11–24 GPU-min per run, TiRex-2 7–22 and TimesFM-2.5/3 6–9.
- **AutoARIMA (CPU, 1 core per window)** takes the following time to fit and predict one window:

  | dataset | season | context | seconds per window |
  |---|---|---|---|
  | hospital | 12 | 64 | 0.6 |
  | us_births/D | 7 | 1024 | 2.0 |
  | m4_hourly | 24 | 512 | 36 |

  On ett1/15T (season 96, ctx 2048), 64 windows did not finish in 4.8 h on 8 cores, i.e. more than ~36 core-min per window. An AutoARIMA reference at GIFT-Eval's ~1000 test windows is infeasible for 15-min and 10-min data without capping the seasonal period or the windows.
- **N-BEATS** takes 0.1–0.7 GPU-min per run.

## Phase C: grid cost scenarios

`python scripts/estimate_grid_cost.py --out results/timing/summary/grid_cost.md`. The scenarios are defined in `configs/grid_scenarios.yaml`; the model is documented in the script's docstring.

**Assumptions:**
- Datasets are 60% short (512/48), 25% medium (2048/480) and 15% long (4096/720).
- Each run uses 512 val windows per pass and 1000 test windows.
- Packing efficiency is 85%, with one run per GPU at a time.
- The calibration factor (1.10) comes from re-predicting all 432 Phase B foundation-model runs.

Compute window 2026-12-14 → 2027-01-08: 25 days (2,400 GPU-h on 4 GPUs, 4,800 on 8; packing 85%).

Backtest on 432 Phase B runs: measured / predicted GPU time = 1.10 (per dataset: ett1/15T 1.19, hospital 0.9, m4_hourly 1.08, us_births/D 1.05); all costs below are multiplied by it.

| scenario | runs | GPU-h | wall 4 GPUs (days) | wall 8 GPUs (days) | fits on 4? | top cost cells (share) |
|---|---|---|---|---|---|---|
| 6m_hp3_seed3 | 16,200 | 858 | 10.5 | 5.3 | yes | moirai2-11m/lora 22%, moirai2-11m/full 21%, moirai2-11m/head 15% |
| 6m_hp3_seed5 | 27,000 | 1,430 | 17.5 | 8.8 | yes | moirai2-11m/lora 22%, moirai2-11m/full 21%, moirai2-11m/head 15% |
| 6m_hp5_seed3 | 27,000 | 1,430 | 17.5 | 8.8 | yes | moirai2-11m/lora 22%, moirai2-11m/full 21%, moirai2-11m/head 15% |
| 6m_hp5_seed5 | 45,000 | 2,383 | 29.2 | 14.6 | NO | moirai2-11m/lora 22%, moirai2-11m/full 21%, moirai2-11m/head 15% |
| 6m_hp3_seed3_shortonly | 16,200 | 178 | 2.2 | 1.1 | yes | timestral-28m/lora 10%, chronos3-46m/lora 9%, chronos3-46m/full 9% |
| 6m_hp3_seed3_nofull | 10,800 | 531 | 6.5 | 3.3 | yes | moirai2-11m/lora 36%, moirai2-11m/head 24%, timesfm25-200m/lora 16% |
| 5m_nomoirai_hp3_seed5 | 22,500 | 602 | 7.4 | 3.7 | yes | timesfm25-200m/lora 24%, timesfm25-200m/full 24%, timesfm25-200m/head 9% |
| 5m_nomoirai_hp5_seed5 | 37,500 | 1,004 | 12.3 | 6.2 | yes | timesfm25-200m/lora 24%, timesfm25-200m/full 24%, timesfm25-200m/head 9% |
| 8m_hp3_seed3 | 21,600 | 1,367 | 16.8 | 8.4 | yes | moirai2-11m/lora 14%, moirai2-11m/full 13%, tirex2-83m/full 9% |

Per-(model, method) GPU-h in `6m_hp3_seed3`:

| model | head | lora | full |
|---|---|---|---|
| chronos2-120m | 6 | 17 | 13 |
| chronos3-46m | 12 | 18 | 17 |
| moirai2-11m | 125 | 190 | 181 |
| timesfm25-200m | 34 | 87 | 86 |
| timestral-28m | 7 | 19 | 14 |
| toto2-22m | 8 | 10 | 15 |

**Accuracy and caveats:**
- **Backtest error.** Per dataset, measured/predicted is 0.90–1.19. Per (dataset, model) cell it ranges from ~0.6 to ~2.3; the error comes mostly from variance in steps-to-stop, which is fitted with datasets pooled. Treat scenario totals as ±25%.
- **The long setting is extrapolated for the most expensive cells.**
  - Moirai-2 LoRA/full and TimesFM-2.5 full OOM even at batch 8 at (4096, 720), so their long step time is medium × L-ratio. The true cost is probably higher, because AR decode cost grows with H. With Moirai-2 in the grid, budget for the upper end of the range.
  - The model interpolates in L = ctx + H. AR decoders' cost really depends on H. This only matters for (ctx, H) pairs Phase A did not measure: the scenario mix uses exactly the measured pairs, but the Moirai-2/us_births backtest cell (H=30, L=1054) is over-predicted ~6×.
- **Multiple runs per GPU were not measured.** Short-setting steps of 15–100 ms are launch-bound, so packing 2–3 small-model runs per GPU will likely raise throughput. Measure it before relying on it (`sharing_speedup` in the scenario file).
- **No tuning budget is included.** HP trials are counted as full FT runs with the same early stopping.

## Takeaways

1. **The long-horizon AR decoders drive cost, not parameter count.**
   - Moirai-2 (11M) and TimesFM-2.5 (200M) roll their decoder out over H. Training through that rollout at H ≥ 480 costs 8–70× their short-horizon step (Moirai-2 head 0.015 → 0.91 s, full 0.035 → 2.5 s), and LoRA/full OOM at batch 32.
   - Chronos-2/3, Timestral, Toto-2 and MoiraiX decode a long horizon in one or a few passes; their step time grows only 1–3× from short to long.
   - TiRex-2 is uniformly slow, 0.75 s/step even at short: its sLSTM runs as a Python loop.
2. **Under this protocol a run costs about the same at every budget.**
   - Early stopping fires at 250–450 steps, and validation is 20–40% of a short run.
   - The main levers are therefore models × HP trials × seeds and the eval cadence (`eval_every` × patience sets the 250-step floor). Budget levels are not.
3. **LoRA saves memory but not time.**
   - At the short setting, a LoRA step is 0.84–1.7× a full-FT step: faster only for TimesFM-2.5/3 (0.84–0.89×), about equal for Toto-2 and TiRex-2, and slower for the rest (Chronos-2-120m: 0.123 vs 0.072 s at short; Timestral-28m 0.156 vs 0.106). Only the trainable parameters shrink, not the forward/backward.
   - Peak memory usually drops by ~25–35% (Chronos-3-156m 10.5 → 7.2 GB at medium).
4. **At budget 64, fine-tuning almost never moves off zero-shot.**
   - 87–92% of runs keep the step-0 weights: the best val loss is at step 0, and early stopping restores it.
   - At budget 16384, LoRA/full improve test MASE in 54–58% of runs and worsen it in ~20%.
   - This is one LR per method, so it is a sanity signal, not a result. HP trials will matter, and small budgets may need a smaller LR or fewer eval steps rather than the same procedure.
5. **Overhead outside the step loop is real but controllable.**
   - Phase B's CPU-side work slowed down on workers sharing cores with other jobs: DataLoader startup, the CPU parts of validation and the test pass.
   - In the main grid, give each job its own cores, or use `num_workers=0`. The windows are tiny and already in memory.

## Recommendations for round 3

- **Models.** Pick one of two options:
  - **Recommended:** keep the six (Moirai-2, Chronos-2-120m, Chronos-3-46m, TimesFM-2.5, Toto-2-22m, Timestral-28m) only if Moirai-2 at medium/long horizons is essential. If it is, run it at HP 3 × seeds 3 (≈860 GPU-h total, 10.5 days on 4 GPUs).
  - **Otherwise:** drop Moirai-2 and run 5 models at HP 5 × seeds 5 (≈1,000 GPU-h, 12.3 days on 4 GPUs).

  Adding TiRex-2 and TimesFM-3 (8 models, HP 3 × seeds 3) costs ≈1,370 GPU-h, 16.8 days on 4 GPUs. That fits, but with little slack.
- **Budgets.** Four levels (64, 512, 4096, 16384) cost little more than three, so prefer more levels over more seeds if the budget curve matters to the paper.
- **HP trials and seeds.** 3 × 5 or 5 × 3 (≈1,430 GPU-h with six models) fits on 4 GPUs with ~7 days of slack. 5 × 5 with six models needs 8 GPUs.
- **Before launching:**
  1. Measure 2–3 runs per GPU for the small models; it likely cuts wall-clock substantially.
  2. Decide whether the LR is part of the HP trials. One LR per method left most budget-64 runs at the ZS weights.
  3. Cap AutoARIMA's windows, or its season, for sub-hourly data.
- **Start date.** Starting on 2026-12-14 leaves 25 days. Every scenario above except 6m HP 5 × seeds 5 finishes on 4 GPUs before 2027-01-08 with at least a week of slack for reruns.


## What was measured, and how

**Hardware and software.** markov-2, RTX A5000 24 GB. Four GPUs were used, because the other four held your c2-repro jobs and `datalab.p` would have preempted them. Driver 595.112, CUDA 13.2, torch 2.15.0+cu132, py3.12. Everything runs in bf16 autocast. Library-native Triton kernels are on (Chronos-3); no `torch.compile`.

**Phase A (microbenchmarks; `configs/timing_micro.yaml`).** Covers 17 checkpoints × {head, LoRA r=8, full} × 3 settings drawn from real datasets:

| setting | dataset | context | horizon |
|---|---|---|---|
| short | m4_hourly | 512 | 48 |
| medium | electricity/H, medium term | 2048 | 480 |
| long | ett1/15T, long term | 4096 | 720 |

For each cell:
- **Step time:** median of 50 synchronized fwd+bwd+clip+AdamW steps after 10 warmup, on a GPU-resident real batch (compute only), at batch 8/32/128 in bf16, plus fp32 at batch 32. Steps slower than 1.2 s were timed ≥10 times.
- **Peak memory**, the largest power-of-two batch that fits, and ZS inference time per window.

**Phase B (FT to early stop; `configs/timing_ft.yaml`).**
- **Datasets:** 4 of them, chosen to span frequency, series length and horizon:
  - m4_hourly: H, 414 × ~750 points, H=48, ctx 512
  - ett1/15T medium: 15-min, 7 × 69,680, H=480, ctx 2048
  - hospital: M, 767 × 84, H=12, ctx 64
  - us_births/D: D, 1 × 7,305, H=30, ctx 1024
- **Budgets:** 64, 1024 and 16384 training windows (stride-1 pool, capped at pool size).
- **Models:** 12 checkpoints + N-BEATS, × 3 methods.
- **Procedure, identical for every model and method:**
  - AdamW, batch 32, max 2000 steps.
  - Validation loss on ≤512 val windows at step 0 and every 50 steps; patience 5; best weights restored.
  - One LR per method: head 1e-3, LoRA 3e-4, full 3e-5. Exceptions: Toto-2 (u-μP) uses head 3e-3 / full 3e-4, and Chronos-3 uses head 1e-4.
- **Recorded:** wall-clock split into compute, data wait, validation and other, plus ZS→FT test MASE/WQL/PCE on ≤1024 test windows (sanity check only).
- **Order:** tasks ran dataset-major, so a short night would cut datasets, not models.

**AutoARIMA** (statsforecast, CPU, 8 processes) on 64 test windows per dataset.

**Timing hygiene.**
- **GPU sharing:** every row carries the GPU uuid, versions, worker count, and the other processes seen on that GPU before and after. No row saw another process on its GPU.
- **CPU contention (the one contamination found).** Slurm gives each job 6 hyperthreads, and the cores were shared with other jobs: your c2-repro dataloaders and my AutoARIMA job. On 3 of the 4 Phase B workers, the CPU-side parts got slower:
  - DataLoader worker startup added ~12 s per run, against ~0.1 s on the uncontended worker.
  - Validation passes took ~2.3 s against 0.8 s.

  Synchronized compute per step was unaffected: within ±5% across workers for the same model and method, and within ~10% of Phase A. The cost model therefore takes step and inference times from clean measurements and treats the overhead as an explicit per-run constant.
