## 1a. Edge selection on the 3-point sub-grid, cap 10000

| dataset | subset | method | pairs | bottom (×1/4) | top (×4) |
|---|---|---|---|---|---|
| ecg | all | head | 18 | 50% (9) | 6% (1) |
| ecg | all | lora | 18 | 33% (6) | 33% (6) |
| ecg | all | full | 18 | 39% (7) | 22% (4) |
| ecg | all | all | 54 | 41% (22) | 20% (11) |
| ecg | N-coded (13 models) | head | 13 | 38% (5) | 8% (1) |
| ecg | N-coded (13 models) | lora | 13 | 23% (3) | 46% (6) |
| ecg | N-coded (13 models) | full | 13 | 31% (4) | 31% (4) |
| ecg | N-coded (13 models) | all | 39 | 31% (12) | 28% (11) |
| nar_pos | all | head | 18 | 22% (4) | 17% (3) |
| nar_pos | all | lora | 18 | 11% (2) | 72% (13) |
| nar_pos | all | full | 18 | 6% (1) | 56% (10) |
| nar_pos | all | all | 54 | 13% (7) | 48% (26) |

## 1b. 5-point grid (ecg), cap 10000

| method | pairs | outside {1/4,1,4} | at ×1/16 | at ×16 | val regret of 3-pt: median | max | share > 0.5% |
|---|---|---|---|---|---|---|---|
| head | 18 | 22% | 22% | 0% | 0.00% | 0.11% | 0% |
| lora | 18 | 6% | 0% | 6% | 0.00% | 0.97% | 6% |
| full | 18 | 6% | 6% | 0% | 0.00% | 0.04% | 0% |
| all | 54 | 11% | 9% | 2% | 0.00% | 0.97% | 2% |

## 1a. Edge selection on the 3-point sub-grid, cap 2000

| dataset | subset | method | pairs | bottom (×1/4) | top (×4) |
|---|---|---|---|---|---|
| ecg | all | head | 18 | 50% (9) | 6% (1) |
| ecg | all | lora | 18 | 33% (6) | 33% (6) |
| ecg | all | full | 18 | 39% (7) | 22% (4) |
| ecg | all | all | 54 | 41% (22) | 20% (11) |
| ecg | N-coded (13 models) | head | 13 | 38% (5) | 8% (1) |
| ecg | N-coded (13 models) | lora | 13 | 23% (3) | 46% (6) |
| ecg | N-coded (13 models) | full | 13 | 31% (4) | 31% (4) |
| ecg | N-coded (13 models) | all | 39 | 31% (12) | 28% (11) |
| nar_pos | all | head | 18 | 6% (1) | 22% (4) |
| nar_pos | all | lora | 18 | 11% (2) | 72% (13) |
| nar_pos | all | full | 18 | 6% (1) | 72% (13) |
| nar_pos | all | all | 54 | 7% (4) | 56% (30) |

## 1b. 5-point grid (ecg), cap 2000

| method | pairs | outside {1/4,1,4} | at ×1/16 | at ×16 | val regret of 3-pt: median | max | share > 0.5% |
|---|---|---|---|---|---|---|---|
| head | 18 | 6% | 6% | 0% | 0.00% | 0.06% | 0% |
| lora | 18 | 6% | 0% | 6% | 0.00% | 0.97% | 6% |
| full | 18 | 6% | 6% | 0% | 0.00% | 0.04% | 0% |
| all | 54 | 6% | 4% | 2% | 0.00% | 0.97% | 2% |

## 2. Step cap at the LR selected on the 3-point grid (cap 10000)

| dataset | method | runs | best step median / p90 / max | stop step median / p90 / max | hit 2000 | hit 5000 | hit 10000 |
|---|---|---|---|---|---|---|---|
| ecg | full | 18 | 275 / 868 / 1525 | 425 / 1018 / 1675 | 0% | 0% | 0% |
| ecg | head | 18 | 825 / 1733 / 2975 | 975 / 1883 / 3125 | 11% | 0% | 0% |
| ecg | lora | 18 | 400 / 1048 / 1625 | 550 / 1198 / 1775 | 0% | 0% | 0% |
| nar_pos | full | 18 | 388 / 2168 / 2925 | 538 / 2318 / 3075 | 17% | 0% | 0% |
| nar_pos | head | 18 | 1700 / 3055 / 6050 | 1850 / 3205 / 6200 | 44% | 6% | 0% |
| nar_pos | lora | 18 | 800 / 1228 / 1400 | 950 / 1378 / 1550 | 0% | 0% | 0% |

Gain from raising the cap (same run truncated; positive = the longer cap is better). ecg: validation loss, g = log(L_short / L_long). nar_pos: test MASE / WQL, g = log(err_short / err_long).

| dataset | method | 2000→5000 median | max | 5000→10000 median | max | 2000→10000 median | max | share > 0.5% (2000→10000) |
|---|---|---|---|---|---|---|---|---|
| ecg (val loss) | full | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | 0% |
| ecg (val loss) | head | +0.00% | +0.16% | +0.00% | +0.00% | +0.00% | +0.16% | 0% |
| ecg (val loss) | lora | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | 0% |
| nar_pos (val loss) | full | +0.00% | +1.48% | +0.00% | +0.00% | +0.00% | +1.48% | 11% |
| nar_pos (test MASE) | full | +0.00% | +1.28% | +0.00% | +0.00% | +0.00% | +1.28% | 11% |
| nar_pos (test WQL) | full | +0.00% | +1.08% | +0.00% | +0.00% | +0.00% | +1.08% | 11% |
| nar_pos (val loss) | head | +0.00% | +2.61% | +0.00% | +0.36% | +0.00% | +2.61% | 28% |
| nar_pos (test MASE) | head | +0.00% | +2.42% | +0.00% | +0.37% | +0.00% | +2.42% | 28% |
| nar_pos (test WQL) | head | +0.00% | +2.33% | +0.00% | +0.34% | +0.00% | +2.33% | 28% |
| nar_pos (val loss) | lora | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | 0% |
| nar_pos (test MASE) | lora | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | 0% |
| nar_pos (test WQL) | lora | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | 0% |

## 2. Step cap at the LR selected on the 5-point grid (cap 10000)

| dataset | method | runs | best step median / p90 / max | stop step median / p90 / max | hit 2000 | hit 5000 | hit 10000 |
|---|---|---|---|---|---|---|---|
| ecg | full | 18 | 312 / 1165 / 1525 | 462 / 1315 / 1675 | 0% | 0% | 0% |
| ecg | head | 18 | 1075 / 2990 / 5975 | 1225 / 3140 / 6125 | 28% | 6% | 0% |
| ecg | lora | 18 | 400 / 1048 / 1625 | 550 / 1198 / 1775 | 0% | 0% | 0% |

Gain from raising the cap (same run truncated; positive = the longer cap is better). ecg: validation loss, g = log(L_short / L_long). nar_pos: test MASE / WQL, g = log(err_short / err_long).

| dataset | method | 2000→5000 median | max | 5000→10000 median | max | 2000→10000 median | max | share > 0.5% (2000→10000) |
|---|---|---|---|---|---|---|---|---|
| ecg (val loss) | full | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | 0% |
| ecg (val loss) | head | +0.00% | +1.07% | +0.00% | +0.22% | +0.00% | +1.29% | 11% |
| ecg (val loss) | lora | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | 0% |

## 3. Coverage

Coverage up to the ft_effect step (selected-LR runs). Windows: distinct sampled windows / budget draw. Entities: share of the draw's entities (ecg: MIT-BIH records; nar_pos: series) with ≥ 1 sampled window.

| budget | dataset | method | runs | ft_effect step median | window coverage median (min–max) | entity coverage median (min) | with-replacement expectation at the median step |
|---|---|---|---|---|---|---|---|
| 4096 | ecg | full | 18 | 275 | 88.3% (32.3%–100.0%) | 100% (100%) | 88.3% |
| 4096 | ecg | head | 18 | 825 | 99.8% (54.6%–100.0%) | 100% (100%) | 99.8% |
| 4096 | ecg | lora | 18 | 400 | 95.5% (44.6%–100.0%) | 100% (100%) | 95.6% |
| 4096 | nar_pos | full | 18 | 388 | 95.6% (73.9%–100.0%) | 100% (100%) | 95.2% |
| 4096 | nar_pos | head | 18 | 1700 | 100.0% (99.9%–100.0%) | 100% (100%) | 100.0% |
| 4096 | nar_pos | lora | 18 | 800 | 99.8% (94.8%–100.0%) | 100% (100%) | 99.8% |
| 32768 (Arm B, patience 6, cap 10000 emulated) | ecg | full | 7 | 775 | 53.0% (28.9%–80.9%) | 100% (100%) | 53.1% |
| 32768 (Arm B, patience 6, cap 10000 emulated) | ecg | lora | 7 | 775 | 53.3% (44.2%–68.3%) | 100% (100%) | 53.1% |

Pilot (epoch-shuffled sampler, cap 2000, eval 50 / patience 5), coverage at the ft_effect step = min(1, 32 × best_step / b):

| budget | dataset | method | runs | best step median | coverage median | v5 with-replacement sampler at that step |
|---|---|---|---|---|---|---|
| 512 | ecg | full | 54 | 50 | 100.0% | 95.6% |
| 512 | ecg | head | 54 | 225 | 100.0% | 100.0% |
| 512 | ecg | lora | 54 | 50 | 100.0% | 95.6% |
| 512 | nar_pos | full | 54 | 50 | 100.0% | 95.6% |
| 512 | nar_pos | head | 54 | 650 | 100.0% | 100.0% |
| 512 | nar_pos | lora | 54 | 125 | 100.0% | 100.0% |
| 32768 | ecg | full | 54 | 1150 | 100.0% | 67.5% |
| 32768 | ecg | head | 54 | 1300 | 100.0% | 71.9% |
| 32768 | ecg | lora | 54 | 1250 | 100.0% | 70.5% |
| 32768 | nar_pos | full | 54 | 1750 | 100.0% | 81.9% |
| 32768 | nar_pos | head | 54 | 1900 | 100.0% | 84.4% |
| 32768 | nar_pos | lora | 54 | 1850 | 100.0% | 83.6% |

## 5. Divergences (all Arm A runs)

| arm | dataset | model | method | LR ×| reason |
|---|---|---|---|---|---|
| A | ecg | kairos-23m | full | 16 | non-finite train loss/grad at step 144 |

nar_pos runs where a longer cap's checkpoint is > 0.5% worse on test MASE: 0 of 162

| model | method | LR × | test MASE c2000 | c5000 | c10000 |
|---|---|---|---|---|---|

## Arm C: patience × cap emulation

Arm C: r = L(cap, patience) / L(10000, no early stop) − 1 (validation loss; 0 = no loss from stopping early).

| method | patience | cap | runs | r median | r p90 | r max | cap-hit rate | median stop step |
|---|---|---|---|---|---|---|---|---|
| full | 6 | 2000 | 7 | 0.00% | 0.73% | 1.16% | 0% | 400 |
| full | 6 | 5000 | 7 | 0.00% | 0.73% | 1.16% | 0% | 400 |
| full | 6 | 10000 | 7 | 0.00% | 0.73% | 1.16% | 0% | 400 |
| full | 12 | 2000 | 7 | 0.00% | 0.13% | 0.19% | 0% | 550 |
| full | 12 | 5000 | 7 | 0.00% | 0.13% | 0.19% | 0% | 550 |
| full | 12 | 10000 | 7 | 0.00% | 0.13% | 0.19% | 0% | 550 |
| full | 20 | 2000 | 7 | 0.00% | 0.11% | 0.19% | 29% | 750 |
| full | 20 | 5000 | 7 | 0.00% | 0.08% | 0.19% | 0% | 750 |
| full | 20 | 10000 | 7 | 0.00% | 0.08% | 0.19% | 0% | 750 |
| lora | 6 | 2000 | 7 | 0.03% | 0.99% | 1.92% | 0% | 950 |
| lora | 6 | 5000 | 7 | 0.03% | 0.99% | 1.92% | 0% | 950 |
| lora | 6 | 10000 | 7 | 0.03% | 0.99% | 1.92% | 0% | 950 |
| lora | 12 | 2000 | 7 | 0.00% | 0.85% | 1.57% | 14% | 1125 |
| lora | 12 | 5000 | 7 | 0.00% | 0.44% | 0.54% | 0% | 1125 |
| lora | 12 | 10000 | 7 | 0.00% | 0.44% | 0.54% | 0% | 1125 |
| lora | 20 | 2000 | 7 | 0.00% | 0.63% | 1.57% | 14% | 1375 |
| lora | 20 | 5000 | 7 | 0.00% | 0.22% | 0.54% | 0% | 1375 |
| lora | 20 | 10000 | 7 | 0.00% | 0.22% | 0.54% | 0% | 1375 |

## Arm B: patience × cap emulation

Arm B: r = L(cap, patience) / L(10000, no early stop) − 1 (validation loss; 0 = no loss from stopping early).

| method | patience | cap | runs | r median | r p90 | r max | cap-hit rate | median stop step |
|---|---|---|---|---|---|---|---|---|
| full | 6 | 2000 | 7 | 2.09% | 5.07% | 5.09% | 0% | 925 |
| full | 6 | 5000 | 7 | 2.09% | 5.07% | 5.09% | 0% | 925 |
| full | 6 | 10000 | 7 | 2.09% | 5.07% | 5.09% | 0% | 925 |
| full | 12 | 2000 | 7 | 0.71% | 3.69% | 4.89% | 29% | 1675 |
| full | 12 | 5000 | 7 | 0.71% | 3.31% | 3.93% | 0% | 1675 |
| full | 12 | 10000 | 7 | 0.71% | 3.31% | 3.93% | 0% | 1675 |
| full | 20 | 2000 | 7 | 0.16% | 3.50% | 4.89% | 86% | 2000 |
| full | 20 | 5000 | 7 | 0.11% | 1.66% | 2.01% | 0% | 2425 |
| full | 20 | 10000 | 7 | 0.11% | 1.66% | 2.01% | 0% | 2425 |
| lora | 6 | 2000 | 7 | 1.85% | 5.56% | 7.51% | 0% | 925 |
| lora | 6 | 5000 | 7 | 1.85% | 5.56% | 7.51% | 0% | 925 |
| lora | 6 | 10000 | 7 | 1.85% | 5.56% | 7.51% | 0% | 925 |
| lora | 12 | 2000 | 7 | 1.77% | 4.69% | 5.38% | 14% | 1850 |
| lora | 12 | 5000 | 7 | 1.77% | 3.96% | 4.24% | 0% | 1850 |
| lora | 12 | 10000 | 7 | 1.77% | 3.96% | 4.24% | 0% | 1850 |
| lora | 20 | 2000 | 7 | 0.92% | 3.98% | 5.38% | 86% | 2000 |
| lora | 20 | 5000 | 7 | 0.23% | 1.98% | 2.48% | 0% | 3050 |
| lora | 20 | 10000 | 7 | 0.23% | 1.98% | 2.48% | 0% | 3050 |

