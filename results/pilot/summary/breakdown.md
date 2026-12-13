### Median ft_effect gain (MASE) and share of cells positive above noise, by method x budget

| dataset | method | budget | n | median g_ft | positive above noise | median seed sd |
|---|---|---|---|---|---|---|
| dysts | full | 512 | 18 | +0.052 | 100% | 0.0015 |
| dysts | full | 32768 | 18 | +0.259 | 100% | 0.0186 |
| dysts | head | 512 | 18 | +0.009 | 94% | 0.0003 |
| dysts | head | 32768 | 18 | +0.044 | 100% | 0.0031 |
| dysts | lora | 512 | 18 | +0.059 | 100% | 0.0021 |
| dysts | lora | 32768 | 18 | +0.247 | 100% | 0.0203 |
| ecg | full | 512 | 18 | +0.048 | 100% | 0.0008 |
| ecg | full | 32768 | 18 | +0.141 | 100% | 0.0047 |
| ecg | head | 512 | 18 | +0.010 | 89% | 0.0003 |
| ecg | head | 32768 | 18 | +0.028 | 100% | 0.0013 |
| ecg | lora | 512 | 18 | +0.047 | 100% | 0.0008 |
| ecg | lora | 32768 | 18 | +0.142 | 100% | 0.0083 |
| electricity/H | full | 512 | 18 | +0.016 | 61% | 0.0034 |
| electricity/H | full | 32768 | 18 | +0.080 | 44% | 0.0285 |
| electricity/H | head | 512 | 18 | -0.002 | 22% | 0.0007 |
| electricity/H | head | 32768 | 18 | +0.002 | 33% | 0.0022 |
| electricity/H | lora | 512 | 18 | +0.005 | 67% | 0.0009 |
| electricity/H | lora | 32768 | 18 | +0.057 | 72% | 0.0182 |
| nar_pos | full | 512 | 18 | +0.162 | 100% | 0.0035 |
| nar_pos | full | 32768 | 18 | +0.328 | 100% | 0.0064 |
| nar_pos | head | 512 | 18 | +0.032 | 100% | 0.0011 |
| nar_pos | head | 32768 | 18 | +0.096 | 100% | 0.0031 |
| nar_pos | lora | 512 | 18 | +0.165 | 100% | 0.0030 |
| nar_pos | lora | 32768 | 18 | +0.322 | 100% | 0.0053 |

### Selected LR position in the 3-point grid (0 = lowest, 2 = highest), foundation models

| method | budget | n | idx 0 | idx 1 | idx 2 |
|---|---|---|---|---|---|
| full | 512 | 72 | 54% | 24% | 22% |
| full | 32768 | 72 | 21% | 32% | 47% |
| head | 512 | 72 | 76% | 22% | 1% |
| head | 32768 | 72 | 28% | 33% | 39% |
| lora | 512 | 72 | 47% | 25% | 28% |
| lora | 32768 | 72 | 11% | 21% | 68% |

### Share of selected-LR runs that reached the 2000-step cap (no early stop)

| dataset | budget 512 | budget 32768 |
|---|---|---|
| nar_pos | 6% | 66% |
| dysts | 4% | 40% |
| ecg | 0% | 28% |
| electricity/H | 0% | 2% |

### References: zero-shot / best FT foundation model vs N-BEATS (from scratch) and capped AutoARIMA (test MASE)

| dataset | median FM ZS | best FM ZS | median FM ft 512 | best FM ft 512 | median FM ft 32768 | best FM ft 32768 | N-BEATS 512 | N-BEATS 32768 | AutoARIMA |
|---|---|---|---|---|---|---|---|---|---|
| nar_pos | 0.483 | 0.414 | 0.425 | 0.379 | 0.354 | 0.334 | 0.554 | 0.391 | 0.670 |
| dysts | 2.359 | 1.992 | 2.258 | 1.783 | 1.942 | 1.167 | 3.180 | 2.574 | 3.057 |
| ecg | 1.609 | 1.410 | 1.547 | 1.338 | 1.435 | 1.230 | 2.549 | 1.864 | 1.918 |
| electricity/H | 1.004 | 0.854 | 0.977 | 0.857 | 0.943 | 0.839 | 1.440 | 1.149 | 1.134 |

### Negative control: per-model median ft_effect / deployed gain (MASE)

| model | median g_ft | median g_dep | max g_ft | cells deployed = ZS |
|---|---|---|---|---|
| chronos2-28m | +0.017 | +0.003 | +0.060 | 56% |
| chronos2-120m | -0.000 | +0.000 | +0.004 | 89% |
| chronos3-25m | +0.059 | +0.059 | +0.091 | 0% |
| chronos3-46m | +0.007 | +0.007 | +0.051 | 0% |
| chronos3-156m | +0.014 | +0.004 | +0.084 | 11% |
| toto2-4m | +0.037 | +0.037 | +0.167 | 0% |
| toto2-22m | +0.035 | +0.035 | +0.168 | 6% |
| toto2-313m | +0.010 | +0.006 | +0.103 | 33% |
| timestral-5m | +0.031 | +0.008 | +0.097 | 39% |
| timestral-28m | +0.021 | +0.000 | +0.070 | 67% |
| timestral-123m | +0.014 | +0.000 | +0.067 | 67% |
| timestral-209m | -0.001 | +0.000 | +0.050 | 67% |
| moirai2-11m | -0.006 | -0.004 | -0.002 | 22% |
| flowstate-r1.1 | +0.002 | +0.000 | +0.107 | 50% |
| kairos-23m | +0.020 | +0.018 | +0.085 | 22% |
| timesfm25-200m | +0.008 | +0.007 | +0.079 | 33% |
| timesfm3-331m | -0.001 | +0.000 | +0.098 | 39% |
| tirex2-83m | +0.006 | +0.006 | +0.018 | 17% |

### Positive-control diagnostic (nar_pos, 32768, seed 0): 10000-step cap, patience 20, LR = grid top x {1, 4}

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
