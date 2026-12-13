# A5: evaluation cadence

`configs/r3_cadence.yaml`, job 43523: 48 paired runs (4 datasets × 4 models × 3 methods), budget 4096, grid-centre LR (/100 rule), seed 0. e50p5 = eval every 50, patience 5 (minimum run 300 steps); e25p6 = every 25, patience 6 (minimum 175). Δ = e25p6 minus e50p5; negative = e25p6 better.

## Medians

- GPU time ratio e25p6/e50p5: 0.77 (by method: full 0.75, head 0.76, lora 0.78)
- Steps ratio: 0.75; val-time share e50p5 3%, e25p6 6%
- Δ best val loss: median +0.00%, IQR [-0.23%, +0.00%]
- Δ deployed test MASE (in units of ZS MASE): median +0.00%, IQR [+0.00%, +0.12%]; e25p6 better in 9/48, worse in 15
- Δ deployed WQL: median +0.00%
- Steps: median 500 (e50p5) vs 400 (e25p6); stopped at the minimum length 21% vs 17%; deployed = ZS 19% vs 15%

**Reading:** e25p6 stops about a quarter earlier at no median cost in val loss or deployed test quality (per-run Δ MASE IQR within ±0.25% of ZS MASE, far below the 1–10% seed-to-seed spread seen in C5; worse in 15/48 runs, better in 9). Recommendation for the main grid: every 25 / patience 6. The pilot keeps 50/5 so that it matches the costed protocol.

## Per run

|                                          |   steps e50p5 |   steps e25p6 |   best step e50p5 |   best step e25p6 |   GPU-s ratio | Δ val loss   | Δ deployed MASE (/ZS)   | Δ deployed WQL   |
|:-----------------------------------------|--------------:|--------------:|------------------:|------------------:|--------------:|:-------------|:------------------------|:-----------------|
| ('ett1/15T', 'chronos2-28m', 'full')     |           350 |           250 |               100 |               100 |          0.74 | -0.02%       | +0.12%                  | +0.12%           |
| ('ett1/15T', 'chronos2-28m', 'head')     |          1050 |           575 |               800 |               425 |          0.57 | +0.31%       | +0.42%                  | +0.39%           |
| ('ett1/15T', 'chronos2-28m', 'lora')     |           650 |           550 |               400 |               400 |          0.87 | +0.07%       | +0.23%                  | +0.32%           |
| ('ett1/15T', 'moirai2-11m', 'full')      |           300 |           175 |                50 |                25 |          0.94 | -1.95%       | +0.12%                  | +1.08%           |
| ('ett1/15T', 'moirai2-11m', 'head')      |          1150 |           425 |               900 |               275 |          0.67 | +2.36%       | -0.08%                  | +1.99%           |
| ('ett1/15T', 'moirai2-11m', 'lora')      |           600 |           425 |               350 |               275 |          1.11 | -0.22%       | -0.33%                  | -1.21%           |
| ('ett1/15T', 'timestral-28m', 'full')    |           500 |           375 |               250 |               225 |          0.77 | -0.26%       | -2.23%                  | -1.83%           |
| ('ett1/15T', 'timestral-28m', 'head')    |           800 |           475 |               550 |               325 |          0.56 | +0.02%       | +0.15%                  | -0.07%           |
| ('ett1/15T', 'timestral-28m', 'lora')    |           350 |           525 |               100 |               375 |          1.67 | -0.97%       | +1.91%                  | +2.69%           |
| ('ett1/15T', 'toto2-22m', 'full')        |           600 |           500 |               350 |               350 |          0.82 | +0.00%       | +0.00%                  | +0.00%           |
| ('ett1/15T', 'toto2-22m', 'head')        |           550 |           425 |               300 |               275 |          0.8  | -0.01%       | +0.15%                  | +0.51%           |
| ('ett1/15T', 'toto2-22m', 'lora')        |           600 |           500 |               350 |               350 |          0.79 | +0.00%       | +0.00%                  | +0.00%           |
| ('hospital', 'chronos2-28m', 'full')     |           300 |           175 |                50 |                25 |          0.57 | -1.42%       | +0.00%                  | +0.00%           |
| ('hospital', 'chronos2-28m', 'head')     |           550 |           450 |               300 |               300 |          0.89 | +0.00%       | +0.00%                  | +0.00%           |
| ('hospital', 'chronos2-28m', 'lora')     |           300 |           175 |                50 |                25 |          0.57 | -1.24%       | +0.00%                  | +0.00%           |
| ('hospital', 'moirai2-11m', 'full')      |           300 |           200 |                50 |                50 |          0.64 | +0.00%       | +0.00%                  | +0.00%           |
| ('hospital', 'moirai2-11m', 'head')      |           450 |           350 |               200 |               200 |          0.81 | +0.00%       | +0.00%                  | +0.00%           |
| ('hospital', 'moirai2-11m', 'lora')      |           400 |           225 |               150 |                75 |          0.58 | -0.03%       | +0.16%                  | +1.43%           |
| ('hospital', 'timestral-28m', 'full')    |           300 |           175 |                50 |                25 |          0.65 | -2.07%       | +0.00%                  | +0.00%           |
| ('hospital', 'timestral-28m', 'head')    |           350 |           175 |               100 |                25 |          0.5  | -1.08%       | +0.12%                  | -0.34%           |
| ('hospital', 'timestral-28m', 'lora')    |           300 |           175 |                50 |                25 |          0.66 | -1.38%       | -0.09%                  | -1.06%           |
| ('hospital', 'toto2-22m', 'full')        |           300 |           175 |                50 |                25 |          0.64 | -0.03%       | -0.13%                  | -0.06%           |
| ('hospital', 'toto2-22m', 'head')        |           400 |           300 |               150 |               150 |          0.78 | +0.00%       | +0.00%                  | +0.00%           |
| ('hospital', 'toto2-22m', 'lora')        |           300 |           175 |                50 |                25 |          0.63 | -0.15%       | -0.26%                  | +0.05%           |
| ('m4_hourly', 'chronos2-28m', 'full')    |           450 |           350 |               200 |               200 |          0.74 | +0.00%       | +0.00%                  | +0.00%           |
| ('m4_hourly', 'chronos2-28m', 'head')    |           500 |           400 |               250 |               250 |          0.82 | +0.00%       | +0.00%                  | +0.00%           |
| ('m4_hourly', 'chronos2-28m', 'lora')    |           500 |           375 |               250 |               225 |          0.78 | -0.48%       | +0.91%                  | +8.04%           |
| ('m4_hourly', 'moirai2-11m', 'full')     |           450 |           350 |               200 |               200 |          0.81 | +0.00%       | +0.00%                  | +0.00%           |
| ('m4_hourly', 'moirai2-11m', 'head')     |           350 |           250 |               100 |               100 |          0.73 | +0.00%       | +0.00%                  | +0.00%           |
| ('m4_hourly', 'moirai2-11m', 'lora')     |           300 |           200 |                50 |                50 |          0.69 | +0.00%       | +0.00%                  | +0.00%           |
| ('m4_hourly', 'timestral-28m', 'full')   |           300 |           200 |                50 |                50 |          0.69 | +0.00%       | +0.00%                  | +0.00%           |
| ('m4_hourly', 'timestral-28m', 'head')   |           700 |           275 |               450 |               125 |          0.42 | +0.01%       | +0.00%                  | +0.00%           |
| ('m4_hourly', 'timestral-28m', 'lora')   |           600 |           425 |               350 |               275 |          0.73 | -0.30%       | -0.49%                  | -6.52%           |
| ('m4_hourly', 'toto2-22m', 'full')       |           900 |           375 |               650 |               225 |          0.44 | +0.07%       | +2.06%                  | +6.24%           |
| ('m4_hourly', 'toto2-22m', 'head')       |           500 |           400 |               250 |               250 |          0.86 | +0.00%       | +0.00%                  | +0.00%           |
| ('m4_hourly', 'toto2-22m', 'lora')       |           450 |           350 |               200 |               200 |          0.81 | +0.00%       | +0.00%                  | +0.00%           |
| ('us_births/D', 'chronos2-28m', 'full')  |           650 |           550 |               400 |               400 |          0.85 | +0.00%       | +0.00%                  | +0.00%           |
| ('us_births/D', 'chronos2-28m', 'head')  |           500 |           400 |               250 |               250 |          0.82 | +0.00%       | +0.00%                  | +0.00%           |
| ('us_births/D', 'chronos2-28m', 'lora')  |           750 |           675 |               500 |               525 |          0.98 | -0.98%       | +0.03%                  | +0.32%           |
| ('us_births/D', 'moirai2-11m', 'full')   |           600 |           500 |               350 |               350 |          0.76 | +0.00%       | +0.00%                  | +0.00%           |
| ('us_births/D', 'moirai2-11m', 'head')   |          1900 |           675 |              1650 |               525 |          0.37 | +5.09%       | +0.61%                  | +1.19%           |
| ('us_births/D', 'moirai2-11m', 'lora')   |           550 |           725 |               300 |               575 |          1.33 | -2.26%       | -2.39%                  | -2.86%           |
| ('us_births/D', 'timestral-28m', 'full') |           500 |           400 |               250 |               250 |          0.81 | +0.00%       | +0.00%                  | +0.00%           |
| ('us_births/D', 'timestral-28m', 'head') |           500 |           475 |               250 |               325 |          1    | -0.18%       | -2.09%                  | -0.96%           |
| ('us_births/D', 'timestral-28m', 'lora') |           850 |           525 |               600 |               375 |          0.56 | +1.91%       | +1.26%                  | +1.78%           |
| ('us_births/D', 'toto2-22m', 'full')     |          1250 |          1150 |              1000 |              1000 |          0.93 | +0.00%       | +0.00%                  | +0.00%           |
| ('us_births/D', 'toto2-22m', 'head')     |           700 |           525 |               450 |               375 |          0.75 | -0.05%       | +0.39%                  | +0.03%           |
| ('us_births/D', 'toto2-22m', 'lora')     |           650 |           550 |               400 |               400 |          0.94 | +0.00%       | +0.00%                  | +0.00%           |
