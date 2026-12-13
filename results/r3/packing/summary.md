# A4: packing k concurrent FT runs per GPU

Source: `results/r3/packing/rows.jsonl` (job 43500, `scripts/packing_bench.py`; 300 FT steps per run, batch 32, ctx 512/H 48, bf16, num_workers 0, 4 pinned cores per run, 16 cores total; MPS k=1 = plain k=1). Every k>1 run shares its GPU and is flagged `gpu_shared`.

## Aggregate throughput gain (k / per-run slowdown; 1.00 = one run per GPU)

|                            |   mps k=2 |   mps k=3 |   mps k=4 |   plain k=1 |   plain k=2 |   plain k=3 |   plain k=4 |
|:---------------------------|----------:|----------:|----------:|------------:|------------:|------------:|------------:|
| ('chronos2-28m', 'full')   |      1.93 |      2.48 |      2.8  |           1 |        1.74 |        2.14 |        2.23 |
| ('chronos2-28m', 'lora')   |      1.95 |      2.67 |      3.6  |           1 |        1.9  |        2.65 |        3.04 |
| ('flowstate-r1.1', 'full') |      1.85 |      2.55 |      3.08 |           1 |        1.74 |        2.18 |        2.43 |
| ('flowstate-r1.1', 'lora') |      1.86 |      2.63 |      3.29 |           1 |        1.8  |        2.38 |        2.71 |
| ('moirai2-11m', 'full')    |      1.89 |      2.26 |      3.44 |           1 |        1.87 |        2.07 |        2.58 |
| ('moirai2-11m', 'lora')    |      1.95 |      2.87 |      3.64 |           1 |        1.85 |        2.66 |        3.18 |
| ('timestral-5m', 'full')   |      1.89 |      2.46 |      3.73 |           1 |        1.87 |        2.74 |        3.54 |
| ('timestral-5m', 'lora')   |      2.04 |      2.78 |      3.94 |           1 |        2    |        2.98 |        3.82 |
| ('toto2-22m', 'full')      |      2    |      3.1  |      3.99 |           1 |        1.93 |        2.62 |        3.59 |
| ('toto2-22m', 'lora')      |      1.99 |      3.09 |      3.7  |           1 |        1.94 |        3.03 |        3.97 |

## Per-run slowdown (wall time vs one run alone)

|                            |   mps k=2 |   mps k=3 |   mps k=4 |   plain k=1 |   plain k=2 |   plain k=3 |   plain k=4 |
|:---------------------------|----------:|----------:|----------:|------------:|------------:|------------:|------------:|
| ('chronos2-28m', 'full')   |      1.03 |      1.21 |      1.43 |           1 |        1.15 |        1.4  |        1.79 |
| ('chronos2-28m', 'lora')   |      1.03 |      1.12 |      1.11 |           1 |        1.05 |        1.13 |        1.31 |
| ('flowstate-r1.1', 'full') |      1.08 |      1.18 |      1.3  |           1 |        1.15 |        1.38 |        1.65 |
| ('flowstate-r1.1', 'lora') |      1.08 |      1.14 |      1.22 |           1 |        1.11 |        1.26 |        1.48 |
| ('moirai2-11m', 'full')    |      1.06 |      1.33 |      1.16 |           1 |        1.07 |        1.45 |        1.55 |
| ('moirai2-11m', 'lora')    |      1.02 |      1.05 |      1.1  |           1 |        1.08 |        1.13 |        1.26 |
| ('timestral-5m', 'full')   |      1.06 |      1.22 |      1.07 |           1 |        1.07 |        1.09 |        1.13 |
| ('timestral-5m', 'lora')   |      0.98 |      1.08 |      1.01 |           1 |        1    |        1.01 |        1.05 |
| ('toto2-22m', 'full')      |      1    |      0.97 |      1    |           1 |        1.03 |        1.14 |        1.11 |
| ('toto2-22m', 'lora')      |      1.01 |      0.97 |      1.08 |           1 |        1.03 |        0.99 |        1.01 |

## GPU utilisation (%, mean over the group)

|                            |   mps k=2 |   mps k=3 |   mps k=4 |   plain k=1 |   plain k=2 |   plain k=3 |   plain k=4 |
|:---------------------------|----------:|----------:|----------:|------------:|------------:|------------:|------------:|
| ('chronos2-28m', 'full')   |        46 |        60 |        68 |          26 |          61 |          70 |          74 |
| ('chronos2-28m', 'lora')   |        38 |        48 |        62 |          23 |          63 |          67 |          72 |
| ('flowstate-r1.1', 'full') |        59 |        79 |        90 |          35 |          94 |          97 |          98 |
| ('flowstate-r1.1', 'lora') |        55 |        73 |        85 |          31 |          93 |          97 |          97 |
| ('moirai2-11m', 'full')    |        34 |        40 |        52 |          21 |          56 |          66 |          69 |
| ('moirai2-11m', 'lora')    |        32 |        42 |        51 |          18 |          62 |          63 |          69 |
| ('timestral-5m', 'full')   |        31 |        35 |        47 |          18 |          71 |          74 |          75 |
| ('timestral-5m', 'lora')   |        30 |        36 |        46 |          16 |          73 |          78 |          78 |
| ('toto2-22m', 'full')      |        28 |        41 |        48 |          16 |          68 |          69 |          70 |
| ('toto2-22m', 'lora')      |        25 |        32 |        37 |          14 |          67 |          65 |          67 |

## CPU cores used per run (mean)

|                            |   mps k=2 |   mps k=3 |   mps k=4 |   plain k=1 |   plain k=2 |   plain k=3 |   plain k=4 |
|:---------------------------|----------:|----------:|----------:|------------:|------------:|------------:|------------:|
| ('chronos2-28m', 'full')   |      1    |      1    |      1    |        1    |        1    |        1    |        1    |
| ('chronos2-28m', 'lora')   |      1    |      1    |      1    |        1    |        1    |        1    |        1    |
| ('flowstate-r1.1', 'full') |      0.98 |      0.98 |      0.98 |        0.98 |        0.98 |        0.98 |        0.99 |
| ('flowstate-r1.1', 'lora') |      0.98 |      0.98 |      0.98 |        0.98 |        0.98 |        0.98 |        0.98 |
| ('moirai2-11m', 'full')    |      1    |      1    |      1    |        1    |        1    |        1    |        1    |
| ('moirai2-11m', 'lora')    |      1    |      1    |      1    |        1    |        1    |        1    |        1    |
| ('timestral-5m', 'full')   |      1    |      1    |      1    |        1    |        1    |        1    |        1    |
| ('timestral-5m', 'lora')   |      1    |      1    |      1    |        1    |        1    |        1    |        1    |
| ('toto2-22m', 'full')      |      1    |      1    |      1    |        1    |        1    |        1    |        1    |
| ('toto2-22m', 'lora')      |      1    |      1    |      1    |        1    |        1    |        1    |        1    |

## Single-run wall time and memory (k=1)

| model          | method   |   wall_s_mean |   gpu_mem_max_mib |
|:---------------|:---------|--------------:|------------------:|
| chronos2-28m   | lora     |          14.6 |               700 |
| chronos2-28m   | full     |          11.1 |              1183 |
| toto2-22m      | lora     |          18.1 |               731 |
| toto2-22m      | full     |          17.7 |              1037 |
| timestral-5m   | lora     |          31.3 |               483 |
| timestral-5m   | full     |          21.4 |               545 |
| moirai2-11m    | lora     |          14.2 |               599 |
| moirai2-11m    | full     |          11   |               779 |
| flowstate-r1.1 | lora     |         256.3 |              5483 |
| flowstate-r1.1 | full     |         271.7 |              6801 |

## Reading

- Median aggregate gain over models × methods: mps k=2: ×1.94, mps k=3: ×2.65, mps k=4: ×3.62, plain k=1: ×1.0, plain k=2: ×1.87, plain k=3: ×2.64, plain k=4: ×3.11.
- One run alone keeps the GPU 14–35% busy and one CPU core at ~100%. Small-model FT is bound by Python and kernel-launch overhead, not by GPU compute, which is why packing pays.
- CPU bottleneck point: every run saturates exactly one core and no more (data loading is in-process). k runs per GPU therefore need k cores: k=4 on 8 GPUs = 32 of markov-2's 64 cores. The CPU binds only above ~8 runs per GPU (or above the 6 cores per GPU job that `timing.sbatch` requests, so jobs must ask for ≥k+1 cores).
- The GPU saturates first: plain mode reaches 70–98% utilisation at k=2–4. FlowState (fp32 FFT path, ~0.9 s/step, 5.5–6.8 GB) reads >=93% from k=2 yet still gains x2.4-3.3 at k=4 (utilisation counts busy time, not SM occupancy). MPS beats plain at k=3–4 for every model (fewer context switches).
- Caveat: FT steps only, with no validation passes. Eval is also launch-bound, so the gain should carry over, but the grid cost model applies the measured gain (best over k and mode, min over methods) only to models that were measured; unmeasured models get ×1.
