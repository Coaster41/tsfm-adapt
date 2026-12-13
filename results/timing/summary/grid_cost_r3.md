Compute window 2026-12-14 → 2027-01-08: 25 days (2,400 GPU-h on 4 GPUs, 4,800 on 8; packing 85%).

Backtest on 684 Phase B runs: measured / predicted GPU time = 1.07 (per dataset: ett1/15T 1.23, hospital 0.87, m4_hourly 0.9, us_births/D 1.16); all costs below are multiplied by it.

Wall-clock columns: without / with the measured per-model packing speedup (A4: chronos2-28m ×2.80, flowstate-r1.1 ×3.08, moirai2-11m ×3.44, timestral-5m ×3.73, toto2-22m ×3.97; unmeasured models ×1).

| scenario | runs | GPU-h | wall 4 GPUs (days) | wall 8 GPUs (days) | fits on 4? | top cost cells (share) |
|---|---|---|---|---|---|---|
| r3_all18_a5000 | 27,000 | 1,049 | 12.9 / 9.9 | 6.4 / 5.0 | yes | flowstate-r1.1/full 9%, flowstate-r1.1/lora 7%, tirex2-83m/full 6% |
| r3_split_a5000_rest | 18,000 | 583 | 7.1 / 4.2 | 3.6 / 2.1 | yes | flowstate-r1.1/full 16%, flowstate-r1.1/lora 13%, flowstate-r1.1/head 8% |
| ↳ moved off the A5000s: chronos3-156m, timestral-209m, toto2-313m, timesfm25-200m, timesfm3-331m, tirex2-83m | 9,000 | 465 A5000-equivalent | | | | per model: tirex2-83m 140, timesfm3-331m 126, chronos3-156m 62, timesfm25-200m 52, timestral-209m 44, toto2-313m 43 |
| r3_all18_shortonly | 27,000 | 694 | 8.5 / 6.4 | 4.2 / 3.2 | yes | flowstate-r1.1/full 11%, flowstate-r1.1/lora 10%, flowstate-r1.1/head 7% |

Per-(model, method) GPU-h in `r3_all18_a5000`:

| model | head | lora | full |
|---|---|---|---|
| chronos2-120m | 3 | 9 | 7 |
| chronos2-28m | 2 | 4 | 4 |
| chronos3-156m | 12 | 25 | 24 |
| chronos3-25m | 7 | 9 | 8 |
| chronos3-46m | 6 | 10 | 10 |
| flowstate-r1.1 | 49 | 76 | 94 |
| kairos-23m | 26 | 32 | 41 |
| moirai2-11m | 33 | 23 | 21 |
| timesfm25-200m | 15 | 16 | 20 |
| timesfm3-331m | 22 | 60 | 44 |
| timestral-123m | 7 | 16 | 14 |
| timestral-209m | 7 | 22 | 16 |
| timestral-28m | 4 | 11 | 8 |
| timestral-5m | 4 | 10 | 6 |
| tirex2-83m | 30 | 44 | 65 |
| toto2-22m | 4 | 6 | 8 |
| toto2-313m | 12 | 15 | 15 |
| toto2-4m | 2 | 4 | 5 |
