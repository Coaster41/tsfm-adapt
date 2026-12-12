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
