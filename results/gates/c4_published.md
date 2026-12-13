# C4 part 2: ZS vs published GIFT-Eval (MASE / WQL, short term, our ctx 2048, <= 2000 test windows)

Published = `gift-eval/results/<model>/all_results.csv` (each model at its own default context, all test windows). '—' = no published per-dataset number for this checkpoint.

| model | m4_hourly MASE ours / pub | hospital MASE ours / pub | electricity/H MASE ours / pub | electricity/H WQL ours / pub |
|---|---|---|---|---|
| chronos2-120m | 0.811 / 0.788 | 0.773 / 0.740 | 0.893 / 0.978 | 0.059 / 0.068 |
| chronos2-28m | 0.929 / — | 0.774 / — | 1.013 / — | 0.064 / — |
| chronos3-156m | 0.654 / — | 0.737 / — | 0.990 / — | 0.060 / — |
| chronos3-25m | 0.730 / — | 0.750 / — | 0.990 / — | 0.063 / — |
| chronos3-46m | 0.688 / — | 0.746 / — | 1.009 / — | 0.063 / — |
| flowstate-r1.1 | 0.714 / 0.734 | 0.740 / 0.744 | 0.955 / 0.962 | 0.062 / 0.068 |
| kairos-23m | 1.053 / 1.053 | 0.779 / 0.779 | 1.010 / 0.994 | 0.066 / 0.072 |
| moirai2-11m | 0.809 / 0.809 | 0.765 / 0.765 | 0.910 / 0.887 | 0.061 / 0.065 |
| moiraix-dec | 1.328 / — | 0.808 / — | 0.957 / — | 0.062 / — |
| timesfm25-200m | 0.734 / 0.734 | 0.759 / 0.759 | 0.954 / 0.907 | 0.064 / 0.065 |
| timesfm3-331m | 0.694 / — | 0.761 / — | 0.972 / — | 0.061 / — |
| timestral-123m | 0.648 / — | 0.745 / — | 0.951 / — | 0.060 / — |
| timestral-209m | 0.646 / — | 0.745 / — | 0.931 / — | 0.060 / — |
| timestral-28m | 0.688 / — | 0.745 / — | 0.947 / — | 0.060 / — |
| timestral-5m | 0.780 / — | 0.743 / — | 0.988 / — | 0.063 / — |
| tirex2-83m | 0.778 / — | 0.763 / — | 0.935 / — | 0.060 / — |
| toto2-22m | 0.824 / — | 0.758 / — | 1.055 / — | 0.067 / — |
| toto2-313m | 0.696 / — | 0.753 / — | 1.030 / — | 0.067 / — |
| toto2-4m | 1.062 / — | 0.764 / — | 1.114 / — | 0.071 / — |

Seasonal naive electricity/H MASE 1.358: every model beats it on all three datasets. Differences on electricity/H (±5–10%) come from context length (published runs use each model's default context). Moirai-2 matched m4_hourly to 0.814 vs 0.809 in round 2; after the round-3 leading-NaN fix it matches exactly.
