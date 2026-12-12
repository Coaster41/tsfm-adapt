# Handoff: overnight FT-cost benchmark (2026-12-12)

## Gate log
| Gate | Status | Evidence |
|---|---|---|
| 1. Scaffold + env + `pip install -e .` | PASS (~01:20) | `uv pip install -e ".[baselines,dev]"` resolves with the pinned set; `tests/test_windows.py` 5/5 |
| 2. Smoke: load + ZS forecast + window counts | PASS with flags (~01:30) | `results/timing/raw/smoke` (config `configs/smoke.yaml`; see table below). All 17 adapters load on GPU and beat seasonal-naive on m4_hourly/hospital/electricity-H. `tests/test_windows.py` checks window counts (hospital: 767×37 pool; budget 1000 → 1000 windows) |
| 3. 20 FT steps/method, loss down, param counts | PASS with flags (~01:30) | Same smoke rows (`check == ft20`): loss decreases for 47/51 model×method. Exceptions: Chronos-3 head-only (all 3 sizes, flat/up at lr 1e-3; decreases at 1e-4, now its Phase B LR). TimesFM-3 went NaN after step 1, which was a RevIN sqrt(0) gradient; it is fixed, and the GPU rerun (job 43444) gives loss 0.025 → 0.012/0.006/0.007 for head/LoRA/full. Toto full at 3e-5 barely moves (u-μP, see DECISIONS) |

### Gate 2 ZS sanity vs published gift-eval (MASE / WQL, short term, ctx 2048)
| model | m4_hourly ours / published | hospital ours / published | electricity/H ours / published |
|---|---|---|---|
| timesfm25-200m | 0.734 / 0.734 | 0.759 / 0.759 | 0.954 / 0.907 |
| chronos2-120m | 0.811 / 0.788 | 0.773 / 0.740 | 0.893 / 0.978 |
| moirai2-11m | 0.814 / 0.809 (was 1.000 before the padding fix) | 0.791 / 0.765 | 0.910 / 0.887 |
| moiraix-dec (`moiraix_dec_cpm_0`) | 1.328 / 1.328 (your `moiraix_dec_cpm_0_short` run) | 0.808 / 0.810 | 0.957 / n/a |

No per-dataset published numbers exist for Chronos-3, TimesFM-3, Toto-2, TiRex-2 or Timestral. Their MASE is all within the 0.65–1.11 band of the reference models, with the larger sizes best (e.g. Timestral-209m 0.646 on m4_hourly, Chronos-3-156m 0.654). Electricity/H differences of ±5–10% vs published are expected: gift-eval runs each model at its own default context, here 2048.
| 4. Phase A via sbatch | PASS (~02:25) | Jobs 43436 (array 0-3) plus reruns 43441-43443 (Moirai-2, TimesFM-2.5, TimesFM-3 after adapter changes; superseded rows kept in `raw/phaseA_superseded/`). 17 models × 3 methods × 3 settings; 0 rows flagged `gpu_shared`; bf16 finite everywhere |
