# Round 3 (2026-12-12/13): pilot protocol, correctness gates, pilot

## Round-3 gate log
| Gate | Status | Evidence |
|---|---|---|
| A1 FlowState r1.1 + Kairos adapters | PASS | `src/tsfm_adapt/models/{flowstate,kairos}.py`. Kairos-23m (Apache-2.0; sizes 10m/23m/50m) vs the authors' code under transformers 4.56 in a reference venv: max abs diff 7.6e-6. Library-path parity: `results/gates/c4_parity.md` (exactly 0 for both). FlowState has native quantile outputs 0.1–0.9 |
| A2 teacher forcing | PASS (code + CPU tests) | `tests/test_teacher_forcing.py`: with its own forecasts fed back, the TF path reproduces AR decoding for TimesFM-2.5, TiRex-2 and Kairos; block 0 = ZS for Moirai-2; Toto-2 on observed rows; single-pass models identical. GPU checks: C2 "long" and C3 |
| C4 part 1 ZS = library predict | PASS | `scripts/check_zs_parity.py` → `results/gates/c4_parity.md`: 21 checkpoints × H 48/480, relative diff 0 except TimesFM-2.5 at H = 480 (2.7e-7). Moirai-2/MoiraiX leading-NaN handling fixed on the way (was 1–14% off on such rows) |
| B2 LR range test + rule | PASS | Jobs 43455 (sweep to 1e-1, superseded), 43463 (to 10). `results/r3/lrrange/`, `configs/lr_grid.yaml` (from `scripts/make_lr_grid.py`). Rule: diverge at EMA > 1.5× min, centre = lr_div/100 (was /10; revised after C6, see below), grid ×{1/4,1,4}; all 55 pairs diverge in the sweep. Old grid `configs/lr_grid_div10.yaml` |
| A6 storage I/O | PASS | `results/r3/storage_io.json`: 662 MB bf16 delta, 1.6 s /scratch, 2.7 s NAS |
| A7 AutoARIMA caps | PASS | `results/r3/arima/`: ett1/15T 1.2 s/window (MSTL+ARIMA, 100 windows) |
| C1 grad / param audit | PASS 55/55 | `results/r3/gates/summary.md` (`scripts/gate_report.py`), rows `results/r3/gates/c1/`. Structural zero-grad patterns are declared per adapter and verified ≤1e-6 of the max fp32 gradient; frozen params/buffers bit-identical; LoRA merge (u-µP-aware for Toto) reproduces the adapter forward <1e-3. Superseded attempts: `c1_v1..v3`, `c1/superseded` |
| C5 determinism | PASS 55/55 | Same seed bit-identical test MASE; seed 1 differs. Chronos-3 needed the SDPA math kernel in training: the fused attention backward with dropout was nondeterministic, up to 4% MASE (jobs 43501/43508, `scripts/diag_*.py`) |
| C6 LR sanity | PASS on selection, 21/55 EDGE on the original U rule | Rerun on the /100 grid (job 43520): 34/55 interior; the 21 EDGE cases sit at ×1/16 with a near-flat curve. The 3-point grid's best is within 0.5% of the sweep's best in 54/55 (max 0.98%, flowstate full, where FT gives no gain); this regret check was added post hoc. The first run (/10 rule, `c6_div10/`) had 42/53 at the lower edge and led to the rule change |
| C2 overfit 32 windows | PASS 51 + 17 head plateaus; 2 long-horizon misses | kairos-23m LoRA H 720: TF −84% / inference −88% at its best LR (rank-8 capacity; transfer 0.97+). moirai2-11m full H 720: TF −98%, inference −71% (transfer 0.73, the C3 TF/AR gap). All short-horizon (H 48) cases pass. The LR order tries grid top, then centre, then low |
| C3 TF vs inference | PASS 8/12 at H 720; pilot horizons not affected | Rerun on the /100 grid (job 43527). Fails: kairos full/LoRA (Spearman 0.43/0.68), timesfm25 head (−0.77), tirex2 LoRA (0.25). Selection and early stopping use the inference loss, and every pilot horizon (≤60) is a single pass for every model, where TF = inference. **User decision before the main grid:** long-horizon TF for rollout models (DECISIONS) |
| C4 part 2 published GIFT numbers | PASS | `results/gates/c4_published.md` |
| A5 eval cadence | PASS (job 43523, 96/96) | `results/r3/cadence/summary.md` (`scripts/cadence_summary.py`). every 25/patience 6 uses 0.77× the GPU time of every 50/patience 5 (median steps 400 vs 500). Δ deployed test MASE median 0.00%, IQR within ±0.25% of ZS MASE. Recommended for the main grid; the pilot keeps 50/5 |
| A4 packing | PASS (job 43500, 70 groups) | `results/r3/packing/summary.md` (`scripts/packing_summary.py`). Median aggregate gain at k = 2/3/4 runs per GPU: plain ×1.87/2.64/3.11, MPS ×1.94/2.65/3.62. A single run keeps the GPU 14–35% busy and one core at 100% (launch-bound). The CPU binds only beyond ~8 runs per GPU (1 core per run, 64 cores); jobs must request ≥ k+1 cores. Packed runs are flagged `gpu_shared` |
| A3 Phase B r3 (10 models, new loop, /100 LRs) | PASS (job 43522, 360/360, 0 shared) | `results/timing/raw/phaseB_r3/` (parquet, not committed). Old-grid attempt: `phaseB_r3_div10/` |
| A8 grid cost | PASS | `results/timing/summary/grid_cost_r3.md`: 18 models × 25 datasets × 4 budgets × 3 methods × 5 runs = 27,000 runs, **1,049 A5000 GPU-h** (backtest calibration 1.07 on 684 Phase B runs). (i) All on A5000: 12.9 days on 4 GPUs / 6.4 on 8; with measured packing 9.9 / 5.0. (ii) Large tier (≥150M) + TiRex-2 moved off: A5000 remainder 583 GPU-h (7.1 / 3.6 days; packed 4.2 / 2.1); offloaded tier 465 A5000-equivalent GPU-h (tirex2 140, timesfm3 126, chronos3-156m 62, timesfm25 52, timestral-209m 44, toto2-313m 43). Short-only mix: 694 GPU-h. FlowState is the largest single cost (21%). The pilot's measured ~1.4 GPU-min per short run agrees with the model's 1.5 |
| D pilot | PASS (go criterion) | **`docs/PILOT_REPORT.md`**. 440 cells / 2,200 runs / 89.9 GPU-h (jobs 43536, 43549, 43557). OOD: dysts 99%, ecg 98% of cells positive above 2 seed-sd, 18/18 models majority-positive, median gain +7.0% / +5.8%. Positive control: every model improves (median +21%); LoRA/full plateau at MASE 0.33–0.37 vs oracle 0.279, and a 5×-steps diagnostic (job 43565, phase `pctrl`) gains only 2.9%, so this is not a bug. Negative control: ≈0 at 512, +5–8% at 32768, no leakage. Two electricity/H data bugs fixed and rerun (loss scale; all-NaN contexts from leading-NaN padding) |
| diag4096 | DONE (rules evaluated, not applied) | **`docs/DIAG4096_REPORT.md`**. Arms A 432 + C 14 + B 14 runs, all ok (jobs 43635/43636, 43660, 43661/43667). Frozen rules give: patience 6; cap 2000 at 4096 and 5000 at 32768 (via the cost check); 3-point grid for all methods. Flags: at 32768 patience 6 loses a median of 1.9–2.1% (p90 5–5.6%) in validation loss against no-stop-10k, and the cap is irrelevant there; projected cost 13.4 days for markov-2 on 4 GPUs even at cap 5000. ecg test metrics are withheld (validation-only) |

## Round-3 summary (end of run, 2026-12-13)
- Gates A1–A8, B1–B5 and C1–C6 passed, with the documented caveats (C2/C3 long-horizon TF for rollout models; C6 regret criterion added post hoc). Pilot D done: **go criterion PASS**. See `docs/PILOT_REPORT.md` §9 for the 9 decisions needed before the main grid. **The main grid has not been launched.**
- Code changes this round, beyond adapters: Chronos-3 SDPA math kernel in training; LR rule centre = lr_div/100; FT loss scale floor; training pool starts at each series' first observed value, with zero-weight unobserved contexts; `pilot`/`pctrl` phases; `scripts/pilot_report.py`.
- Before launching the main grid, run the CPU data audit (leading NaN, all-NaN contexts, near-zero-context windows) on all 25 datasets. Both pilot data bugs were invisible on the gate datasets.

---

# Handoff: overnight FT-cost benchmark (2026-12-12)

**Headline numbers** (from `docs/TIMING_REPORT.md`):
- The base main grid fits on 4 GPUs: 6 models × 25 datasets × 4 budgets × 3 methods × HP 3 × seeds 3 ≈ 860 GPU-h, about 10.5 days.
- Moirai-2's long-horizon AR decoding is ~58% of that cost.
- Early stopping fires at 250–450 steps, so cost per run is nearly flat in budget.
- Decisions to make are listed under "Recommendations for round 3" in the report.

## Gate log
| Gate | Status | Evidence |
|---|---|---|
| 1. Scaffold + env + `pip install -e .` | PASS (~01:20) | `uv pip install -e ".[baselines,dev]"` resolves with the pinned set; 10/10 tests pass (`pytest tests`) |
| 2. Smoke: load + ZS forecast + window counts | PASS with flags (~01:30) | `results/timing/raw/smoke` (config `configs/smoke.yaml`; table below). All 17 checkpoints load on GPU and beat seasonal-naive on m4_hourly, hospital and electricity/H. `tests/test_windows.py` checks the window counts (hospital pool 767×37; budget 1000 → 1000 windows) |
| 3. 20 FT steps/method, loss down, param counts | PASS with flags (~01:30) | Loss decreases for 47/51 model × method. Exceptions: (a) Chronos-3 head-only at lr 1e-3 is flat or rises; at 1e-4 it decreases, so 1e-4 is its Phase B LR. (b) TimesFM-3 went NaN; a RevIN sqrt(0) gradient was fixed and rerun job 43444 gives loss 0.025 → 0.012/0.006/0.007. Separately, Toto full FT barely moves at 3e-5 (u-μP, see DECISIONS) |
| 4. Phase A via sbatch | PASS (~02:25) | Jobs 43436 (array 0-3) and reruns 43441-43443 (Moirai-2, TimesFM-2.5 and TimesFM-3 after adapter changes; superseded rows in `raw/phaseA_superseded/`). 17 models × 3 methods × 3 settings, 765 rows, 0 errors, 0 rows flagged `gpu_shared`, bf16 finite everywhere |
| 5. Phase B via sbatch job array | PASS (06:08) | Jobs 43445/43446/43448/43450 (array 0-3), 444/444 tasks (4 datasets × 13 models × methods × 3 budgets), 0 errors, 0 `gpu_shared`. AutoARIMA jobs 43427/43453/43454: 3 of 4 datasets (see half-done) |
| 6. Phase C + report | PASS (~06:45) | `scripts/estimate_grid_cost.py` backtests on all 432 foundation-model Phase B runs (measured/predicted = 1.10, per dataset 0.90–1.19) and writes `results/timing/summary/grid_cost.md`; `docs/TIMING_REPORT.md` |


### Gate 2 ZS sanity vs published gift-eval (MASE / WQL, short term, ctx 2048)
| model | m4_hourly ours / published | hospital ours / published | electricity/H ours / published |
|---|---|---|---|
| timesfm25-200m | 0.734 / 0.734 | 0.759 / 0.759 | 0.954 / 0.907 |
| chronos2-120m | 0.811 / 0.788 | 0.773 / 0.740 | 0.893 / 0.978 |
| moirai2-11m | 0.814 / 0.809 (was 1.000 before the padding fix) | 0.791 / 0.765 | 0.910 / 0.887 |
| moiraix-dec (`moiraix_dec_cpm_0`) | 1.328 / 1.328 (your `moiraix_dec_cpm_0_short` run) | 0.808 / 0.810 | 0.957 / n/a |

No per-dataset published numbers exist for Chronos-3, TimesFM-3, Toto-2, TiRex-2 or Timestral. Their MASE is all within the 0.65–1.11 band of the reference models, with the larger sizes best (e.g. Timestral-209m 0.646 on m4_hourly, Chronos-3-156m 0.654). Electricity/H differences of ±5–10% vs published are expected: gift-eval runs each model at its own default context, here 2048.

## What ran
- **Cluster.** Everything ran on markov-2 via `sbatch` on `datalab.p` (`--nodelist=markov-2`), at most 4 GPUs.
  - Your c2-repro jobs 43414/43415 (low.p) held 4 GPUs all night. Taking more would have preempted them.
  - At ~02:30 I cancelled my own pending Phase B worker (43447) so your c2-repro eval 43449 got a GPU first, then resubmitted it (43450) behind that eval.
- **Phase A:** 17 checkpoints (`configs/timing_micro.yaml`), ~1 h on 4 GPUs.
- **Phase B:** 12 checkpoints + N-BEATS on m4_hourly, ett1/15T (medium), hospital and us_births/D at budgets 64/1024/16384 (`configs/timing_ft.yaml`). 3 h 50 min on 4 GPUs; 14.2 GPU-h of FT runs.
- **AutoARIMA:** CPU only, 8 processes.
- **Outputs.** Raw rows (one parquet per task, git-ignored) are in `results/timing/raw/{smoke,phaseA,phaseB,arima}/rows/`. Tidy tables (committed) are in `results/timing/summary/{smoke,phaseA,phaseB,arima}.parquet`, `tables.md` and `grid_cost.md`. The schema is in the README.

## What failed, and why
- **No model failed.** All 17 checkpoints load, forecast and fine-tune.
- **Problems found and fixed during the night** (details in DECISIONS):
  - Moirai-2 treated NaN left-padding as data (MASE 1.00 vs 0.81 published). Fixed with a per-patch sample_id.
  - TimesFM-3 got NaN gradients from RevIN sqrt(0). Fixed with a gradient hook.
  - Chronos-3 head-only diverges at 1e-3. Its head LR is now 1e-4.
  - Toto-2 is u-μP, so it needs larger LRs. Per-model override.
  - Gradients through AR feedback were inconsistent across adapters. Detached everywhere.
  - Moirai-2, TimesFM-2.5 and TimesFM-3 OOM at batch 32 for H ≥ 480. The FT loop now micro-batches on OOM.
- **Infrastructure:**
  - Two jobs landed on datalab-gpu1, which has no `/srv/disk00`, and failed in 0 s. Every script now pins `--nodelist=markov-2`.
  - Push over HTTPS had no credentials. The remote is now SSH.
- **CPU contention (not a failure, but it affects the numbers).** On 3 of 4 Phase B workers, which shared cores with other jobs, CPU-side overhead was inflated (DataLoader startup ~12 s/run, slower validation). Synchronized GPU compute was unaffected. Phase C takes step and inference times from clean measurements; see TIMING_REPORT.

## Half-done / not done
- **AutoARIMA on ett1/15T (season 96, ctx 2048)** did not finish 64 windows in 4.8 h on 8 cores. I cancelled the job (43427) at close-out so nothing is left in the queue. The report gives this as a lower bound.
  - To retry with fewer windows: set `arima_windows: 8` in a copy of the config, then `sbatch scripts/arima.sbatch <config> results/timing/raw/arima --only ett1 --reclaim`.
- **Not measured:** 2–3 concurrent FT runs per GPU (likely a large throughput gain for small models; `sharing_speedup` in `configs/grid_scenarios.yaml` is 1.0 until measured), and a `num_workers=0` vs 2 A/B for the DataLoader overhead.
- **Phase B covered 12 of 17 checkpoints.** chronos3-25m, timestral-5m/123m and toto2-4m/313m are Phase A only; their Phase B cost can be read off their Phase A step time × ~300 steps.
- **Scenario mix and packing are assumptions** (60/25/15 short/medium/long, 85% packing). Edit `configs/grid_scenarios.yaml` once the 25 datasets are chosen.

## Resume / rerun commands
From `/srv/disk00/ctadler/tsfm-adapt`, with venv `/scratch/ctadler/venvs/tsfm-adapt`. Check `squeue` and `nvidia-smi` first.
```bash
# Re-run or extend a phase (finished tasks are skipped; --reclaim re-queues ones a killed job left half-done)
sbatch --array=0-3 scripts/timing.sbatch micro configs/timing_micro.yaml results/timing/raw/phaseA --reclaim
sbatch --array=0-3 scripts/timing.sbatch ft    configs/timing_ft.yaml    results/timing/raw/phaseB --reclaim
sbatch             scripts/arima.sbatch        configs/timing_ft.yaml    results/timing/raw/arima --only ett1 --reclaim
# Rebuild summaries and the Phase C table
/scratch/ctadler/venvs/tsfm-adapt/bin/python scripts/summarize_timing.py > results/timing/summary/tables.md
/scratch/ctadler/venvs/tsfm-adapt/bin/python scripts/estimate_grid_cost.py --out results/timing/summary/grid_cost.md
# Tests (CPU)
/scratch/ctadler/venvs/tsfm-adapt/bin/python -m pytest tests -q
```
To add a model to Phase B, add it to `models:` in `configs/timing_ft.yaml` and resubmit the `ft` line. Only the new tasks run.
