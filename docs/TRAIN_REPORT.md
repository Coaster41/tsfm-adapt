# Train worktree report (2026-12-16)

> **M10 update:** see `docs/TRAIN_REPORT_M10.md`. It supersedes the outputs/F6/D14 rows below and answers questions 1–8 of §4.

Branch `claude/train-worktree-impl-a0105c` (the `train` session); nothing pushed. Run with `PYTHONPATH=src`.
CPU tests: `tests/test_train_executor.py` (21) + the existing suite: **67 passed, 3 skipped** (the GPU file).
GPU: `tests/test_train_gpu.py`, one end-to-end cell per method (chronos2-28m): **3 passed** (81 s).
No test metric was computed or read. GPU use: ≤ 2 jobs on `datalab.p`, markov-2 A5000s.

## 1. What is done (all new code in `src/tsfm_adapt/finetune/`, plus `models/`, `protocol/`)
| Item | Where | Notes |
|---|---|---|
| F1 protocol | `finetune/protocol.py` | `Schedule.for_budget` imports `PROTOCOL_ROWS`. It evaluates at 0, every 25, at the cap and at the early steps (64: 2–20; 512: 5–20). Patience counts only the 25-grid evals. LR = centre × label, from `configs/lr_grid.yaml` + `configs/protocol_lr_extra.yaml`. Fixed micro-batch/eval batch from `configs/protocol_microbatch.yaml` (OOM fails the run). fp32 rules: FlowState always; Kairos full. |
| F2 seeding | `finetune/frozen_windows.py`, `run.py` | Draws are `FrozenDataset.train_ids(seed, budget)`. The sampler (with replacement) uses key `…\|train`. Torch RNG (LoRA init, dropout) uses `…\|init`. valsub/test sample come from the frozen tables. Records keep every key plus hashes of the train/val/test ids and the sampler stream. |
| F3 failures | `runloop.py`, `run.py`, `cell.py`, `selection.py` | A non-finite loss/grad/val loss restarts the run once in fp32 (same seeds). If it recurs, or the run is already fp32, the run is diverged. Val > 1.5× step 0 for 3 consecutive evals → diverged. A **seed-0 fallback stops a bf16 cell**: `CellResult.status='fp32_fallback'`, and `fp32_followup` lists `CellSpec(...,'fp32')` for every budget of the triple, for infra to resubmit (no in-job coupling). A fallback at seeds 1–4 adds the fp32 ZS. Diverged LRs are excluded. If the selected LR diverges at seed 1/2, replacement seeds 3, 4 run (≤ 2). `selection.failed_pairs` implements the ≥ 50 % rule. |
| Cell executor | `finetune/cell.py: execute_cell(CellSpec, ExecContext) -> CellResult` | Order: ZS (cell precision), L1 ZS, seed-0 sweep, `select_lr` on validation rows only, seeds 1–2, replacements. It skips runs with a current DONE and claims `status/attempts` (≤ 3). `CellResult.runs` = the end event's `runs` map (`RUN_OUTCOMES`). A bf16 cell of a forced-fp32 pair runs as fp32. |
| Outputs (§4) | `run.py` | Temp dir → sealed forecasts → `record.json` (`check_record`) → DONE → `publish`. Forecasts are float16 `[n, levels, H]` on the M3 sample, with no 1,000-window cap. All runs incl. unselected seed-0 LRs write forecasts; diverged runs don't. `unseen` goes to `sealed/unseen_dev`, hold-out groups all go to `sealed/holdout`. ZS once per (model, dataset, precision). L1 ZS = `draws__zs` on the sorted union of seeds 0–2's draw prefixes at the largest run budget, 9 deciles. `sampled_idx.npy` int32 `[steps, 32]`. A failed run removes its temp dir. |
| F6 | `run.py`, `protocol.py` | `adapter.safetensors` (trainable tensors at ft_effect) for head/LoRA, all models. `delta_w.safetensors` (fp32 diff) for Part 2 models at 4096/32768, dev datasets, head/full (for LoRA the adapter *is* the ΔW). The buffer check goes in the record (`buffers_equal_base`, `buffers_changed`). D14 `ckpts/step{25..1600}.safetensors` (matched tier, 4096) only with `--d14` / `ExecContext.save_d14` (default off). |
| Heartbeat | `finetune/heartbeat.py` | `Heartbeat(status_root, cluster, …)`, `beat(**HEARTBEAT_FIELDS)`, called each step. Writes every 180 s, plus on run/cell change and at run end. Validation fields only; NaN → null. |
| F10 packing | `finetune/packing.py` | `packing check CELLS.json --k 4`: every cell alone, then k concurrent processes on one GPU. `compare_roots` compares DONE hashes, record.json excluded. Results in §2. |
| chronos2-synth | `models/chronos.py: Chronos2Synth`, registry | Same config as chronos2-120m except a 13-level quantile head (deciles present). Revision `3607918a`. |
| Tools | `finetune/cli.py`, `protocol/gates_v6.py`, `protocol/pilot_frozen.py` | Local cell driver; v6 G-determinism; a **test-only** pilot→frozen-format converter (frozen tables don't exist yet). |

Infra entry point: `execute_cell(cell, ExecContext(results_root=nas.results, status_root=nas.root/'status', cluster=…, code_hash=…, image_hash=…, heartbeat=Heartbeat(...), packed=…))`. The legacy `finetune.loop.finetune` and the r3 phases are unchanged.

## 2. Gate results (markov-2 A5000; fixture `m4h_fx` = m4_hourly in frozen format, C 512, H 48)
| Gate | Result |
|---|---|
| **LR range test** (roster procedure: m4_hourly, 140 steps 1e-6→10, 1.5× EMA) | lr_div: head 0.0151, LoRA 0.00847, full 0.000833 → centres 1.51e-4 / 8.47e-5 / 8.33e-6 (`configs/protocol_lr_extra.yaml`). The same job re-ran chronos2-120m: its stored grid was reproduced exactly. synth diverges one ramp step later than 120m. |
| **G-parity** (CPU, `scripts/check_zs_parity.py`) | **PASS**, max abs diff 0 at H=48 and at H=480 (rollout path). |
| **G-audit** (C1 phase, 20 steps at the new centre) | **PASS** for head/LoRA/full. Full: 24 zero-grad tensors = the declared structural zeros (group-attn q/k × 12 blocks). LoRA: 96 modules, merge rel. diff 1e-6. Head: 3.16M params (2.7 %). No frozen/buffer change. |
| **G-determinism** (v6 path, budget 512, 300 steps, no early stop) | **PASS** head/LoRA/full: seed 0 twice → bit-identical outputs (sampled idx, forecasts, adapter) and val history; seed 1 differs. |
| End-to-end, real protocol | chronos2-28m LoRA b64 (no override): early evals 2…20 present. ft_effect at step 2 → stop at 150 (6 grid evals). Selected m1; 6 runs + ZS ≈ 75 s. |
| ΔW + buffers (Part 2) | timestral-209m full b4096: ΔW 798 MB/run fp32, buffers unchanged. Packing set: `delta_w` written for exactly the 9 Part 2 models among the 13 (not for chronos2-120m/-synth, chronos3-46m, toto2-4m); `buffers_equal_base` true in all 65 training runs. |
| **F10 packing** (13 markov-2 models, full FT b4096, cap 50, k = 4) | **PASS**: 91/91 runs bit-identical packed vs unpacked (DONE hashes excl. record.json, incl. sealed forecasts and ΔW); wall 646 s packed vs 1,030 s unpacked (×1.6). Job 43855; output on local `/scratch/ctadler/tsfm-local/train_packing` (11 GB, mine, can be deleted). |

## 3. Deviations
1. **No frozen tables yet.** GPU tests use `protocol/pilot_frozen.py` fixtures (simplified §3 rules, one entity per series, 20 % unseen). It is not the data builder.
2. **chronos2-synth LR range test** follows the procedure that produced the roster's `lr_grid.yaml` (m4_hourly, 140 steps to 10). §5.1 describes a different one (Electricity/M5/MIT-BIH median, 100 steps to 0.1). I kept the grid comparable to the other 18 models.
3. **G-determinism** ran on the new executor with outputs/validation only. The r3 `determ` phase computes test metrics, so I didn't use it.
4. **Diverged runs write no forecasts**, and **`deployed` is never a separate file**: deployed is always step 0 or the ft_effect checkpoint.
5. The packing check ran on `/scratch`. An earlier attempt filled the shared `/tmp` (ΔW files). I cleaned it up right away; only my own files were deleted.

## 4. Questions (contract changes go through the lead)
1. **float16 overflow (blocking for large-scale datasets).** |values| > 65,504 become `inf`. In m4_hourly that's 1.75 % of the values, and every model hit thousands of inf forecasts. Electricity, M4 monthly and others will be worse. The code counts it (`forecast_files[*].f16_overflow`) but can't fix it inside the contract. **Proposal:** store `q / s_w` in float16, with s_w = the M2 window scale saved as float32 `[n]` next to it (relative precision ~1e-3, scale-free metrics unaffected). Alternatives: float32 for affected datasets, or bfloat16 (2–3 digits).
2. **ΔW storage.** Selection happens after the seed-0 runs are published, so ΔW is written for **all 3 seed-0 LRs** plus seeds 1–2: 5 runs per (Part 2 model, dataset, budget, method full). Part 2 full-model params ≈ 0.48 B → ~1.9 GB per run set at fp32, so up to ≈ 480 GB over 25 datasets × 2 budgets (≈ 290 GB if only selected). That is a large share of 1.5 TB with 1.2 TB free. Options: a ΔW sidecar dir outside the run dir, pruned after selection (contract change); bf16 ΔW; or accept and drop D14.
3. **`HF_HUB_CACHE`** is missing from `configs/cluster/markov2.env`. The models sit directly under `/scratch/ctadler/.cache`, so offline loading fails without it (5 legacy tests fail). Add `HF_HUB_CACHE=${HF_HOME}`?
4. **fp32 fallback flow:** is the design in §1 F3 OK? The fallback run is kept under its bf16 ID (record says `precision: fp32, fp32_fallback: true`), and the fp32 cell reruns that LR. Infra needs to act on `fp32_followup` (or on `fp32_fallback` outcomes).
5. **L1 ZS rows** = the union of seeds 0–2 draw prefixes at the dataset's largest run budget (= the full draws when 32768 runs; hold-out: 4096). OK? Its row order is not in CONTRACTS §4 (it only defines test groups).
6. **FlowState scale factor** needs GIFT-style freq/domain. I map `retail→Sales`, `transport→Transport`, `health→Healthcare`; per-dataset overrides go in `configs/protocol_tasks.yaml`. The 60 Hz physiological sets need an explicit factor. Data: what are the `freq` strings?
7. **Micro-batch table** is empty (default 32 / eval 128). It needs the per-(model, method, C) values from infra's timing before the freeze.
8. Contract nit: `status.write_heartbeat` requires `schema_version` in its input although it sets it itself.
