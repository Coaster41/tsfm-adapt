# Protocol v6.2 amendments (2026-12-16)

Amends `protocol-v6.md` (v6.1) and `research-plan-v6.md`. Where they conflict, this doc wins. Both files are hashed together at the stage-1 freeze. All items approved by Coen on 2026-12-16 (00:20–01:51) unless marked **[open]**.

## M1. `diag4096` outcomes applied (§5.1, §5.2)
- Patience **6** evaluations at every budget.
- Step cap: **2,000** at budgets 64, 512 and 4096; **5,000** at 32768 (the cap rule at 32768 went through the cost check).
- LR grid at 4096: **{¼, 1, 4}** for all methods (neither edge rule fired). Unchanged: {1/16, ¼, 1, 4} at 64 and 512; {¼, 1, 4} at 32768.
- Runs per cell: 6 at 64/512, 5 at 4096/32768.
- The rule that fired for each decision is the one recorded in the repo's `DIAG4096_REPORT.md` and `DECISIONS.md`; copied into the frozen config.
- **Disclosure (§15):** at 32768, patience 6 loses a median 1.9–2.1% validation loss relative to no early stopping (Arm B/C).

## M2. Loss scale (§2.4)
The training and validation loss scale is the one the code has used since the pilot fix:
s = max(nanmean |y_ctx observed|, 0.1 × mean |y_target observed| of the same window), clamped at 1e-6; zero weight for windows with no observed context.
- The floor uses the window's own target, not a pool mean. It changes only the weighting of windows in the loss, never the model input.
- Kept because the pilot, the LR range tests and `diag4096` all used it.
- **SIW (§2.3) keeps its own scale** s = max(mean|y_ctx|, 0.1 × pool mean |y|); the two differ by design (a loss weight vs a metric).

## M3. Test-entity sample (§3.1, §3.6, §5.5, §1.2)
"Every test entity" is replaced by a **frozen test-entity sample per dataset**:
- Key `{dataset}|testsub` (added to the §1.2 table).
- Entities are split into the unseen group (`test_unseen`) and the rest. Within each, entities are taken in the seeded random order, **all test windows of each chosen entity**, until the next entity would push the dataset total past **10,000 windows**; the two groups are sampled in proportion to their window counts. Datasets with ≤ 10,000 test windows keep everything.
- `test_trained` / `test_unsampled` (per run) are defined within the sample. The §3.6 minimum group size for reporting (≥ 20 entities, ≥ 100 windows) applies within the sample.
- All forecasts (ZS, FT, every checkpoint and LR kept) and all test metrics use this sample. SE_test (§2.6) resamples the sampled entities.
- Frozen at stage 1 with the other tables; its hash goes into the freeze commit.
- Reason: uncapped, test inference would add ≈ 1,000 A5000 GPU-h and forecasts ≈ 1 TB.
- Validation (`valsub`, `sigval`) is unchanged.

## M4. Storage (§5.5)
- Forecasts are stored as **float16**, all output levels (L1 ZS forecasts stay at 9 levels, float16).
- **Ceiling: 1.5 TB** for all project outputs on the NAS (forecasts, ΔW, adapters, D14 checkpoints, logs). The launch assertion checks both 1.5× the storage-table estimate ≤ free space and the estimate ≤ 1.5 TB. If the estimate exceeds the ceiling, D14 intermediate checkpoints are dropped first.

## M5. Hold-out datasets at budget 4096 only (§3.4, §8.7)
The 6 hold-out datasets run zero-shot plus the full 4096 grid (3 methods, 3 LRs, 3 seeds) only. They serve only the one final evaluation of the selection rules at potential 4096. No hypothesis uses them at other budgets.

## M6. Dataset definitions (§1.1, `data/datasets.csv`)
- **Wiki** = GIFT-Eval-Pretrain `wiki-rolling_nips` (daily).
- **US Treasury** = TIME `US_Term_Structure` (business-daily).
- **Oil prices, SG Carpark, IMOS Coastal T-S, IMOS Current Velocity, Smart Manufacturing, EWELD** = the `Real-TSF/TIME` copies (CC BY-NC 4.0).
- **MetroPT-3 and Azure VM 2019** = the clean TIME copies (not the locally built `rmisc_*` folders).
- **Tennessee Eastman** = Harvard Dataverse doi:10.7910/DVN/6C3JR1 (CC0 1.0).
- **Sleep-EDF** = the Fpz-Cz EEG channel; **PPG-DaLiA** = wrist PPG; both resampled to **60 Hz** (as MIT-BIH: 360 → 60 Hz FIR decimation, channel MLII). Physiological H = 60.
- **Multivariate sources** (IMOS, Jena, ETT, Smart Manufacturing, Bitbrains, others): each variable is its own univariate series; the **entity** for the unseen split and the test sample is the physical unit (sensor, mooring, machine, VM, subject).
- Contamination codes: as in `contamination-validation.md` (verified by Coen, 12-16).

## M7. Execution (§5.6, §5.7)
- **Fixed run lists replace the claim-based worker.** Each Slurm array task runs a fixed list of whole cells written in advance (seed-0 sweep → selection on validation tables → seeds 1–2) and exits. No claiming or polling.
- A run is finished only if its `DONE` holds the config, code and output hashes. A resubmitted array task skips finished runs and restarts unfinished ones from step 0. At most 3 attempts per run, then flagged.
- Resubmission is manual: the monitoring session gives Coen one copy-paste command naming only the unfinished array indices.
- Worst-case runtime of an array task ≤ 0.7 × its Slurm time limit (§5.7's 0.8 rule, per task instead of per run).
- **Denali job settings:** `-p spot.p --qos=normal -A denali_datalab.a --exclude=denali-[11-16] --gres=gpu:1 --cpus-per-task=16 --mem=150G`, explicit `--time` (< 24 h), `--requeue`. (`--nodelist` would require all listed nodes.)
- **Environment:** one Apptainer image (`.sif`) for both clusters (Apptainer 1.4.5 on markov-2, 1.6.0 on Denali), staged through a per-node cache on node-local disk.
- **[open, decided last]** Hardware table. Proposal: whole model families per cluster (Chronos-2 and Toto-2 on markov-2; the rest on Denali); bridge cells on timestral-123m stay. To be confirmed with the advisor.
- markov-2 GPU use: up to 4 GPUs on `datalab.p`, unlimited on `low.p` (preemptible).

## M8. Adapter rows (§4.2) [from the repo, 12-16]
| Model | Head (= G_head) | LoRA targets (r = 8, α = 16) | Notes |
|---|---|---|---|
| flowstate-r1.1 | `model.decoder.` (functional-basis decoder; 1.18M params, 6.4%) | encoder-layer gated MLP w1/w2/w3 and the S5 `output_gate` (24 modules) | fp32 always (complex S5 scan); raw S5 parameters train only under full FT; no dead parameters |
| kairos-23m | `output_patch_embedding.` (1.70M params, 7.4%) | encoder self-attn q/k/v/o; decoder self- and cross-attn q/k/v/o; FFN wi/wo (64 modules) | structural zero: decoder self-attn q/k and rotary nets (32 tensors under full FT; 16 of 128 LoRA tensors); full FT in fp32 (to be implemented) |
- The pilot's C1 gate summary reports 28 structural-zero tensors for Kairos full FT; the true count is 32 (a string-truncation bug in the report). Disclosed.

## M9. Other
- **chronos2-synth:** adapter (Chronos-2 subclass) plus G-audit, G-parity, G-determinism and the LR range test on its own cluster before stage 1.
- **Hardware disclosure (§15):** the LR range tests, the pilot and `diag4096` ran on A5000s; models run on the Pro 6000 are re-gated there (G-parity, G-determinism).
- **Launch gates (§14) added:** the storage ceiling assertion (M4); the monitor test (alerts for a killed job, a stale heartbeat and a spend threshold arrive as push notifications).

## M10. Decisions after the worktree reports (2026-12-16, approved 23:16)
- **Forecast storage:** forecasts are stored as float16 of q / s_w, with s_w = max |q| over levels and steps of that window (float32 `[n]`, saved alongside; s_w = 1 if 0). The M2 loss scale is **not** used (it contains the target mean and would leak sealed-target magnitude).
- **ΔW and adapters:** seed-0 sweep runs write ΔW/adapters to node-local disk; after LR selection only the selected LR's files (seed 0) and seeds 1–2 (and replacements) are moved to the NAS under separate `deltaw/` and `adapters/` areas with their own manifest (published run hashes unchanged). Unselected-LR ΔW/adapters are discarded. **No head-only ΔW** (the adapter is the update). Full-FT ΔW: fp32, Part 2 models, 4096 and 32768, seeds 0–2. Adapters for head/LoRA at the selected LR, all models.
- **D14 intermediate checkpoints: off.**
- **Storage** is no longer binding (NAS 2.3 TB free, local 1.5 TB, 12-16 23:16); the 1.5 TB ceiling and 1.5× assertion stand.
- **LR range test:** spec §5.1's text is corrected to the procedure that produced the roster's LR centres in the repo (m4_hourly, 140 steps, 1e-6 → 10, 1.5× EMA rule); chronos2-synth used it too. Disclosed.
- **Smaller items:** `HF_HUB_CACHE=${HF_HOME}` in both cluster env files; `schema_version` set by the writers, not required from callers; fp32 fallback: the bf16 cell stops, `fp32_followup` cells are resubmitted, analysis uses the fp32 cell and marks the bf16 runs superseded (already-finished bf16 budgets of that triple are rerun); L1 ZS rows = union of seeds 0–2 draws at the dataset's largest run budget, sorted by pool id; no separate deployed file; diverged runs write no forecasts; replacement seeds 3–4 have their own draws (`{d}|budget|3`, `|4`); `test_unsampled` targets are not encrypted (analysis blocks those metrics until `dev-AB-final`).
- **Micro-batch:** training micro-batch 32 everywhere; evaluation batch per (model, C) from an OOM probe at C 2048 / H 60 on the model's cluster, frozen in config; FlowState evaluation batch 32.
- **FlowState scale factor:** the pilot's setting for 60 Hz (`S`) datasets; the same rule for `3T` and `B`.
- **Data as built** (data report 12-16): deviations 1–8 accepted (Wiki longest copy per page; exact duplicates dropped; ILINet states only; Sleep-EDF main night; unseen split dev-only; window rules; M3 quota rule; halves); the C rule stays literal (5 datasets at C 512); Oil 12 entities, US Treasury 1 entity; Wind Farms zero-scale windows dropped and counted; IMOS Coastal T-S and TEP flagged for an offset sensitivity.
- **Early start on markov-2:** the markov-2 part of the grid starts before 12-18, after a **training-protocol freeze tag** (protocol table, frozen data tables, seeds, amendments, roster revisions, code). No test metrics are read. The remaining stage-1 items (hardware table for Denali, Pro 6000 gates, disclosure/predictions text) are frozen 12-18. Disclosed in §15.