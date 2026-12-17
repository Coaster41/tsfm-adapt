# Train: M10 changes (2026-12-16)
Branch `claude/train-worktree-impl-a0105c`, main merged (`1c3460a`, schema 2), nothing pushed. CPU: **92 passed, 3 skipped**
(GPU file). GPU: 6 real-table cells passed (jobs 43896/43897, markov-2 A5000, ≤ 2 GPUs). No test metric read.

## Changed
1. **Forecasts:** `run._store` passes float32 data-unit forecasts to `outputs.write_forecast`, which writes float16 q/s_w + float32 s_w,
   including the sealed groups (both files in `sealed_outputs`). `f16_overflow` replaced by `nonfinite`. No `deployed` file.
   L1 ZS rows: `FrozenDataset.zs_l1_ids()`.
2. **ΔW/adapters** (`contracts.sidecar`): runs stage to `LOCAL_SCRATCH/sidecar/` (`ExecContext.local_root`), never the run dir.
   After selection, `run.publish_sidecars` publishes the selected LR's seed 0, seeds 1–2 and replacements; unselected,
   diverged and fp32-superseded runs are discarded. Lost staging: deterministic rerun into a scratch root, compared with
   the published DONE, sidecar only. ΔW = full FT only, fp32. D14 code removed (`--d14` gone).
3. **Batches:** training micro-batch 32 everywhere; `protocol.eval_batch(model, C)` from `configs/protocol_microbatch.yaml`
   (`eval.<model>`: int or {C: int}); FlowState 32, everything else default 128 until infra adds the probe values.
4. **FlowState scale factor:** `configs/protocol_tasks.yaml`. `S`: 24/60 = 0.4 (the pilot's ECG rule, keyed by the
   source_config's "60 Hz"); `3T`: 24/480 = 0.05 (= `get_fixed_factor`); `B`: 24/(365·5/7) = 0.0921 (the `D` year rule on
   business days). A test checks that all 33 `datasets.csv` rows map.
5. **fp32 supersession:** on a seed-0 fallback, `cell.py` calls `sidecar.mark_fp32` (budgets = `budgets_run`) before
   returning `fp32_followup`.
6. Writers set `schema_version` (removed from heartbeat/record callers). New `finetune/check_outputs.py` (validation-side
   CONTRACTS check), also used by the GPU tests and the packing comparison (now includes published sidecars).

## End-to-end, real frozen tables (chronos2-28m, real schedule, validation/status only)
| Cell | Selected LR | Steps run (ft_effect) | Contract check |
|---|---|---|---|
| electricity_h b512 head / lora / full | m0.0625 / m0.0625 / m0.0625 | 150–375 (5–225) | 0 issues each |
| sleep_edf b64 head / lora / full | m0.25 / m1 / m0.0625 | 150–325 (2–175) | 0 issues each |
- Each cell: 8 runs (ZS, L1 ZS, 4 sweep, 2 seeds), 15 forecast pairs; rows = `test_windows` (5920/1480, 7680/1920) and
  `zs_l1_ids` (97,943 / 98,276). DONE hashes verify. Adapters published only for the selected LR's 3 runs; staging empty.
  Heartbeats valid. No fallback, no divergence, 0 non-finite values; electricity s_w reaches 7.6e5 (float16 overflow before).
  72–145 s per cell. Outputs (938 MB) are on local `/scratch/ctadler/tsfm-local/train_m10_e2e` (mine; can be deleted).

## Issues
1. **Blocking for the grid (lead):** M10 set `SCHEMA_VERSION = 2`, but `tables.verify_manifest` requires it on the
   processed/frozen manifests. All 34 + 33 on the NAS say 1 (the format is unchanged), so `FrozenDataset.verify()` rejects
   every dataset. The e2e runs used `ExecContext(accept_tables_schema1=True)`: opt-in and default off. It verifies all
   table sha256s and accepts manifest schema 1. Fix: a separate tables schema version, or accept 1 there.
2. electricity_h selected the **lowest LR (m0.0625) for all three methods**, with ft_effect often at step 5: grid edge, for
   one dataset only. Worth watching in the markov-2 grid; nothing changed.
3. The eval-batch table has no probe values yet (all 128; FlowState 32). The F10 packing check was not rerun after these
   changes; its comparison now also covers sidecars.
