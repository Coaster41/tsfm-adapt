# Phase B (lead, markov-2 early start), 2026-12-17
No test metric read or written; QA = status/validation fields only. Nothing pushed. GPUs: ≤ 4 on datalab.p throughout.

**0. Tables schema fix** `0f31b85`: `TABLES_SCHEMA_VERSION = 1` (table manifests only; run outputs stay 2); NAS manifests
untouched; test: `FrozenDataset.open(id, verify=True)` passes for all 33. → train can merge main and drop `accept_tables_schema1`.

**1. Merges/tests.** The M10 work was on `claude/infra-worktree-setup-db0dd8` / `claude/train-worktree-impl-a0105c` (plain `infra`/`train` are stale);
merged infra `2acbb35`, train `14b9234`. One conflict: `configs/protocol_microbatch.yaml` → train's `eval.<model>` = infra's
fp32 probe value (both precisions) + infra's raw `eval_batch`/`max_pack` table; one train test updated to it. CPU 171 passed /
3 skipped; GPU (1 datalab.p, real sleep_edf) 3/3 passed (job 43898).

**2. Release** `d6056657c4519d41a9d801e63d1c66a037416671` (`$NAS_ROOT/releases/d605665…`; SHA256SUMS ok; staged in node cache).
Image `tsfm-798541bad544.sif` (sha256 verified, lock = repo). NAS HF cache verified for the 6 markov-2 models + timestral-123m;
roster revisions = NAS manifests. Denali checkenv line regenerated for this release. (aae2a8c was an earlier release, superseded.)

**3. Smoke** (chronos2-28m, ZS + 50 steps, head/LoRA/full, every budget per dataset, real runner+executor, k = 4; root `$NAS_ROOT/smoke_b`):
**33/33 datasets PASS**; 46 tasks completed; 1,893 done / 44 skipped_done / 1 diverged (ilinet head b512 m4, §4.3) / 0 failed;
contract check 0 issues (1,938 runs, 834 sidecars). Found two problems:
- ZS attempt race (packed cells all claim the shared ZS run → false `attempts_exhausted`). Fixed with your OK: `d605665`.
- **Chronos-2 full/LoRA not bit-reproducible** (memory-efficient SDPA backward). Your decision: accepted; documented in the freeze.
Kill-and-requeue (packed k = 4, job 43911): SIGTERM → restart → every run final; pre-kill DONEs unchanged; no tmp/dup left.
vs uninterrupted smoke: head 24/24, ZS 8/8 identical; full 12/24, LoRA 10/24 identical (rest = the Chronos-2 deviation).

**4. Bridge cells** (`bridge-m2b`, job 43910, A5000, k = 1): timestral-123m × {mitbih, electricity_h} × 3 methods × b4096 × s0–2:
6 cells, 30 + 4 ZS runs all ok, 0.69 GPU-h. Selected LR: elec full/head m0.25 (grid edge), lora m4; mitbih full m1, head m0.25, lora m4.

**5. Storage (M4)**: A7 estimate 0.625 TB ≤ 1.5 TB; 1.5× = 0.938 TB ≤ NAS free 1.71 TB (1.65 TB after smoke) → **pass**.

**6. Freeze tag** `freeze-training-m2-20261217` → `d605665` (message = `docs/FREEZE_TRAINING.md`, committed after, `0de2efb`).
Code hash d605665…; image sha256 798541bad544246f…c32b3; frozen manifest 8e32f540…1abc; roster.yaml bb74f8ae…2e62;
protocol-v6.md 27db18ed…e8b0; amendments bb84c454…1eda; research-plan-v6.md 26d7ed83…c77c525. Protocol table, revisions
and micro/eval-batch table in the doc.

**7. Grid** (release d605665; 6 models; 1,908 cells): per budget, k = 4 models and toto2-313m (k = 2) separately; four
`afterany` chains in order 4096 → 32768 → 512 → 64 (datalab.p %3 + %1 = 4 GPUs; low.p %2 + %1, --requeue).
Job IDs: datalab k4 43947/43948/43949/43950, datalab 313 43951/43953/43954/43955,
low k4 43956/43957/43958/43959, low 313 43960/43961/43962/43963 (also in `jobs/<name>/jobids.txt`).
Part 2 full FT (chronos2-28m, toto2-22m) first within each budget (bundle priority).
nar_pos + dysts (spec §11: in the fine-tuning grid; 144 cells, 20 GPU-h expected) appended to the chain ends:
`m2-synth` 43966 (datalab) / 43968 (low), `m2t313-synth` 43967 / 43969.

**Projection.** 2,052 cells; expected 300 GPU-h (worst 696; A7 cost model, packing applied). markov-2 is 5/8 GPUs busy with other users,
so ~3 GPUs now: **expected finish ≈ 12-21** (12-20 with 4 GPUs), worst ≈ 12-25. low.p elements start only when GPUs free up.

**8. Monitor**: `/loop` cron job 36de0083, every 15 min (session-only). First daily report: `docs/status/2026-12-17.md`.
Its first poll listed only historical alerts (infra E5 tests, requeue test, old smoke race); its 2027-05 projection uses
pre-grid throughput and will correct itself.

## Needs you
1. Push main + tag `freeze-training-m2-20261217`; tell train to merge main (schema fix, its run.py ZS change, test edit).
2. Train/infra follow-up for the accepted nondeterminism: tolerance for duplicate completions and lost-staging sidecar reruns
   (Chronos-2 full/LoRA will raise `.dup` alarms until then).
3. low.p elements may starve while the node is full; if the monitor shows them not started, move them with
   `submit resubmit <name> --partition datalab.p` once a datalab chain finishes (≤ 4 total).
4. Smoke outputs (`$NAS_ROOT/smoke`, `smoke_b`, `smoke_rq`, ~tens of GB) and `/scratch/ctadler/tsfm-local/lead_det*`: delete when you agree.
5. Denali models are not probed for eval batch (default 128) and the electricity_h low-LR edge persists (watch cap/LR-edge alerts).

**Update 12-17 05:31.** toto2-313m ran out of memory at k = 2 on real data: 10 runs, two processes at 10–12.5 GiB each on a 23.5 GiB A5000;
the probe's 6.4/9.2 GB peaks were too low. The k = 2 chains (43951, 43953–55, 43960–63, 43967, 43969) are cancelled and the
work is resubmitted at k = 1 (`m2t313k1-*`: datalab 43978–43982, low 43983–43987); frozen batch config unchanged. Total now about
323 GPU-h expected. The b4096 elements stuck on low.p (8–12) were moved to datalab.p as 43975; 43948 waits on 43947 and 43975.

**Update 12-17 09:20, low.p.** No low.p element started all day: markov-2 is in both partitions and datalab.p (tier 100)
gets every freed GPU first, so low.p waits as long as any datalab.p job is pending. All remaining low.p elements were cancelled
and resubmitted on datalab.p in budget order. Chains: k=4: 43948 → 44048 → 43949 → 44049 → 43950 → 44050 → 43966 → 44051 (%3);
toto2-313m: 43978 → 44052 → 43979 → 44053 → 43980 → 44054 → 43981 → 44055 → 43982 → 44056 (%1). A lead-session watcher
releases each next array early, using only the slots the current array's tail leaves free, so datalab.p stays ≤ 4.

**Update 12-17 15:01, toto2-313m OOM at k = 1.** Task 6 of `m2t313k1-b4096` (44052_6) ran out of memory on 5 runs: hierarchical_sales
head s1–s2 and ilinet LoRA at all three LRs. PyTorch held 22.5 GiB of live tensors in one process, and the cells after them
succeeded. So this is memory held across runs within a task (likely reference cycles not yet collected), not a batch-size
problem; it probably also caused the k = 2 OOMs. Resubmitted as 44125 (attempt 2, fresh process) in the toto2-313m chain
before 43979. **For train:** `gc.collect()` + `torch.cuda.empty_cache()` between runs in the executor would fix this (a code
change, so a new release; your call).

**Update 12-17 16:35, gc fix decision.** The fix is committed as 54525e7 (`gc.collect()` before `empty_cache()` after every run, with a test; suite 189 passed).
It is **not deployed**. A new release changes the code hash, so every run already finished under d605665 would read as unfinished.
Coen's decision: the grid stays on d605665, and toto2-313m tasks that run out of memory are resubmitted (failed runs only; finished
runs are skipped). The fix ships with the next release (Denali). The unused release dir `releases/54525e76…` exists on the NAS.
**Watcher fix 16:29.** A failed throttle update left 43950 at limit 1 (2 of 4 GPUs idle for about 25 min). Watcher v4 retries
failed updates and treats a failed `squeue` as unknown instead of ended.

**Update 12-17 19:35, Coen decisions.** Pushed main (to 53f98f4). Denali chronos3 ilinet parity misses (1-unit rounding flips) are
accepted as a recorded deviation, with a pre-rounding diagnostic. The moirai2 L1 slowness gets a device/GPU check before any data-gate
rerun: on CPU, predict costs the same per window as val_loss, so Denali's speed looks like CPU execution. Cleanup done (Coen OK):
`$NAS_ROOT/smoke`, `smoke_b`, `smoke_rq` (≈50 GB), the unused release `54525e76…`, and `/scratch/ctadler/tsfm-local/lead_det*`.
The smoke and determinism results stay summarized in FREEZE_TRAINING.md. Frozen release d605665 untouched.
