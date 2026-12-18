# Training-protocol freeze (amendment M10 "early start"), markov-2 grid

Tag **`freeze-training-m2-20261217`** on commit `d6056657c4519d41a9d801e63d1c66a037416671` (= release
`$NAS_ROOT/releases/d6056657c4519d41a9d801e63d1c66a037416671/`, the code hash of every markov-2 grid run).
The rest of the protocol (analysis, Denali hardware table) freezes on 12-18 as planned. This file is committed after
the tag (docs are not part of a release), so the tag message carries the same content.

## Code, image, data
| Item | Value |
|---|---|
| Code hash (git sha = release) | `d6056657c4519d41a9d801e63d1c66a037416671` |
| Image | `envs/tsfm-798541bad544.sif`, sha256 `798541bad544246f69d66ae744c0a3973b9610304fac4e04e75d00ec906c32b3` (lock = `container/requirements.lock`) |
| Frozen-tables manifest (`data/frozen_manifest.json`) | sha256 `8e32f5403af6b1286e8d7bad06018056af713ea04b6417e804e6e28d6d7c1abc` (33 datasets; table manifests schema 1) |
| `data/datasets.csv` | sha256 `ee2e74951818aff7a98953924bb5675b740f3d86d55e79ceb675462490dac932` |
| `configs/roster.yaml` | sha256 `bb74f8ae468af3a3d3dfe1c06b99845337a2d230c08792355a94905e25cc2e62` |
| `configs/protocol_microbatch.yaml` | sha256 `7306a6acec0540d48e22cd827cf5ab63a0614ce88e97cefb97d7e24e62f78011` |
| `configs/protocol_lr_extra.yaml` / `protocol_tasks.yaml` | `784f44a3…ce78a` / `c48536c5…0ba67` |
| `docs/protocol-v6.md` | sha256 `27db18edf730ca2f822d051821da801eb17f532b4631b0b4dfe39d885bd2e8b0` |
| `docs/protocol-v6.2-amendments.md` | sha256 `bb84c4542b3883a30d01d4c9cf8eaf9d19c32dc5f7a05baeeaf1fd1c51b61eda` |
| `docs/research-plan-v6.md` | sha256 `26d7ed83d4b63c188152e13b90508a182f9debf47b86e3f80eb50c560b77c525` |

## Protocol table (`contracts.runspec.PROTOCOL_ROWS`, M1)
| Budget | LR multipliers | Step cap | Eval | Patience | Runs/cell |
|---|---|---|---|---|---|
| 64 | m0.0625, m0.25, m1, m4 | 2,000 | every 25 + 2, 5, 10, 15, 20 | 6 | 6 |
| 512 | m0.0625, m0.25, m1, m4 | 2,000 | every 25 + 5, 10, 15, 20 | 6 | 6 |
| 4096 | m0.25, m1, m4 | 2,000 | every 25 | 6 | 5 |
| 32768 | m0.25, m1, m4 | 5,000 | every 25 | 6 | 5 |
Hold-out datasets: 4096 only. Batch 32, AdamW wd 0, clip 1.0, bf16 (FlowState fp32, Kairos full FT fp32), loss M2.

## Roster revisions (`configs/roster.yaml`; markov-2 models in bold)
**chronos2-28m** ddec0131 · **chronos2-120m** 29ec3766 · **chronos2-synth** 3607918a · chronos3-25m 2e83f149 ·
chronos3-46m 5cb6b99d · chronos3-156m 807c0396 · **toto2-4m** 8306a980 · **toto2-22m** 685e4ae3 · **toto2-313m** a7bab288 ·
timestral-5m bdd20cfc · timestral-28m 49b26409 · timestral-123m 5a147287 (bridge) · timestral-209m 9874d252 ·
flowstate-r1.1 b80e0f1b · moirai2-11m 30f43ff0 · kairos-23m 5123edcc · tirex2-83m 35263617 · timesfm25-200m 1d952420 ·
timesfm3-331m 297aa8f8. Full 40-hex revisions in `configs/roster.yaml`; NAS `hf_cache/manifests/` match (verified 12-17).

## Micro-batch / evaluation batch (`configs/protocol_microbatch.yaml`, A5000 probe 12-17, C 2048 / H 60)
Training micro-batch 32 everywhere. Evaluation batch used (`eval.<model>`) = probe value at fp32, for both precisions.
| Model | eval batch used | probe bf16 / fp32 | max_pack (k) |
|---|---|---|---|
| chronos2-28m | 256 | 512 / 256 | 4 |
| chronos2-120m | 256 | 256 / 256 | 4 |
| chronos2-synth | 256 | 256 / 256 (probed as 120m) | 4 |
| toto2-4m | 1024 | 1024 / 1024 | 4 |
| toto2-22m | 512 | 1024 / 512 | 4 |
| toto2-313m | 512 | 1024 / 512 | **2** |
| flowstate-r1.1 | 32 | fixed (M10) | 1 |
| other (Denali, unprobed) | 128 (default) | Pro 6000 probe pending | — |

## Changes since the M10 merge that are in this freeze
- `TABLES_SCHEMA_VERSION = 1` for processed/frozen manifests (`0f31b85`); run outputs stay schema 2.
- Merges of infra (`2acbb35`) and train (`14b9234`); `protocol_microbatch.yaml` merged as above.
- Shared ZS runs wait ≤ 15 min for a concurrent claimant's DONE before `attempts_exhausted` (`d605665`, found in smoke).
- `runner/train_smoke_executor.py` (smoke only; not used by grid jobs).

## Known deviation, accepted by Coen 12-17: training is not bit-reproducible for Chronos-2
Smoke on releases aae2a8c and d605665 (same cells; d605665 only adds the ZS wait) gave different outputs for 220 of
541 runs, all Chronos-2 full/LoRA: step-0 loss, sampled indices, train ids and config hash were identical; validation
losses differed from step 25 at the 4th-5th significant digit. Cause: the memory-efficient SDPA backward is
nondeterministic (the math kernel is forced only for Chronos-3, per spec). Head-only, ZS and Toto-2 runs were
bit-identical. Diagnosis (job 43919, azure_vm_2019 b4096 full, 150 steps): `torch.use_deterministic_algorithms(True)`
or the math kernel would make chronos2-28m/120m bit-identical; **not adopted**. Consequences, to be handled in code
by train/infra with a tolerance (follow-up, not in this freeze): duplicate completions of Chronos-2 full/LoRA runs
differ (`.dup-*` kept + alarm), the lost-staging sidecar rerun cannot match its DONE bit-for-bit, and the §13
"packed vs unpacked / duplicates bit-identical" checks hold only for head, ZS and Toto-2.

## Bridge cells, markov-2 half (submission `bridge-m2b`, job 43910, release d605665, A5000, k = 1)
timestral-123m × {mitbih, electricity_h} × {head, lora, full} × b4096 × seeds 0-2: 6 cells, 30 training + 4 ZS runs,
all status ok, 0.69 GPU-h. Outputs in `$NAS_ROOT/results/runs/timestral-123m/`.

## Smoke on this release (status/validation only)
- `smoke-c28b` + `smoke-c28c` (jobs 43908, 43937, 43915; root `$NAS_ROOT/smoke_b`): chronos2-28m, all 33 datasets, every
  budget each dataset runs (hold-out 4096 only), head/LoRA/full, ZS + 50 training steps, real runner + executor, k = 4:
  **33/33 pass**; 46 tasks completed; runs 1,893 done, 44 skipped_done, 1 diverged (ilinet head b512 m4, §4.3 rule), 0 failed,
  0 attempts_exhausted.
- Contract check (`finetune.check_outputs`) on smoke_b: 0 issues (834 sidecars, 77 heartbeats).
- Kill-and-requeue (`rqtest-c28b`, job 43911, packed k = 4, `scontrol requeue` after 4 DONE): both slots got SIGTERM and
  restarted (r1 completed, every run final); the 4 pre-kill DONE files are unchanged; no temp/dup dirs left. Against
  smoke_b: head 24/24, ZS 8/8 bit-identical; full 12/24 and LoRA 10/24 bit-identical (the rest: the Chronos-2 deviation above).

---

## Addendum (12-18, below the frozen section; the markov-2 rows above are unchanged): Denali image split
Accepted by Coen 12-18 ("fine with different pytorch images ... as long as base logic is the same"). Denali
submissions take `envs/CURRENT.denali`; markov-2 keeps `envs/CURRENT` (`bundles.current_image`; markov-2
`make`/`cmd` lines checked byte-identical before and after, test `test_image_split_denali_pointer`).

| Item | Denali value |
|---|---|
| Image | `envs/tsfm-ea511d14fe78.sif`, sha256 `ea511d14fe785279c8e5014530bf6e20f11056ace440804527826da9f32971ec` |
| Lock | `container/requirements.denali.lock` = the frozen lock with **only** `nvidia-cublas` 13.4.1.3 -> 13.11.0.59 (`container/denali_lock.py`, tested); torch 2.15.0+cu132 and all else as frozen |
| Env | `CUBLAS_WORKSPACE_CONFIG=:32768:2` (Denali only, `configs/cluster/denali.env`; markov-2 keeps `:4096:8`) |
| Why | Chronos-3 head training at C 2048 faulted inside cuBLAS on the RTX PRO 6000 (sm_120) after the first model in a process; tirex2 needed the larger workspace. Details: `docs/DENALI_GPU_NOTES.md` |

Consequence: Denali GEMMs may round differently from markov-2 (different cuBLAS kernels / workspace); the code path and
protocol are identical. Submissions written before the switch keep their recorded image on resubmit.

### Denali deviation: Chronos-3 parity on ilinet C 512 (accepted by Coen 12-18)
Gate G-parity criterion `run_forecast_rel_p99 <= 0.05` (bf16 on the Pro 6000 vs fp32 on CPU) is unchanged and still
fails for chronos3 on ilinet C 512 / H 8 (n = 174 validation windows, 131 of them all-integer). Diagnostic beside the
criterion (gates `dn-gates-31598e1-pardiag`, job 214590, image `tsfm-ea511d14fe78.sif`):

| Model | p99 (gated) | p99 before integer rounding | windows over 0.05 | of which exact 1-unit rounding flips |
|---|---|---|---|---|
| chronos3-25m | 0.056 | 0.019 | 2 | 2 |
| chronos3-46m | 0.088 | 0.031 | 6 | 5 (one window 0.086 before rounding) |
| chronos3-156m | 0.051 | 0.017 | 2 | 2 |

C 2048 / H 48 passes for all three; fp32 forecast parity <= 0.0006 and validation-loss parity <= 0.0004 everywhere.
The misses come from the Chronos-3 adapter rounding all-integer series: bf16 rounding moves a few small counts by one
unit. Recorded as a Denali deviation (bf16 rounding), not a code difference. Confirmed unchanged in the full clean gates
`dn-gates-f12296f` (job 214748, 12-18).

### Gate artefact (not a Denali deviation): Moirai-2 parity on ilinet C 512 (lead, 12-18)
G-parity fails for moirai2-11m on ilinet C 512 / H 8 with `run_forecast_rel_p99` 0.208 (max 1.60), 2 of 174 windows
over 0.05 (gates 214270 and 214748, identical). Both windows have one observed point of history (511 leading NaN) and a
reference forecast max |q| of about 1e-6, so the per-window scale s_w is about 1e-6 and bf16 noise reads as a relative
error above 1. The other windows: full-history p99 0.013. fp32 forecast parity 1.7e-4, validation-loss parity 0.0025
(tolerance 0.02); C 2048 / H 48 passes. The same comparison on markov-2's CPU (bf16 vs fp32 `predict`, same 174
windows) gives p99 0.229 and the same max 1.6026, so it is hardware-independent: a property of the metric on near-zero
forecasts, not a cluster difference. The criterion is not changed after seeing results (as for Chronos-3); no code change.
