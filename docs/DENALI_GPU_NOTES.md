# Denali GPU notes (RTX PRO 6000 Blackwell, sm_120)

Denali-only settings and findings from the STEP 1 gates. The markov-2 training freeze (docs/FREEZE_TRAINING.md,
release d605665) is unchanged by anything here.

## cuBLAS workspace: `CUBLAS_WORKSPACE_CONFIG=:32768:2` on Denali (2026-12-18)
- `finetune/run.py` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` (8 x 4 MiB) with `setdefault`, before CUDA init, for
  deterministic cuBLAS. markov-2 (A5000) keeps it.
- On Denali, tirex2-83m crashed with `cudaErrorIllegalAddress` (asynchronous; reported in the sLSTM pointwise ops)
  in the determinism gate and in the runner's head cell (gate 214270_11). Under `CUDA_LAUNCH_BLOCKING=1` it passed
  (214360). With `:32768:2` (2 x 32 MiB, torch's own default size on Hopper and newer) and normal launches every part
  passed, and determinism (head / LoRA / full) was bit-identical (214366).
- So `configs/cluster/denali.env` sets `CUBLAS_WORKSPACE_CONFIG=:32768:2` (a value set at submit time wins);
  `grid_job.sh` and `denali_gates.sh` pass it through `--cleanenv`.

## chronos3: cuBLAS bf16 batched GEMM fault at C 2048 (open)
- Timing gate, head, C 2048 (electricity_h), bf16, train mode (SDPA math kernel): `cudaErrorIllegalAddress`;
  under `CUDA_LAUNCH_BLOCKING=1` `CUBLAS_STATUS_INTERNAL_ERROR` in `cublasGemmStridedBatchedEx` (bf16). Not fixed
  by the 32 MiB workspace (214366). C 512 (every row upsampled) and the runner's ilinet cells pass.
- The failing batches mix plain rows with a single upsampled row (a B = 1 sub-batch); group attention runs
  m = n = 1 bmm. Diagnostic: gate part `variants` (dn-gates-d76409b-c3var).

## Chronos-3: cuBLAS faults after the first model in a process (2026-12-18)

Gates 214406, 214414 and 214517 (denali-1; the earlier timing failures were on denali-1/2/3):

- Chronos-3 **head** training at **C 2048** faults inside cuBLAS bf16 GEMMs (an `nn.Linear` of the encoder:
  `cudaErrorIllegalAddress`, or `CUBLAS_STATUS_INTERNAL_ERROR` in `cublasGemmEx`) whenever it is **not the first
  model loaded in the process**: after head, LoRA or full at C 512, or after head at C 2048 itself.
  As the first model in the process the same rows on the same windows pass (head, LoRA and full at C 2048).
- With `PYTORCH_NO_CUDA_MEMORY_CACHING=1` and `CUDA_LAUNCH_BLOCKING=1` the fault is in the GEMM itself, on memory
  freshly allocated by the driver: no earlier out-of-bounds write.
- Not fixed by cuBLASLt (`preferred_blas_library`), by turning off bf16 reduced-precision reduction, by
  `torch.cuda.empty_cache()` on/off/synced, or by the larger cuBLAS workspace (which fixed tirex2).
- Not one bad GPU: three nodes. Not Chronos-3's Triton kernel or fused norms: those run only with grad off.
- Production packs several cells per process (`TSFM_PACK=1`), so the grid would hit it.

Fix under test: a **Denali-only image** with the newer cuBLAS (13.4.1.3 -> 13.11.0.59). Torch (2.15.0), the code
and every other package are unchanged: `container/denali_lock.py` writes `requirements.denali.lock`, which
differs from the validated lock in `nvidia-cublas` only (tested), and `container/build.sh --publish-side`
publishes it without touching `envs/CURRENT`, so markov-2 is unaffected. Next fallback: torch 2.16.0.

The Chronos-3 parity misses on ilinet C 512 are tolerance misses, not crashes: on the cuBLAS 13.11 image (gates 214528, 214590) all three sizes pass probe/determinism/timing, and the ilinet bf16 misses are integer-rounding flips. Accepted by Coen 12-18 as a Denali deviation; evidence in docs/FREEZE_TRAINING.md (Denali addendum).

## Host memory: page faults stall in huge-page compaction (2026-12-18)

The moirai2 zs_l1 runs of data gates 214270_14/16 took 20-33 min each (cost model: ~1 min) and the tasks hit the 2 h
limit. Probes 214593-214705 (`gates l1probe`, denali-1/2):

- GPU fine: weights/buffers on cuda, predict 0.05-0.09 ms/window.
- Window assembly (`WindowSource.pool`, numpy) 1-6 ms/window for C 2048 datasets (markov-2 ~0.004), even with the
  values in RAM; C 512 datasets fast. Not I/O (np.load from the ZFS node cache 0.65 s), not CPU throttling
  (16 threads = 16 CPUs).
- Page faults: a 32 MiB `np.full` took 5-11 s (~0.6 ms per fault; markov-2 3.5 ms in total). vmstat around it:
  `compact_stall` = `compact_fail`, 0 successes, `thp_fault_fallback` > 0; node 0 has no free blocks >= 1 MiB
  (buddyinfo). numpy madvises huge pages for large arrays and THP defrag is `madvise`, so each such fault tries
  direct compaction on fragmented memory and fails. A C 2048 chunk (4096 x 2048 float32) is exactly 32 MiB, glibc's
  largest mmap threshold, so every chunk is fresh memory.
- boom window assembly per child process: default 1.18 ms/window; `NUMPY_MADVISE_HUGEPAGE=0` 0.035; glibc heap
  reuse 0.0025 (0.89 in an earlier run: depends on node state); both 0.026.

Fix (denali.env, guarded in grid_job.sh like the cuBLAS workspace; markov-2 unchanged): `NUMPY_MADVISE_HUGEPAGE=0`,
`MALLOC_MMAP_THRESHOLD_=MALLOC_TRIM_THRESHOLD_=1073741824`. Memory behaviour only, identical results.
