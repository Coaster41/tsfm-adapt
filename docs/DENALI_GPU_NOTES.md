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
