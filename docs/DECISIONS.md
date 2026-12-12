# Decisions log

Decisions made during the unattended timing run (2026-12-12). Each has a short rationale. Open to revision.

## Cluster usage
- **4 GPUs, not 8.** At start, GPUs 1, 2, 5 and 6 were held by your own c2-repro jobs (43414/43415, `low.p`, 2 GPUs each). `datalab.p` has PriorityTier 100 and `low.p` uses PreemptMode=REQUEUE. So any datalab.p GPU request beyond the 4 free GPUs would requeue those ~5 h-old runs. That counts as destructive, so all timing jobs run as a fixed pool of ≤4 single-GPU workers (`--array=0-3`). No pending datalab.p job ever exceeds the free capacity.
- **Adapter development is CPU-only.** It runs on markov-2 without Slurm, with 8 threads, `CUDA_VISIBLE_DEVICES=""`. Every GPU touch goes through `sbatch`/`srun --gres`.
- **Venv at `/scratch/ctadler/venvs/tsfm-adapt`** (py3.12, torch 2.15.0+cu132). Toto-2 needs py≥3.12. No existing venv had a compatible stack (see EXISTING_CODE.md). `/srv/disk00` is 91% full, so the venv lives on `/scratch`. Local uni2ts (Moirai-2, MoiraiX) is put on the path with a `.pth` file. It is not installed, so nothing is written into that repo.

## Data protocol
- **Splits follow GIFT-Eval.**
  - Test is the last `windows × H` points, with the GIFT-Eval window count and H for each term. So ZS numbers are comparable to the leaderboard.
  - Validation is `val_windows` non-overlapping H-blocks right before test (default: same count as test). It is subsampled (seeded) to ≤512 windows for cost.
  - Train is everything before validation.
- **Training windows.** Stride 1; the target lies fully in the train region. The context is left-padded with NaN when history is short. A window needs ≥ min(context, H) observed context points.
- **Budget sampling.** A budget is a uniform random draw without replacement from the dataset's pool of all valid windows, seeded. When budget > pool, the whole pool is used and `budget_effective` is recorded.
  - Alternative: "most recent N windows". It was rejected because it confounds budget with recency.
  - The original break-even code's fraction sampling couldn't be checked (code not found, see EXISTING_CODE.md).
- **Univariate.** Multivariate GIFT configs are split into one series per variate, like gift-eval's `to_univariate=True`.

## FT protocol
- **Loss: pinball loss over each model's own quantile levels.** Each window's loss is divided by mean abs(context). All candidate models are natively quantile forecasters, so this is (close to) every model's own pretraining objective. Models still see raw values and apply their own scaler, so the ZS path is untouched.
- **Shared loop for all methods.**
  - AdamW, wd 0, grad-clip 1.0, bf16 autocast.
  - Batch 32, max 2000 steps.
  - Validation at step 0 (ZS) and every 50 steps; patience 5 evaluations; best weights restored.
  - Methods differ only in which parameters train (`finetune/methods.py`).
- **LoRA.** Rank 8, alpha 16, no dropout, on the body's attention + MLP linears. Embedding and head are frozen. Implemented with `peft.inject_adapter_in_model`, so the same code works on every architecture.
- **Learning rates (timing runs only, one per method; not tuned):** head 1e-3, LoRA 3e-4, full 3e-5. The HP-trial search in the main grid replaces these.

## Models
(Filled in as adapters land: checkpoint choice, head definition, LoRA targets.)
