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

## Cluster (added during the run)
- **Every job is pinned to `--nodelist=markov-2`.** `datalab.p` also contains datalab-gpu1, and the first CPU job plus one test `srun` landed there. Both failed in 0 s because `/srv/disk00` isn't mounted on that node, so nothing ran there.
- **Git remote switched to SSH** (`git@github.com:Coaster41/tsfm-adapt.git`). HTTPS had no credential helper; the SSH key works.
- **No `torch.compile` anywhere.** Inductor can't build on markov-2: `Python.h` is missing for the system python3.12. All timings are eager. TiRex-2 applies `torch.compile` to its `ResidualBlock`, and the adapter swaps those blocks for an eager subclass with identical weights. If compile is enabled later, every model should get it so the comparison stays fair.

## Models
Size cap: "a couple hundred million" read as ≤ ~350M. Chronos-3-base (473M) and -large (1.5B) are excluded. Toto-2.0-313m and TimesFM-3.0 (331M, the only TimesFM-3 size) are kept as the upper end and timed last. Toto-2 sizes 4m/22m/313m are the only public ones ≤ 350M (100m is gated or doesn't exist).

Shared adapter rule: `forward` re-implements each library's own zero-shot predict path in differentiable torch: its scaler, NaN handling, default patch size, and rollout. Each adapter was checked on CPU against the library's `predict`.

| Model (name) | Checkpoint | Params | Pretrained head? | Head (head-only FT trains) | LoRA targets (r=8) | ZS vs library |
|---|---|---|---|---|---|---|
| moirai2-11m | Salesforce/moirai-2.0-R-small | 11.4M | yes | `out_proj` residual MLP → 4 predict tokens × 9 quantiles × 16 steps (591K) | encoder q/k/v/out + FFN fc1/fc_gate/fc2, 6 layers (350K) | exact (0.0) at the same context; we use context 4000 like your GIFT run |
| moiraix-dec | uni2ts `moiraix_dec_cpm_0` (local) | 34.7M | yes | `out_proj` (854K), the same idea as the `spread_head` freeze in moiraix | same pattern, 8 layers (754K) | exact |
| tirex2-83m | NX-AI/TiRex-2 | 82.5M | yes | `output_patch_embedding` residual MLP → 32 steps × 9 quantiles (1.79M) | mLSTM `in_proj`/`out_proj` + SwiGLU FFN of all 12 blocks (701K). sLSTM gates are a custom `HeadwiseLinear`, so peft can't wrap them | exact |
| toto2-{4m,22m,313m} | Datadog/Toto-2.0-* | 4.1/21.9/312.7M | yes | `output_head` residual MLP → 32 steps × 9 quantiles (0.63/1.79/5.67M) | fused qkv `in_proj`, `out_proj`, SwiGLU fc1/fc2 in time+variate layers (0.13/0.39/3.15M) | exact, including cached block decoding |
| timestral-{5m,28m,123m,209m} | mistralai/Timestral-* | 5.2/27.8/122.6/209.3M | yes | `head.projection` residual MLP → 32 × 21 monotone quantiles (0.79/1.88/3.79/4.94M) | wQKV/wO/gate of time+variate attention, SwiGLU w12/w3 (0.25/0.74/2.05/2.95M) | exact, including negation-averaging and block rollout |

Model-specific notes:
- **TiRex-2 long horizons (our extension).** The library caps the horizon at 320 and truncates with a warning. For H > 320 we roll out in 320-step blocks: append the detached median, then redo the library's trend detection and differencing. The first 320 steps equal the single pass exactly. GIFT medium/long horizons for TiRex-2 therefore use this rollout, not anything the authors validated.
- **TiRex-2 univariate dead weights.** About 44M of its 82.5M params (variate mixer and `combination`) never get a gradient on univariate data. Full FT is effectively 38M trainable.
- **Timestral cost.** Every forward runs twice (series and its negation; the library default), so step time is about 2× the backbone. Variate attention is an identity on univariate input.
- **Toto-2 is u-μP.** Its linears multiply by 1/√fan_in (readout 1/fan_in), so plain AdamW at a standard LR barely moves full FT: 1e-5 changed loss 54.1 → 52.8 in 20 steps on 22m, against 54.1 → 17.5 at 1e-3. Phase B therefore uses Toto LRs head 3e-3, LoRA 3e-4, full 3e-4 (`lr_override` in `configs/timing_ft.yaml`). The main grid's HP search must use a Toto-specific LR range, or the library's u-μP AdamW.
- **Moirai-2 decoding.** One pass gives 64 steps. Longer horizons use the library's quantile-expanding AR: each pass runs on a batch 9× larger, then `torch.quantile` over the 81 values. Expect long-H cost to blow up for Moirai-2.
- **Moirai NaN handling.** The library's `predict` (and your GIFT eval) zero-fills NaNs; we reproduce that.
