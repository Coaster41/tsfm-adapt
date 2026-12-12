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
- **Stop-gradient through AR feedback, for all models.** When a horizon needs more than one pass, the values fed back into the context are detached. These are the medians (TiRex, Timestral), the decile paths (Chronos) or the quantile tracks (Moirai-2). Each pass's own outputs still get the loss gradient. Forward values are unchanged, so ZS is exact.
  - Why: the adapters had drifted (TiRex detached, others didn't), which made the procedure, and the cost, model-dependent.
  - Detaching is the cheaper choice. For head-only it means no frozen-body activations are stored for later passes.
  - Toto decodes in 768-step blocks, so no feedback occurs at GIFT horizons ≤ 720. The 10S datasets' long term (H=900) would cross a block, and Toto's internal feedback there is not detached (it lives inside the library's cached decode). Fix that before running those configs.
- **Micro-batching on OOM.** The FT loop keeps effective batch 32 and halves the micro-batch (gradient accumulation) until a step fits. The final micro-batch is recorded per run (`train_micro_batch`). Same updates, more time; the time is counted.
- **Learning rates (timing runs only, one per method; not tuned):** head 1e-3, LoRA 3e-4, full 3e-5. The HP-trial search in the main grid replaces these.

## Cluster (added during the run)
- **Every job is pinned to `--nodelist=markov-2`.** `datalab.p` also contains datalab-gpu1, and the first CPU job plus one test `srun` landed there. Both failed in 0 s because `/srv/disk00` isn't mounted on that node, so nothing ran there.
- **Git remote switched to SSH** (`git@github.com:Coaster41/tsfm-adapt.git`). HTTPS had no credential helper; the SSH key works.
- **Yielded a GPU to your c2-repro eval.** At 02:24 your training job submitted `c2r_ev_BS4096_lr1e-4@20000` (43449, low.p, 1 GPU). It would have waited behind my higher-priority datalab.p worker for hours. So I cancelled my own *pending* Phase B worker (43447, nothing lost) and resubmitted it (43450) to start after both 43443 and 43449. Later c2r evals will still queue until a Phase B worker exits; workers exit when the Phase B queue is empty.
- **Library kernels are on; nothing is `torch.compile`d by us.** The system python3.12 has no `Python.h`, so at first Triton and inductor couldn't build launchers. Chronos-3 silently fell back to its slower non-fused attention (smoke run 1). `scripts/timing.sbatch` now exports `C_INCLUDE_PATH`/`CPLUS_INCLUDE_PATH` to a uv-managed 3.12 include dir. With that, the library-native Triton kernels (Chronos-3 fused q/k) build, and all Phase A/B timings use them. TiRex-2 still runs its compiled `ResidualBlock` eagerly (adapter swap, identical weights), and its sLSTM/mLSTM Triton kernels have no backward, so its training uses the torch paths. No model gets `torch.compile` from us, which keeps the comparison even.

## Models
Size cap: "a couple hundred million" read as ≤ ~350M. Chronos-3-base (473M) and -large (1.5B) are excluded. Toto-2.0-313m and TimesFM-3.0 (331M, the only TimesFM-3 size) are kept as the upper end and timed last. Toto-2 sizes 4m/22m/313m are the only public ones ≤ 350M (100m is gated or doesn't exist).

Shared adapter rule: `forward` re-implements each library's own zero-shot predict path in differentiable torch: its scaler, NaN handling, default patch size, and rollout. Each adapter was checked on CPU against the library's `predict`.

| Model (name) | Checkpoint | Params | Pretrained head? | Head (head-only FT trains) | LoRA targets (r=8) | ZS vs library |
|---|---|---|---|---|---|---|
| moirai2-11m | Salesforce/moirai-2.0-R-small | 11.4M | yes | `out_proj` residual MLP → 4 predict tokens × 9 quantiles × 16 steps (591K) | encoder q/k/v/out + FFN fc1/fc_gate/fc2, 6 layers (350K) | exact (0.0) at the same context; we use context 4000 like your GIFT run |
| moiraix-dec | uni2ts `moiraix_dec_cpm_0` (local) | 34.7M | yes | `out_proj` (854K), the same idea as the `spread_head` freeze in moiraix | same pattern, 8 layers (754K) | exact |
| tirex2-83m | NX-AI/TiRex-2 | 82.5M | yes | `output_patch_embedding` residual MLP → 32 steps × 9 quantiles (1.79M) | mLSTM `in_proj`/`out_proj` + SwiGLU FFN of all 12 blocks (701K). sLSTM gates are a custom `HeadwiseLinear`, so peft can't wrap them | exact |
| toto2-{4m,22m,313m} | Datadog/Toto-2.0-* | 4.1/21.9/312.7M | yes | `output_head` residual MLP → 32 steps × 9 quantiles (0.63/1.79/5.67M) | fused qkv `in_proj`, `out_proj`, SwiGLU fc1/fc2 in time+variate layers (0.13/0.39/3.15M) | exact, including cached block decoding |
| chronos2-{28m,120m} | autogluon/chronos-2-small, amazon/chronos-2 | 27.9/119.5M | yes | `output_patch_embedding` residual MLP → quantiles × 16 steps (1.58/3.65M) | time-attn q/k/v/o, group-attn v/o, FFN wi/wo (0.54/1.62M). Group-attn q/k are left out: with one series per group there's a single key, so their gradient is exactly 0 | exact (0.0) incl. >1024-step unroll |
| chronos3-{25m,46m,156m} | amazon/chronos-3-{tiny,mini,small} | 24.7/46.4/155.6M | yes | `output_patch_embedding` (3.76/5.27/8.69M); aggregation head and text/frame modules excluded | same pattern (0.29/0.54/1.62M) | exact with `cross_learning=False` (univariate protocol) |
| timesfm25-200m | google/timesfm-2.5-200m-pytorch | 231.3M | yes | `output_projection_point` + `output_projection_quantiles` (the 128×10 point/quantile head and the 1024×10 continuous-quantile head): 32.8M, i.e. head-only is not "small" for TimesFM-2.5 | attn `qkv_proj`/`out` + `ff0`/`ff1` of all 20 layers (2.05M) | exact, or float noise ≤1e-3 on values ~1e3 |
| timesfm3-331m | google/timesfm-3.0-pytorch | 330.7M | yes | `output_head` Linear 1280→64×9 (0.74M) | seq-attn q/k/v/out, var-attn v/out, ff0/ff1 (3.28M) | exact |
| timestral-{5m,28m,123m,209m} | mistralai/Timestral-* | 5.2/27.8/122.6/209.3M | yes | `head.projection` residual MLP → 32 × 21 monotone quantiles (0.79/1.88/3.79/4.94M) | wQKV/wO/gate of time+variate attention, SwiGLU w12/w3 (0.25/0.74/2.05/2.95M) | exact, including negation-averaging and block rollout |

Model-specific notes:
- **TiRex-2 long horizons (our extension).** The library caps the horizon at 320 and truncates with a warning. For H > 320 we roll out in 320-step blocks: append the detached median, then redo the library's trend detection and differencing. The first 320 steps equal the single pass exactly. GIFT medium/long horizons for TiRex-2 therefore use this rollout, not anything the authors validated.
- **TiRex-2 univariate dead weights.** About 44M of its 82.5M params (variate mixer and `combination`) never get a gradient on univariate data. Full FT is effectively 38M trainable.
- **Timestral cost.** Every forward runs twice (series and its negation; the library default), so step time is about 2× the backbone. Variate attention is an identity on univariate input.
- **Toto-2 is u-μP.** Its linears multiply by 1/√fan_in (readout 1/fan_in), so plain AdamW at a standard LR barely moves full FT: 1e-5 changed loss 54.1 → 52.8 in 20 steps on 22m, against 54.1 → 17.5 at 1e-3. Phase B therefore uses Toto LRs head 3e-3, LoRA 3e-4, full 3e-4 (`lr_override` in `configs/timing_ft.yaml`). The main grid's HP search must use a Toto-specific LR range, or the library's u-μP AdamW.
- **Moirai-2 decoding.** One pass gives 64 steps. Longer horizons use the library's quantile-expanding AR: each pass runs on a batch 9× larger, then `torch.quantile` over the 81 values. Expect long-H cost to blow up for Moirai-2.
- **Moirai-2 long-horizon memory is intrinsic.** Each 64-step AR pass re-runs the whole sequence (no KV cache) on the 9×-expanded batch, and backward keeps every pass. H=480 is about 72 full-sequence forwards per window: ~12 GB at batch 8 (ctx 2048), and OOM at H=720 even at batch 8. A cheaper but non-identical alternative for the main grid is to train only on the first 64 steps, or to use activation checkpointing per pass. That's a protocol decision for you, not made here.
- **TimesFM-2.5 config and decode.** Uses the README `ForecastConfig`: normalize inputs, continuous quantile head, flip invariance (2 passes per forward), infer positivity, fix quantile crossing. The library's KV-cached AR decode can't be backpropagated, so the adapter re-runs the causal stack on the extended sequence. Outputs are identical; training cost is higher than cached decoding. Max horizon is 1024.
- **TimesFM-3 NaN gradients (fixed).** The CPM RevIN refinement takes `sqrt` of a zero variance whenever a predicted patch is constant (padding, zero runs), which gives a 0/0 gradient. A backward hook on `output_head` maps those NaN gradients to 0; the true gradient there is 0. It runs symmetric averaging (2 passes per forward) and decodes in one pass, with no AR.
- **Chronos-3 inference extras.** Chronos-3's default predict does 4× context upsampling (when 4H ≤ 1024 and history ≤ 1024), symmetric averaging with the negated series, clip-at-0 and integer rounding. The adapter keeps them all; rounding is straight-through. So a training step costs 2–8× a plain forward. `cross_learning=False` is used, so each series is its own group (univariate protocol); the library default (True) gives different ZS numbers.
- **Chronos-3 head-only LR.** At lr 1e-3 the loss diverges in a single step (224 → 3443 on 25m). The quantile increments pass through softplus and then sinh, so head updates are amplified. Phase B uses head lr 1e-4 for Chronos-3 (`lr_override`).
- **Chronos-2 dropout.** Dropout 0.1 is active in train mode (including attention dropout); eval-mode ZS is exact.
- **Moirai NaN handling.** The library's `predict` (and your GIFT eval) zero-fills NaNs; we reproduce that.

## Phase B / C (added during the run)
- **Phase B worker order is dataset-major**, so a short night would cut datasets, not models (per your "cut datasets before models"). All 4 datasets finished.
- **Extra AutoARIMA workers.** The first job (43427) spent hours on ett1/15T (season 96). Hospital and us_births were queued behind it, so I submitted two more CPU-only jobs (43453/43454, `--only`) for them. The ett1 job was cancelled at close-out, unfinished, so no job is left in the queue; the report treats it as a lower bound.
- **Cost model: interpolate instead of fitting a line in L.**
  - Step and inference time are piecewise-linear through the measured Phase A settings. A global line, with Phase B rescaling, predicted the AR decoders badly: Moirai-2 per-step k was 4.4 or 0.15 depending on the fit.
  - Where batch 32 OOMs, the largest batch that fit is scaled to 32, matching what the FT loop's micro-batching runs.
- **Cost model: calibration by backtest.** Every Phase B run is re-predicted with its own window counts. Costs are multiplied by measured/predicted (1.10). Phase B's CPU-contended 'other' time is excluded and replaced by an explicit `run_overhead_s` (5 s, from the uncontended worker).
- **Validation and test time come from Phase A's clean ZS inference**, not from Phase B's `val_s`. The two agree on the uncontended worker, and Phase B's was inflated ~2.5× by CPU sharing on the other three.
- **Scenario assumptions (to revisit once datasets are chosen):**
  - mix: 60% short (512/48), 25% medium (2048/480), 15% long (4096/720)
  - 512 val windows per pass and 1000 test windows per run
  - 85% packing, one run per GPU

## Round 3 (2026-12-12, second unattended run)

### New adapters (A1)
- **Kairos: `kairos-23m` (mldi-lab/Kairos_23m, 23.0M) is the matched-tier checkpoint.** Released sizes: 10m, 23m, 50m (Apache-2.0, code github.com/foundation-model-research/Kairos @ 16eb4b9). 23m is the only one in 20–35M.
- **Kairos runs under transformers 5 via shims, not a second venv.** The authors pin transformers ~4.56; their vendored T5 stack needs 5 removed helpers (`find_pruneable_heads_and_indices`, `get_head_mask`, `invert_attention_mask`, ...) and list-valued `_tied_weights_keys`. Shimmed in `models/kairos.py` and the model built directly (eager attention). The clone at `/scratch/ctadler/src_ext/kairos` is untouched. Checked against the authors' code under transformers 4.56.2 in a CPU-only reference venv (`/scratch/ctadler/venvs/kairos-ref`): max abs diff 7.6e-6 on values ~50.
- **Kairos MoE router bias frozen.** The router's `Gate.forward` adds `update_bias_rate * load_error` to a bias buffer on every call, in eval mode and under no_grad. The authors' forecasts therefore depend on call history, and during FT the router would drift under every method (a buffer, so the frozen-param check would not see it). We set the rate to 0: stateless inference. Its effect on published GIFT numbers is measured in gate C4.
- **Kairos ZS path = the GIFT-Eval notebook:** NaN-pad/truncate to 2048, `generation=True, infer_is_positive=True, force_flip_invariance=True`. (The README's example passes `preserve_positivity`/`average_with_flipped_input`, which the model silently ignores via `**kwargs`; we follow the notebook that produced the leaderboard numbers.)
- **FlowState r1.1 is a quantile forecaster.** `quantile_outputs` (0.1..0.9) are the sorted decoder outputs; the point forecast is derived from them. So WQL is well defined and the model stays in.
- **FlowState ZS path = the GIFT wrapper** (granite-tsfm `notebooks/hfdemo/flowstate/gift_wrapper.py`): `scale_factor = get_fixed_factor(freq, domain)`, context cut to 4096/scale_factor, leading NaNs stripped per series (rows grouped by stripped length, like the wrapper's batching), positivity clamp. The scale factor is set per dataset through the new `ForecastAdapter.set_task(freq, domain)`. Custom datasets pass it explicitly.
- **FlowState head / LoRA.** Head = `model.decoder` (basis-coefficient Linear, 1.18M, 6.4%). LoRA = gated MLP `w1/w2/w3` + S5 `output_gate` of all 6 layers (270K). The S5 state matrices are raw Parameters that peft can't wrap, so they train only under full FT.
- **granite-tsfm and Kairos are on the venv path via `.pth` files** (clones at `/scratch/ctadler/src_ext`, commits recorded above). granite-tsfm needed `scikit-learn<1.8` and `deprecated`, now installed. dysts and wfdb were installed for the pilot data. python-dateutil went 4.0 → 2.9 as a dependency; tests still pass.

### Teacher forcing (A2)
- **Principle: TF keeps each model's inference graph and only swaps the fed-back predictions for the ground truth.** So for horizons that fit one pass, training is exactly the ZS path, unchanged from round 2. Only the rollout blocks see the truth. Implemented as `ForecastAdapter.forward_train(context, target, horizon)`. Val, test and ZS always use `forward` (library path).
- **Which models roll out at our horizons** (checked in code): Moirai-2 (>64), TimesFM-2.5 (>128), Kairos (>128), TiRex-2 (>320, our extension), Toto-2 (>768 only). Single-pass up to 1024: Chronos-2/3 (64 patches × 16), Timestral (1024 per shot), TimesFM-3 (non-AR decode), FlowState (CPM masking, nothing fed back), MoiraiX.
- **Causal models get one forward:** Moirai-2 and TimesFM-2.5 run one causal forward over context + true target patches and read the anchors the rollout reads (Moirai-2: `nc-1+4k` → 4 patches; TimesFM-2.5: `nc-1+4k` → 128-step median, quantile spread from `nc-1`).
  - Moirai-2's scaler sees the context only (target tokens keep `prediction_mask`), as in the first inference pass. Its rollout instead feeds 9 quantile tracks that also enter the scaler. So block k ≥ 1 is "true single track, context scaler" versus "81-value quantile mix, extended scaler".
- **Non-causal models get batched independent passes:** TiRex-2 (bidirectional xLSTM), Kairos (bidirectional encoder) and Toto-2's cross-block feedback. Pass k forecasts from context + truth[:k·block]; each pass is one batched forward with no sequential dependence.
- **Check:** feeding each rollout's own fed-back median as "truth" reproduces the rollout exactly for TimesFM-2.5, TiRex-2 and Kairos (per flip branch), and block 0 equals ZS for all (`tests/test_teacher_forcing.py`). Toto-2 (H > 768): ≤5e-4 relative for fully observed contexts.
- **Toto-2 library quirk (H > 768 only).** In the cached second block, the context's leading group ids (-1 for unobserved patches) are reused for the new tokens. So rows with leading NaN patches decode differently from an uncached pass (3.6% in the test). Irrelevant at GIFT horizons ≤ 720.

### FT protocol (B1, B4, B5)
- **Two checkpoints per run.**
  - `ft_effect` = best val over steps > 0. Patience counts from it, so the minimum run is eval_every × (patience + 1) = 300 steps at 50/5 (round 2's floor was 250).
  - `deployed` = best including step 0. It is either the ZS weights or the `ft_effect` checkpoint, so one extra test pass per run suffices.
- **Divergence is an explicit outcome.** A run diverges on a non-finite loss or grad norm, a non-finite val loss, or a train-loss EMA (β = 0.9) above 5× its value at step 10. Diverged runs are flagged (`diverged`, `diverge_reason`) and never selected.
- **Nested budgets.** One seeded, randomly ordered draw of min(32768, pool) windows per (dataset, data_seed = 0). Budget b = its first b windows, so budgets are nested and independent of the run seed. Datasets with pool < 4096 are rejected (`PoolTooSmall`).
- **What the seed controls:** `torch.manual_seed(seed)` before LoRA injection (LoRA A init), the DataLoader shuffle generator and dropout RNG.
- **DataLoader `num_workers=0`** is the default now. Windows are in-memory slices, and workers cost ~12 s startup per run under CPU contention in round 2.
- **New per-run fields:** head param share, LoRA-wrapped modules, dead params (trainable params whose grad stayed exactly zero over the first 5 steps), test IW80 (80% interval width / MASE scale) and coverage.
- **Moirai-2/MoiraiX leading-NaN handling changed (C4 parity).** A window's leading NaNs are the left padding of a short history. GIFT-Eval hands the library the short series itself; the library pads it with first-value copies (observed) and puts whole pad patches in sample 0. The adapter now does exactly that. The round-2 adapter put NaN patches in sample 0 but zero-filled the partly padded patch: 1–14% off on such rows. Now 7e-7 vs the library on the stripped series (`results/gates/c4_parity.md`). Calling the library on the NaN-padded window itself (it then attends to unobserved zeros) is kept as an info row only.
- **ZS parity (C4 part 1) passes for all 21 checkpoints at H = 48 and 480** (Toto-2 also 900), on CPU, against each library's own predict path: `scripts/check_zs_parity.py` → `results/gates/c4_parity.{md,json}`. Max relative diff 0 for most (same ops), 2.7e-7 for TimesFM-2.5 at H = 480 (re-run instead of KV cache). TiRex-2 is compared on its first 320 steps (the library truncates). Kairos with the authors' default router rate differs from the stateless version by up to 0.4% (H = 48) and 1.9% (H = 480) even on one fresh call: the bias moves between the flip branches and the rollout passes.
- **FlowState trains in fp32.** Its S5 scan uses complex tensors, which have no bf16 CUDA kernels, so autocast is disabled inside the adapter. The library's predict is fp32 too. Cost: FlowState steps are not bf16 (re-timed in Phase A/B with this setting).
- **Kairos: the library's "no NaN in quantile output" assertion becomes a NaN forecast.** It only fires once fine-tuned weights have blown up (full FT at high LR in the range test). The loop then records divergence instead of the job crashing.

### LR rule (B2)
- **Range test on m4_hourly short (ctx 512, nested 4096 windows), not on a pilot dataset**, so the grid is not tuned on the data it is evaluated on. 140 AdamW steps, exponential 1e-6 → 10 (20 steps/decade), batch 32, bf16, clip 1.0, same trainable set and loss as the FT loop.
- **Sweep extended from 1e-1 to 10** after the first run (`results/r3/lrrange_v1_lrmax0.1/`): 10 (model, method) pairs (Toto-2 all methods, Kairos head/LoRA, Moirai-2/TimesFM-3 head, timestral-28m LoRA) had not diverged by 1e-1. Same per-decade density, so steps up to 1e-1 see the same LRs.
- **Divergence = EMA(0.9, bias-corrected) > 1.5× its running minimum (not 4×), or a non-finite loss/grad.** The pinball loss is bounded on this data: a destroyed model scores only ~4–5× the pretrained loss (Toto-2 peaks at 3.5×). So 4× fired 1–2 decades after training had clearly started to hurt (Chronos-2-28m full: EMA doubled at 1e-3, the 4× point was 1.1e-2) or not at all. 1.5× is well above the EMA's batch noise (±10%). It is recomputed from the stored traces (`scripts/make_lr_grid.py`, `lr_div_from_trace`); no rerun was needed, since a lower factor only moves the divergence step earlier.
- **Rule: centre = lr_div / 10, grid = centre × {1/4, 1, 4}**, identical for every (model, method), written to `configs/lr_grid.yaml` by `scripts/make_lr_grid.py` (no hand edits). All 55 pairs diverge within the sweep. Toto-2 gets ~30× larger LRs than the others (full: centre 0.01–0.02). This is consistent with u-µP: its weights are unit scale and `unit_scaling.Linear` applies 1/√fan_in in the forward, so an Adam step of 0.01 corresponds to ~0.01/√fan_in ≈ 4e-4 in standard parametrisation (round 2 hand-picked 3e-4). C6 checks the rule empirically.

### Gate C1 audit method
- **LoRA-A tensors have exactly zero gradient before the first step** (B is initialised to zero), so "every trainable param gets a nonzero gradient" is checked on |grad| summed over 3 eval-mode batches *plus* the 20 training steps.
- **Merged-LoRA check accounts for the base layer's forward scale.** Toto-2's `uu.Linear` computes k·xWᵀ with k = 1/√fan_in. peft's `merge()` assumes k = 1 and was 17% off. The audit measures k per layer (probe with the identity) and adds ΔW/k; then the merged model reproduces the adapter forward (2e-6 relative). Our Toto-2 LoRA is a standard low-rank additive update in the forward (unscaled by k): valid, but its effective delta scale differs from a u-µP-consistent one. The per-(model, method) LR range absorbs this.
- **N-BEATS structural zero-grad params:** neuralforecast's `loss.quantiles` (MQLoss stores its levels as a Parameter; we use our own loss) and the last block's backcast basis (feeds nothing).

### A6 / A7
- **A6 storage:** bf16 full-FT delta of the largest model (timesfm3-331m, 662 MB), `torch.save` + fsync, 3 repeats: local /scratch 1.6 s (426 MB/s), datalab NAS `/extra/datalab_scratch0/ctadler` (NFS) 2.7 s (246 MB/s); reads 0.8 s / 2.1 s (`results/r3/storage_io.json`). Negligible next to a run (minutes). 18 models × 25 datasets × 4 budgets × 3 methods × 5 runs of deltas at this size would be ~2.7 TB, but most models are 10–100× smaller. Only the deployed delta per cell needs keeping.
- **A7 AutoARIMA caps:** at most 100 seeded test windows per dataset (`ARIMA_MAX_WINDOWS`). For seasonal periods > 24 (sub-hourly data) use MSTL (STL at the native period + non-seasonal AutoARIMA on the remainder) instead of a seasonal AutoARIMA. Any fit failure falls back to seasonal naive with empirical quantiles, and every row records which method ran (`arima_methods`). ett1/15T medium: 1.2 s/window median (was > 36 core-min/window, not finished in 4.8 h).

### Pilot datasets (D) — `scripts/make_pilot_data.py`, data under /scratch/ctadler/tsfm-adapt-data/pilot (not committed)
- **Context 512 for every pilot dataset.** It is the shortest context all 18 models accept natively and the one the LR rule was set at.
- **Positive control `nar_pos`:** u_t = 1.5·tanh(v·tanh(W[u_{t−1..t−24}] + b)) + 0.3·ε, with W ~ N(0, 2.5²/24) (32 hidden units) fixed by seed 0, plus a per-series sinusoid of period 24 and per-series level/amplitude. 64 series × 4000, freq H, H = 48 (GIFT short for hourly), season 24, FlowState sf 1.0. Parameters were picked so the process is clearly learnable from context: the MC oracle (2000 paths of the true process) reaches **MASE 0.279 / WQL 0.065 / 80% coverage 0.80** on the test windows, against seasonal naive's MASE 0.82. The oracle metrics are stored in the dataset meta (`oracle_test`): this is the noise floor.
- **OOD synthetic `dysts`:** 8 ODE systems (Lorenz, Rossler, Thomas, Halvorsen, Chen, LorenzStenflo, HindmarshRose, SprottB) × 4 perturbed initial conditions, 24 points per dominant period, the first 600 points dropped as transient, each state component a series: 100 series × 3000. Labelled freq H with H = 48 (2 dominant periods). Season 1 for MASE, because the periods are only approximate. FlowState sf 1.0. dysts 1.0 dropped delay equations (Mackey-Glass), so only ODEs are used.
- **OOD real `ecg`:** MIT-BIH Arrhythmia (PhysioNet, ODC-By 1.0, 48 records, channel 0 = MLII except where the record differs). FIR decimation 360 → 60 Hz, each 30-min record split into six 5-min series: 288 series × 18000. H = 60 (1 s, ≈ one beat), labelled freq "S" (GIFT's short horizon for second-level data is 60). Season 1 for MASE (heart rate varies). FlowState sf = 24/60 = 0.4 (its base season is 24; one beat ≈ 60 steps). Splitting a record into series means a later chunk's training windows postdate an earlier chunk's test windows from the same patient. This is accepted, because each chunk's own train split already contains that patient's beat morphology.
- **Negative control:** GIFT-Eval electricity/H short (H = 48), ctx 512.
- Pools (stride-1, before the 32768 cap): nar_pos 194,624; dysts 223,300; ecg 4,458,528. All ≥ 32768, so budget 32768 is exact everywhere.
