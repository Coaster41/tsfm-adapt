# Existing code map (surveyed 2026-12-12)

What exists under `/srv/disk00/ctadler/` that this repo reuses, imports, or deliberately does not.

## The earlier break-even / LoRA FT code: not found on markov-2

The 5 models × ~30 datasets × fractions × seeds code wasn't found. I searched every repo under `/srv/disk00/ctadler`, `/srv/disk00/shared`, `~`, and git logs on all branches for `break.?even`, `LoraConfig`, `get_peft_model`. Nothing matched. It is probably on another machine (datalab-gpu1 or a laptop). **This repo's FT loop is written from scratch.** If you find it, compare its LoRA targets and fraction sampling against `docs/DECISIONS.md`.

## What we reuse

| Need | Where | How it's used here |
|---|---|---|
| GIFT-Eval data | `uni2ts/datasets/giftevaltest/<name>[/<freq>]` (HF `save_to_disk` arrow, 55 configs) | Read in place by `tsfm_adapt.data.gift.GiftDataset` |
| GIFT-Eval split rules | `gift-eval/src/gift_eval/data.py` (`PRED_LENGTH_MAP`, `M4_PRED_LENGTH_MAP`, `Term`, `windows`) | Constants vendored (small) into `data/gift.py` with a source note. It isn't imported because the module calls `load_dotenv` and needs `$GIFT_EVAL`. |
| Moirai-2, MoiraiX | `uni2ts/src/uni2ts/model/{moirai2,moiraix}` | Imported via a `.pth` path entry in the venv (repo untouched) |
| MoiraiX checkpoints | `uni2ts/outputs/pretrain/moiraix/gift_eval_pretrain_weighted/moiraix_{dec,enc}_cpm_*/HF_checkpoints/last` | `moiraix_dec_cpm_0` used for timing |
| Reference inference adapters | `uni2ts/experiments/mech_interp/block2_stress/models/{chronos2,moirai2,custom_moirai,timesfm25,toto}.py` (`predict_quantiles` → deciles) | Read as reference for loading and inference defaults. They're inference-only and run under `no_grad` through numpy, so they're not imported. |
| PCE definition | `timesfm_forecasting_examples/src/timesfm_forecasting/metrics.py::pce` = mean_q abs(q − coverage(q)) | Re-implemented identically in `tsfm_adapt.metrics` |
| MASE / WQL | gluonts `MASE()` / `MeanWeightedSumQuantileLoss(0.1..0.9)`, as in `gift-eval/moiraic_eval/evaluate_worker.py` and `c2-repro/eval/run_eval.py::eval_gift_task` | Re-implemented in numpy with the same definitions (seasonal-naive scale from the full history, 2·pinball / sum abs(y)) |
| Slurm patterns | `c2-repro/slurm/*.sbatch` (requeue, STOP file), `gift-eval/slurm/scripts/run_eval.sh` (flock work queue) | `scripts/*.sbatch` follows the same style |

## Useful but not used tonight

- **Head-only FT for MoiraiX**: `moiraix/src/moiraix/model/pretrain.py::MoiraiXPretrain._apply_freeze` (`freeze_pattern="spread_head"`), plus the `graft_spread_head.py` launcher. It's a Lightning pretraining path, so it doesn't fit our shared loop. Same idea, though: the head-only definition for MoiraiX matches the `spread_head` freeze.
- **Upstream FT examples**:
  - TimesFM-2.5 LoRA: `timesfm/timesfm-forecasting/examples/finetuning/finetune_lora.py`, with `peft` `target_modules="all-linear"`.
  - Toto full FT: `toto/toto/model/lightning_module.py::TotoForFinetuning`.
  - Chronos-2: `Chronos2Pipeline.fit` (in `chronos-forecasting`).

  The adapters were checked against these for head and target choices.
- **c2-repro** (`/srv/disk00/ctadler/c2-repro`) reproduces the Chronos-2-small recipe. Reusable pieces:
  - `eval/{run_eval,aggregate}.py`: GIFT and fev harness, skill scores, bootstrap CIs. Use it for the main paper eval.
  - `scripts/{throughput_report,profile_step}.py`: profiling.
  - `train/train.py`: DDP plus deterministic resume.

  None of it is needed for single-GPU FT timing.
- **Toto distillation**: `tsfm-probabilistic-distillation/wt-exp01/distill_tests/common/` has a Toto teacher loader and a series loader.

## Environments found

The existing venvs pin incompatible stacks:
- uni2ts/moiraix: torch 2.4, py3.10.
- c2-repro: torch 2.7, py3.11.
- TiRex-1: conda only.
- No venv has both `peft` and `neuralforecast`.

Toto-2 needs py≥3.12, and TiRex-2 and current `peft` need ≥3.11. So this repo has its own venv: `/scratch/ctadler/venvs/tsfm-adapt`, py3.12, torch 2.15.0+cu132, all model packages installed together (see README).
