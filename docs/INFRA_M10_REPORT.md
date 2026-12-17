# INFRA after M10 (branch `claude/infra-worktree-setup-db0dd8`, 2026-12-16/17)
Merged `main` (M10, schema 2) without conflicts. No test metrics read. GPUs: low.p only (jobs 43892 and 43893, ~10 min).
111 tests pass. Committed, not pushed. No release cut.

1. **Packing (markov-2).** `submit make` defaults to k = 4 on markov-2. Denali is k = 1, and `--pack > 1` is refused there.
   - Each element starts k runner processes, each with its own fixed task list and its own heartbeat and event key (`.p<slot>`).
   - The runner passes `packed=True` into train's `ExecContext`, and `save_d14` is gone (M10: D14 off). Without that change, train's executor would have failed with a TypeError.
   - Task sizing uses slowdown 2.5 at k = 4. That is 4 / 1.6, from train's real-loop check (job 43855).
   - k is capped by `max_pack` in `configs/protocol_microbatch.yaml`, so a mixed submission drops to the smallest cap and says so.
   - Each element gets 8 CPUs and 56 GB at k = 4, one GPU's share of markov-2.
2. **fp32 follow-ups.** One command, `submit followup <name>`, writes the `<name>-fp32-<k>` submission and prints its lines.
   - It collects the executor's follow-up records and, since M10, the supersession markers.
   - Every budget of a marked triple goes in, including finished bf16 budgets and a task killed between `mark_fp32` and its follow-up record.
   - It removes duplicates by cell_id and remembers what it has already submitted.
3. **Eval-batch probe** (`scripts/slurm/eval_batch_probe.py`, A5000, C 2048 / H 60). Each model runs inside a 1/k memory share, with a full-FT run's training state resident (weights, AdamW, one training step at micro-batch 32). The result is `configs/protocol_microbatch.yaml`; the frozen batch is half the largest passing power of two.

| model | eval bf16 / fp32 | max_pack | training peak bf16 / fp32 |
|---|---|---|---|
| chronos2-28m | 512 / 256 | 4 | 1.3 / 1.7 GB |
| chronos2-120m, chronos2-synth* | 256 / 256 | 4 | 3.9 / 5.2 GB |
| toto2-4m | 1024 / 1024 | 4 | 0.4 / 0.4 GB |
| toto2-22m | 1024 / 512 | 4 | 1.1 / 1.2 GB |
| **toto2-313m** | 1024 / 512 | **2** | 6.4 / 9.2 GB: **a full-FT step runs out of memory at k = 4** (6 GB share) |

   - Training micro-batch is 32 everywhere. FlowState's eval batch is 32.
   - \*chronos2-synth was probed as chronos2-120m (same architecture; its adapter is only on train's branch).
   - The probe uses random data: memory depends only on shapes.
4. **A7 rerun** (`scripts/slurm/a7_tables.py`, real `data/datasets.csv`: 25 development + 6 hold-out, M10 rules; JSON in `runner/tables/a7_m10.json`; probe JSONs in `runner/tables/eval_probe_a5000_k{4,2,1}.json`).
   - NAS total is **0.625 TB** (was 0.97): ΔW 0.290, adapters 0.137, forecasts with scales 0.153, L1 ZS 0.036, the rest 0.009.
   - Node-local staging peaks at 2.5 GB per cell.
   - Cost is 2,149 GPU-h expected (A5000-equivalent, ZS included), 7,252 worst case.
   - markov-2 (6 models, k = 4, toto2-313m k = 2): 349 task GPU-h becomes ≈ 224 GPU-h. That is 1.2 days on 8 GPUs or 2.3 days on 4 (worst 588 GPU-h).
   - Denali (13 models): 1,801 GPU-h ≈ **$1,116** at $0.62 (worst $3,935). This is in A5000 hours, so an upper bound until the Pro 6000 is measured.
5. **sbatch on markov-2.** By default `make`, `resubmit` and `followup` print two lines:
   - a datalab.p line throttled to `TSFM_MAX_GPUS_DATALAB` (4);
   - a low.p line (preemptible, `--requeue`) with the remaining elements, in proportion to the throttles (low.p default 4).
   - `--partition X` gives a single line; `--low-throttle 0` means datalab.p only.
   - A dry run against the local stand-in NAS printed the expected lines.

**Open / for others**
- train: read `configs/protocol_microbatch.yaml` (`eval_batch[model][precision]`). Note that toto2-313m must not run at k = 4.
- lead: copy the probe's figures into the freeze tag; Denali models get probed on the Pro 6000 after C2/C5.
- Release: cut after the merges. The C2 line in INFRA_REPORT still points at `9c39837`, which is fine for the env check.
- My scratch: `/scratch/ctadler/tsfm-local/eval_probe` (probe JSONs and compile caches) and `fakenas`.
