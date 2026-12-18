# Denali commands (generated; do not edit by hand)

Generated 2026-12-18T06:07:04Z by `python -m tsfm_adapt.runner.denali_report` / `denali_gates plan`. Denali lines: paste on denali-submit (each is one line, logs its job ID to the NAS with `tee -a`). markov-2 lines: run in the repo with `PYTHONPATH=src $TSFM_PYTHON` (venv) on markov-2.

Concurrency: every Denali array carries an explicit `%N` throttle; nothing grabs free GPUs beyond it. STEP 1: %8. STEP 3a: 6 tasks at once. STEP 3b: %16 (one array, tasks in priority order). Re-submits keep the throttle.

## STEP 1: gates (Denali)

What: env check, per-model G-parity / G-determinism / eval-batch probe / timing / mini cell, data staging smoke of all 33 datasets, preemption test. dn-gates-f12296f: 19 gate tasks (%8 at once), release f12296fc3b, image tsfm-ea511d14fe78.sif; A5000-based estimate 13.6 GPU-h (~$8); hard ceiling 38 GPU-h (~$24) if every task ran into its 2 h limit.

Before: credits loaded; `squeue -u $USER` empty of old tsfm jobs.

```bash
TSFM_CLUSTER=denali TSFM_SUBMISSION=dn-gates-f12296f TSFM_RELEASE=f12296fc3bd61062c04a540b2c5102ecffaa971e TSFM_RELEASE_DIR=/extra/datalab_scratch0/ctadler/tsfm-adapt/releases/f12296fc3bd61062c04a540b2c5102ecffaa971e TSFM_IMAGE=tsfm-ea511d14fe78.sif TSFM_IMAGE_SHA256=ea511d14fe785279c8e5014530bf6e20f11056ace440804527826da9f32971ec TSFM_PACK=1 sbatch --parsable --job-name=tsfm-dn-gates-f12296f --partition=spot.p --qos=normal --account=denali_datalab.a '--exclude=denali-[11-16]' --gres=gpu:1 --cpus-per-task=16 --mem=150G --requeue --chdir=/tmp --time=02:00:00 --array=0-18%8 --output=/extra/datalab_scratch0/ctadler/tsfm-adapt/jobs/dn-gates-f12296f/logs/%A_%a.out --open-mode=append /extra/datalab_scratch0/ctadler/tsfm-adapt/releases/f12296fc3bd61062c04a540b2c5102ecffaa971e/scripts/slurm/denali_gates.sbatch | tee -a /extra/datalab_scratch0/ctadler/tsfm-adapt/jobs/dn-gates-f12296f/jobids.txt
```

Check: `sacct -j <jobid> --format=JobID,State,Elapsed,ExitCode,NodeList` (all COMPLETED; FAILED = a gate failed, its JSON says why). Results: `$NAS_ROOT/status/denali_gates/<jobid>_<task>.json`; logs `$NAS_ROOT/jobs/dn-gates-f12296f/logs/`.

Re-run only the failed/missing tasks [1, 2, 3, 9] (same release; runner parts skip finished runs):

```bash
TSFM_CLUSTER=denali TSFM_SUBMISSION=dn-gates-f12296f TSFM_RELEASE=f12296fc3bd61062c04a540b2c5102ecffaa971e TSFM_RELEASE_DIR=/extra/datalab_scratch0/ctadler/tsfm-adapt/releases/f12296fc3bd61062c04a540b2c5102ecffaa971e TSFM_IMAGE=tsfm-ea511d14fe78.sif TSFM_IMAGE_SHA256=ea511d14fe785279c8e5014530bf6e20f11056ace440804527826da9f32971ec TSFM_PACK=1 sbatch --parsable --job-name=tsfm-dn-gates-f12296f --partition=spot.p --qos=normal --account=denali_datalab.a '--exclude=denali-[11-16]' --gres=gpu:1 --cpus-per-task=16 --mem=150G --requeue --chdir=/tmp --time=02:00:00 --array=1-3,9%8 --output=/extra/datalab_scratch0/ctadler/tsfm-adapt/jobs/dn-gates-f12296f/logs/%A_%a.out --open-mode=append /extra/datalab_scratch0/ctadler/tsfm-adapt/releases/f12296fc3bd61062c04a540b2c5102ecffaa971e/scripts/slurm/denali_gates.sbatch | tee -a /extra/datalab_scratch0/ctadler/tsfm-adapt/jobs/dn-gates-f12296f/jobids.txt
```

## STEP 2: report (markov-2)

```bash
python -m tsfm_adapt.runner.denali_report report --gates dn-gates-f12296f
```

Writes `$NAS_ROOT/denali/GATES_REPORT.md`. Then, after reading it:

```bash
python -m tsfm_adapt.runner.denali_report apply-eval   # Denali eval batches into configs/protocol_microbatch.yaml
```

Commit, `bash scripts/slurm/release.sh`, then:

```bash
python -m tsfm_adapt.runner.denali_report finalize --gates dn-gates-f12296f --release <new release sha>
```

That writes the STEP 3 submissions and rewrites this file with their lines.

Report summary: all pass = False; Denali share 4446 cells, expected 1,278 GPU-h ($792), p90 1,564 GPU-h ($969); days @16 GPUs 3.4 (p90 4.2); --time 13 h.

## STEP 3a: bridge cells, Denali half

What: timestral-123m × {mitbih, electricity_h} × {head, LoRA, full} × 4096 × seeds 0–2, real protocol, results under `$NAS_ROOT/bridge/denali/` (executor `tsfm_adapt.runner.bridge`).

```bash
TSFM_CLUSTER=denali TSFM_SUBMISSION=dn-585c3b7-bridge TSFM_RELEASE=585c3b74474681eab1b625a40e08276e5dff9278 TSFM_RELEASE_DIR=/extra/datalab_scratch0/ctadler/tsfm-adapt/releases/585c3b74474681eab1b625a40e08276e5dff9278 TSFM_IMAGE=tsfm-ea511d14fe78.sif TSFM_IMAGE_SHA256=ea511d14fe785279c8e5014530bf6e20f11056ace440804527826da9f32971ec TSFM_PACK=1 TSFM_EXECUTOR_MODULE=tsfm_adapt.runner.bridge sbatch --parsable --job-name=tsfm-dn-585c3b7-bridge --partition=spot.p --qos=normal --account=denali_datalab.a '--exclude=denali-[11-16]' --gres=gpu:1 --cpus-per-task=16 --mem=150G --requeue --chdir=/tmp --time=13:00:00 --array=0%1 --output=/extra/datalab_scratch0/ctadler/tsfm-adapt/jobs/dn-585c3b7-bridge/logs/%A_%a.out --open-mode=append /extra/datalab_scratch0/ctadler/tsfm-adapt/releases/585c3b74474681eab1b625a40e08276e5dff9278/scripts/slurm/grid_denali.sbatch | tee -a /extra/datalab_scratch0/ctadler/tsfm-adapt/jobs/dn-585c3b7-bridge/jobids.txt
```

# dn-585c3b7-bridge: 1 array tasks on denali, 6 cells, release 585c3b7447, image tsfm-ea511d14fe78.sif; expected 1.1 GPU-h, worst 2.1 GPU-h, ≈ $1 expected (worst $1)

Then on markov-2 (validation-based g only; pass = |Δg| ≤ 0.005 per cell and mean signed Δg within ±0.002):

```bash
python -m tsfm_adapt.runner.bridge compare   # -> $NAS_ROOT/bridge/BRIDGE_REPORT.md
```

## STEP 3b: grid (Denali)

Before: bridge compare PASS (or your decision), and the markov-2 bridge half moved out of `results/`:

```bash
python -m tsfm_adapt.runner.bridge relocate          # dry run: lists the moves
python -m tsfm_adapt.runner.bridge relocate --apply  # needs your OK
```

What: 13 models, one array in priority order (4096 → 32768 → 512 → 64; Part 2 full FT first within a budget), %16.

```bash
TSFM_CLUSTER=denali TSFM_SUBMISSION=dn-585c3b7-grid TSFM_RELEASE=585c3b74474681eab1b625a40e08276e5dff9278 TSFM_RELEASE_DIR=/extra/datalab_scratch0/ctadler/tsfm-adapt/releases/585c3b74474681eab1b625a40e08276e5dff9278 TSFM_IMAGE=tsfm-ea511d14fe78.sif TSFM_IMAGE_SHA256=ea511d14fe785279c8e5014530bf6e20f11056ace440804527826da9f32971ec TSFM_PACK=1 sbatch --parsable --job-name=tsfm-dn-585c3b7-grid --partition=spot.p --qos=normal --account=denali_datalab.a '--exclude=denali-[11-16]' --gres=gpu:1 --cpus-per-task=16 --mem=150G --requeue --chdir=/tmp --time=13:00:00 --array=0-404%16 --output=/extra/datalab_scratch0/ctadler/tsfm-adapt/jobs/dn-585c3b7-grid/logs/%A_%a.out --open-mode=append /extra/datalab_scratch0/ctadler/tsfm-adapt/releases/585c3b74474681eab1b625a40e08276e5dff9278/scripts/slurm/grid_denali.sbatch | tee -a /extra/datalab_scratch0/ctadler/tsfm-adapt/jobs/dn-585c3b7-grid/jobids.txt
```

# dn-585c3b7-grid: 405 array tasks on denali, 4446 cells, release 585c3b7447, image tsfm-ea511d14fe78.sif; expected 1,277.7 GPU-h, worst 3,220.2 GPU-h, ≈ $792 expected (worst $1,997)

Check daily (markov-2): the monitor's report; `python -m tsfm_adapt.runner.submit status dn-585c3b7-grid`.

Resubmit unfinished tasks (prints one Denali line naming only those indices):

```bash
python -m tsfm_adapt.runner.submit resubmit dn-585c3b7-grid
```

fp32 follow-ups (§4.3, M10; prints a new submission's Denali line):

```bash
python -m tsfm_adapt.runner.submit followup dn-585c3b7-grid
```

