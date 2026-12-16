"""v6 gates that run through the v6.2 executor (no test metrics anywhere).

G-determinism (R4-E27, was C5) on the v6.2 path: per (model, method), the seed-0 run at ``m1`` twice
(separate results roots) and the seed-1 run, budget 512, ``steps`` steps, no early stopping. Pass =
the two seed-0 runs publish bit-identical outputs (sampled-index log, forecasts, adapter / ΔW) and an
identical validation history; the seed-1 run differs (sampler stream, draw, outputs). Compared:
DONE output hashes and the validation curve only.

    PYTHONPATH=src python -m tsfm_adapt.protocol.gates_v6 determinism --models chronos2-synth \
        --dataset m4h_fx --nas-root $TSFM_FX --datasets-csv $TSFM_FX/datasets.csv --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tsfm_adapt.contracts import outputs as out
from tsfm_adapt.contracts import runspec as rs
from tsfm_adapt.finetune.packing import _norm_done
from tsfm_adapt.finetune.run import ExecContext, execute_run


def determinism(model: str, method: str, dataset: str, base: dict, out_dir: Path, steps: int = 300) -> dict:
    over = {"step_cap": steps, "eval_every": 50, "patience": 10**6, "early_evals": []}
    cell = rs.CellSpec(model, dataset, method, 512)
    s0, s1 = cell.sweep_runs()[2], cell.seed_runs("m1")[0]
    assert s0.lr_mult == "m1"
    recs, dones = {}, {}
    for tag, spec in (("a", s0), ("b", s0), ("c", s1)):
        root = out_dir / f"{model}__{method}" / tag
        ctx = ExecContext(results_root=root, schedule_override=over, claim_attempts=False, **base)
        o = execute_run(spec, ctx)
        if o.record is None:
            return {"model": model, "method": method, "pass": False, "error": o.error}
        recs[tag] = o.record
        dones[tag] = _norm_done(out.read_done(out.run_dir(root, spec)), root)
    same = dones["a"] == dones["b"]
    diff = {k for k in set(dones["a"]) | set(dones["b"]) if dones["a"].get(k) != dones["b"].get(k)}
    hist_same = recs["a"]["val_history"] == recs["b"]["val_history"]
    seed_differs = (recs["a"]["sampled_idx_sha256"] != recs["c"]["sampled_idx_sha256"]
                    and recs["a"]["val_history"] != recs["c"]["val_history"])
    return {"model": model, "method": method, "steps": recs["a"]["steps_run"], "precision": recs["a"]["precision"],
            "outputs_identical": same, "differing_outputs": sorted(diff), "val_history_identical": hist_same,
            "seed1_differs": seed_differs, "val_a_last": recs["a"]["val_history"][-1],
            "val_c_last": recs["c"]["val_history"][-1], "pass": same and hist_same and seed_differs}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gate", choices=["determinism"])
    ap.add_argument("--models", required=True)
    ap.add_argument("--methods", default="head,lora,full")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--nas-root", type=Path, required=True)
    ap.add_argument("--datasets-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args(argv)
    base = {"device": "cuda", "nas_root": a.nas_root, "datasets_csv": a.datasets_csv, "cluster": "markov2"}
    rows = []
    for m in a.models.split(","):
        for meth in a.methods.split(","):
            r = determinism(m, meth, a.dataset, base, a.out, a.steps)
            print(json.dumps(r), flush=True)
            rows.append(r)
    (a.out / "determinism.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
