"""B2: write configs/lr_grid.yaml from the LR range-test rows (phase `lrrange`).

One rule for every (model, method), no hand edits: lr_div = LR where the 140-step
exponential ramp (1e-6 -> 10) diverges; centre = lr_div / 100; grid = centre x {1/4, 1, 4}
(tsfm_adapt.finetune.lr_range.lr_grid). Usage: python scripts/make_lr_grid.py [rows_dir]
"""

import glob
import sys
from pathlib import Path

import pandas as pd
import yaml

from tsfm_adapt.finetune.lr_range import RangeTestConfig, lr_div_from_trace, lr_grid

DIV_FACTOR = RangeTestConfig.div_factor  # recomputed from each stored trace

rows = sys.argv[1] if len(sys.argv) > 1 else "results/r3/lrrange/rows"
df = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{rows}/*.parquet")])
bad = df[df.status != "ok"]
if len(bad):
    print("NOT OK:\n", bad[["task_id", "status"]].to_string())
out = {"_rule": f"lr_div from LR range test (m4_hourly short, ctx 512, 4096 nested windows, batch 32, AdamW, "
                f"140 steps 1e-6->10 exponential, diverge = loss non-finite or EMA(0.9) > {DIV_FACTOR}x min EMA); "
                "centre = lr_div/100; grid = centre x {1/4, 1, 4}",
       "_source": rows}
for _, r in df[df.status == "ok"].sort_values(["model", "method"]).iterrows():
    lr_div, step = lr_div_from_trace(r.trace, DIV_FACTOR)
    diverged = lr_div is not None
    if not diverged:
        lr_div = float(r.lr_div)  # = lr_max: the sweep never diverged (flag kept)
    g = lr_grid(lr_div)
    out.setdefault(r.model, {})[r.method] = {
        "lr_div": float(f"{lr_div:.3g}"), "centre": g["lr_centre"], "grid": g["lr_grid"],
        "diverged_in_sweep": diverged, "div_step": step, "lr_minloss": float(f"{r.lr_minloss:.3g}")}
Path(sys.argv[2] if len(sys.argv) > 2 else "configs/lr_grid.yaml").write_text(yaml.safe_dump(out, sort_keys=False, width=200))
print(f"wrote lr grid: {len(df[df.status == 'ok'])} (model, method) entries")
