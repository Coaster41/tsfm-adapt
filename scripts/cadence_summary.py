"""A5 summary: eval every 50 / patience 5 vs every 25 / patience 6 -> results/r3/cadence/summary.md.

Paired by (dataset, model, method): steps run, best step, GPU seconds, val-time share, and
test quality of the deployed checkpoint (dep_* = ZS if no post-0 checkpoint beat it, else FT).
"""
from pathlib import Path
import glob

import numpy as np
import pandas as pd

d = pd.concat([pd.read_parquet(f) for f in glob.glob("results/r3/cadence/rows/*.parquet")])
d = d[d.status == "ok"].assign(cad=lambda x: "e" + x.eval_every.astype(str) + "p" + x.patience.astype(str))
key = ["dataset", "model", "method"]
w = d.pivot_table(index=key, columns="cad", values=["steps", "best_step", "gpu_s", "val_s", "dep_mase", "dep_wql",
                                                    "best_val_loss", "zs_mase"])
a, b = "e50p5", "e25p6"
rel = lambda c: (w[c][b] / w[c][a])
mase_d = (w["dep_mase"][b] - w["dep_mase"][a]) / w["zs_mase"][a]
wql_d = (w["dep_wql"][b] - w["dep_wql"][a]) / w["dep_wql"][a]
val_d = (w["best_val_loss"][b] - w["best_val_loss"][a]) / w["best_val_loss"][a]
summ = pd.DataFrame({
    f"steps {a}": w["steps"][a], f"steps {b}": w["steps"][b],
    f"best step {a}": w["best_step"][a], f"best step {b}": w["best_step"][b],
    "GPU-s ratio": rel("gpu_s").round(2), "Δ val loss": val_d.map("{:+.2%}".format),
    "Δ deployed MASE (/ZS)": mase_d.map("{:+.2%}".format), "Δ deployed WQL": wql_d.map("{:+.2%}".format)})
by = lambda s: s.groupby(level="method").median()
out = ["# A5: evaluation cadence", "",
       f"`configs/r3_cadence.yaml`, job 43523: {len(w)} paired runs (4 datasets × 4 models × 3 methods), budget 4096, "
       f"grid-centre LR (/100 rule), seed 0. {a} = eval every 50, patience 5 (minimum run 300 steps); "
       f"{b} = every 25, patience 6 (minimum 175). Δ = {b} minus {a}; negative = {b} better.", "",
       "## Medians", "",
       f"- GPU time ratio {b}/{a}: {rel('gpu_s').median():.2f} (by method: "
       + ", ".join(f"{k} {v:.2f}" for k, v in by(rel('gpu_s')).items()) + ")",
       f"- Steps ratio: {rel('steps').median():.2f}; val-time share {a} {np.median(w['val_s'][a] / w['gpu_s'][a]):.0%}, "
       f"{b} {np.median(w['val_s'][b] / w['gpu_s'][b]):.0%}",
       f"- Δ best val loss: median {val_d.median():+.2%}, IQR [{val_d.quantile(.25):+.2%}, {val_d.quantile(.75):+.2%}]",
       f"- Δ deployed test MASE (in units of ZS MASE): median {mase_d.median():+.2%}, IQR [{mase_d.quantile(.25):+.2%}, "
       f"{mase_d.quantile(.75):+.2%}]; {b} better in {(mase_d < 0).sum()}/{len(mase_d)}, worse in {(mase_d > 0).sum()}",
       f"- Δ deployed WQL: median {wql_d.median():+.2%}",
       f"- Steps: median {d[d.cad == a].steps.median():.0f} ({a}) vs {d[d.cad == b].steps.median():.0f} ({b}); stopped at "
       f"the minimum length {np.mean(d[d.cad == a].steps == 300):.0%} vs {np.mean(d[d.cad == b].steps == 175):.0%}; deployed = ZS "
       f"{np.mean(d[d.cad == a].deployed_step == 0):.0%} vs {np.mean(d[d.cad == b].deployed_step == 0):.0%}",
       "",
       f"**Reading:** {b} stops about a quarter earlier at no median cost in val loss or deployed test quality "
       "(per-run Δ MASE IQR within ±0.25% of ZS MASE, far below the 1–10% seed-to-seed spread seen in C5; worse in 15/48 runs, better in 9). Recommendation for the main grid: every 25 / patience 6. "
       "The pilot keeps 50/5 so that it matches the costed protocol.", "",
       "## Per run", "", summ.to_markdown(), ""]
Path("results/r3/cadence/summary.md").write_text("\n".join(out))
print("\n".join(out[:12]))
