"""Summarise round-3 correctness gates C1-C3, C5, C6 into results/r3/gates/summary.md (+ .json).

Pass criteria (fixed before the results were seen; see DECISIONS.md):
  C1  every intended trainable tensor gets gradient (except declared structural zeros, which
      must be zero in fp32), frozen params and buffers bit-identical after 20 steps, every
      tensor with gradient moves, head-only touches only the head, merged LoRA reproduces the
      adapter forward (rel. diff < 1e-3).
  C2  TF train loss on 32 windows drops >= 90% and the library-ZS-path (inference) loss on the
      same windows drops by >= 0.8x that. Head-only runs that miss are "plateau (head)", not fails.
  C3  Spearman rho >= 0.7 between TF val loss and inference val loss over checkpoints.
  C5  same seed: test MASE equal within 1e-4 relative (bf16 noise); different seed: differs.
  C6  per (model, method): the best LR (by ft_effect val) is strictly inside the swept range,
      or the loss is flat (< 1% spread); every run flagged diverged is excluded from selection.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

G = Path("results/r3/gates")


def load(name: str) -> pd.DataFrame:
    fs = glob.glob(str(G / name / "rows" / "*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def c1(df):
    if df.empty:
        return [], "not run"
    rows = []
    for _, r in df.sort_values("task_id").iterrows():
        if r.get("status") != "ok":
            rows.append((r.task_id, "ERROR", r.status[:120]))
            continue
        why = [c for c in ["unexpected_zero_grad", "structural_but_nonzero", "nonfinite_grad", "frozen_changed",
                           "buffers_changed", "trainable_not_moved", "head_violation"] if isinstance(r[c], str) and r[c]]
        if r.method == "lora" and not (r.lora_merge_rel_diff < 1e-3):
            why.append(f"merge {r.lora_merge_rel_diff:.2g}")
        rows.append((f"{r.model}/{r.method}", "PASS" if r["pass"] else "FAIL",
                     f"trainable {r.trainable_params:,}; structural zero {len(r.expected_zero_grad.split(';')) if r.expected_zero_grad else 0}; "
                     f"merge {r.lora_merge_rel_diff:.1g}" + (f"; {', '.join(why)}" if why else "")))
    n = sum(s == "PASS" for _, s, _ in rows)
    return rows, f"{n}/{len(rows)} pass"


def c2(df):
    if df.empty:
        return [], "not run"
    rows, npass, nplat, nfail = [], 0, 0, 0
    for _, r in df.sort_values("task_id").iterrows():
        if r.get("status") != "ok":
            rows.append((r.task_id, "ERROR", r.status[:120])); nfail += 1
            continue
        st = "PASS" if r["pass"] else ("plateau (head)" if r.method == "head" else "FAIL")
        npass += st == "PASS"; nplat += st.startswith("plateau"); nfail += st == "FAIL"
        rows.append((f"{r.setting}: {r.model}/{r.method}", st,
                     f"H {r.horizon}{' TF' if r.uses_tf else ''}; lr {r.lr:.2g}; steps {r.steps}; TF loss {r.tf_loss_0:.4f}→{r.tf_loss_end:.4f} "
                     f"(−{r.tf_drop:.0%}); inference {r.inf_loss_0:.4f}→{r.inf_loss_end:.4f} (−{r.inf_drop:.0%}); "
                     f"transfer {r.transfer:.2f}{'; DIVERGED' if r.diverged else ''}"))
    return rows, f"{npass} pass, {nplat} head plateau, {nfail} fail of {len(rows)}"


def c3(df):
    if df.empty:
        return [], "not run"
    rows = []
    for _, r in df.sort_values("task_id").iterrows():
        if r.get("status") != "ok":
            rows.append((r.task_id, "ERROR", r.status[:120]))
            continue
        ok = r.spearman >= 0.7
        rows.append((f"{r.model}/{r.method}", "PASS" if ok else "FAIL",
                     f"H {r.horizon} (single pass {r.single_pass_horizon}); {r.n_checkpoints} checkpoints; "
                     f"Spearman {r.spearman:.2f}, Pearson {r.pearson:.2f}; lr {r.lr:.2g}"))
    n = sum(s == "PASS" for _, s, _ in rows)
    return rows, f"{n}/{len(rows)} pass"


def c5(df):
    if df.empty:
        return [], "not run"
    rows = []
    for (m, meth), g in df[df.status == "ok"].groupby(["model", "method"]):
        g = g.set_index("rep")
        if not {"a", "b", "c"} <= set(g.index):
            rows.append((f"{m}/{meth}", "INCOMPLETE", ""))
            continue
        same = abs(g.loc["a", "ft_mase"] - g.loc["b", "ft_mase"]) / abs(g.loc["a", "ft_mase"])
        diff = abs(g.loc["a", "ft_mase"] - g.loc["c", "ft_mase"]) / abs(g.loc["a", "ft_mase"])
        hist_same = g.loc["a", "val_history"] == g.loc["b", "val_history"]
        ok = same <= 1e-4 and diff > 0
        rows.append((f"{m}/{meth}", "PASS" if ok else "FAIL",
                     f"seed0 vs seed0 Δ MASE {same:.1e} (val history {'identical' if hist_same else 'differs'}); "
                     f"seed0 vs seed1 Δ MASE {diff:.1e}"))
    for _, r in df[df.status != "ok"].iterrows():
        rows.append((r.task_id, "ERROR", r.status[:120]))
    n = sum(s == "PASS" for _, s, _ in rows)
    return rows, f"{n}/{len(rows)} pass"


def c6(df):
    if df.empty:
        return [], "not run"
    rows, regrets = [], []
    for (m, meth), g in df[df.status == "ok"].groupby(["model", "method"]):
        g = g.sort_values("mult")
        val = g.best_val_loss.where(~g.diverged & (g.best_step > 0))
        curve = "; ".join(f"×{x:g}: {v:.4f}{' DIV' if d else ''}{' (=ZS)' if s == 0 else ''}"
                          for x, v, d, s in zip(g.mult, g.best_val_loss, g.diverged, g.best_step))
        if val.notna().sum() == 0:
            rows.append((f"{m}/{meth}", "FAIL", "no valid run: " + curve)); continue
        i = int(np.nanargmin(val.to_numpy()))
        spread = (np.nanmax(val) - np.nanmin(val)) / np.nanmin(val)
        interior = 0 < i < len(g) - 1
        st = "PASS (U)" if interior else ("PASS (flat)" if spread < 0.01 else "EDGE")
        zs = float(g.val_history.iloc[0].split(";")[0].split(":")[1])
        # Post-hoc diagnostic (added after the first C6 results; not part of the pass rule):
        # how much worse the protocol's 3-point grid {x1/4, x1, x4} is than the sweep's best,
        # relative to the sweep best and to the best gain over zero-shot.
        on_grid = val[g.mult.isin([0.25, 1.0, 4.0]).to_numpy()]
        best = float(np.nanmin(val))
        regret = (float(np.nanmin(on_grid)) - best) / best if on_grid.notna().any() else float("nan")
        gain = (zs - best) / zs
        regrets.append(regret)
        rows.append((f"{m}/{meth}", st, f"best ×{g.mult.iloc[i]:g}; grid regret {regret:.2%} "
                     f"(best gain over ZS {gain:.2%}); ZS val {zs:.4f}; " + curve))
    for _, r in df[df.status != "ok"].iterrows():
        rows.append((r.task_id, "ERROR", r.status[:120]))
    n = sum(s.startswith("PASS") for _, s, _ in rows)
    ne = sum(s == "EDGE" for _, s, _ in rows)
    r = np.array(regrets)
    return rows, (f"{n}/{len(rows)} interior or flat, {ne} at the edge of the sweep; post-hoc: 3-point grid "
                  f"regret median {np.nanmedian(r):.2%}, max {np.nanmax(r):.2%}, <0.5% in {int((r < 0.005).sum())}/{len(r)}")


def main():
    parts, summary = [], {}
    for name, fn, title in [("c1", c1, "C1 gradient / parameter audit"), ("c2", c2, "C2 overfit 32 windows"),
                            ("c3", c3, "C3 TF vs inference objective"), ("c5", c5, "C5 determinism"),
                            ("c6", c6, "C6 LR sanity (val loss vs LR)")]:
        rows, head = fn(load(name))
        summary[name] = head
        parts += [f"## {title}: {head}", "", f"Evidence: `results/r3/gates/{name}/rows/`", "",
                  "| case | status | detail |", "|---|---|---|"]
        parts += [f"| {a} | {b} | {c} |" for a, b, c in rows] + [""]
    text = "# Round-3 correctness gates\n\n" + "\n".join(f"- **{k.upper()}**: {v}" for k, v in summary.items()) + "\n\n" + "\n".join(parts)
    (G / "summary.md").write_text(text)
    (G / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(f"{k}: {v}" for k, v in summary.items()))


if __name__ == "__main__":
    main()
