"""Phase C: estimate GPU-hours and wall-clock for the main FT grid from Phase A+B timings.

Per (model, method), with ``L = context + horizon`` (time steps one window touches):

* train step time at the grid batch size: ``step_s(L) = a + b * L``, least squares over
  Phase A bf16 median step times at that batch size. Phase B's synchronized per-step
  compute rescales it (``k = median_B(compute_s / steps) / step_s(L_B)``) to include loop
  effects Phase A lacks (real window mix, NaN padding paths, micro-batching).
* steps to early stop: ``steps(budget) = clip(s0 + s1 * log(budget), min_B, max_steps)``,
  least squares over that (model, method)'s Phase B runs (datasets pooled).
* evaluation: per-window ZS inference time ``inf_s(L) = c + d * L`` (Phase A, per model),
  times ``val_windows`` per validation pass (``1 + steps / eval_every`` passes) and
  ``test_windows`` once per run. Phase A is used rather than Phase B's ``val_s`` because
  Phase B shared CPU cores with other jobs, which inflated its CPU-bound eval time by up to
  ~2.5x on some workers (compute per step was unaffected; see TIMING_REPORT).
* a fixed per-run overhead ``run_overhead_s`` (model load, DataLoader startup, weight
  copies), set in the scenario file from Phase B's uncontended worker.

A scenario multiplies runs: models x datasets x budgets x methods x HP trials x seeds,
with datasets drawn from a mix of (context, horizon) settings. Wall-clock assumes
``n_gpus`` single-GPU workers at ``packing`` efficiency, and optionally
a measured ``sharing_speedup`` (throughput gain from running several small FT runs
per GPU, which helps when single runs are launch-bound).

    python scripts/estimate_grid_cost.py --timing results/timing --scenarios configs/grid_scenarios.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load(phase_dir: Path) -> pd.DataFrame:
    files = glob.glob(str(phase_dir / "rows" / "*.parquet"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if "cfg_method" in df:  # early Phase B rows only carried the method as cfg_method
        df["method"] = df.get("method", pd.Series(index=df.index, dtype=object)).fillna(df.cfg_method)
    return df


def _linfit(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    if len(x) >= 2 and x.nunique() > 1:
        b, c = np.polyfit(x, y, 1)
        return max(float(c), 0.0), max(float(b), 0.0)
    return 0.0, float((y / x).iloc[0])


def fit_phase_a(a: pd.DataFrame, batch_size: int) -> tuple[dict, dict]:
    """(model, method) -> step-time line; model -> per-window inference-time line (vs L)."""
    a = a.assign(L=a.context_length + a.horizon)
    ok = a[(a.status == "ok") & a.bf16 & (a.batch_size == batch_size)]
    steps = {k: _linfit(g.L, g.step_s_median) for k, g in ok.groupby(["model", "method"])}
    inf = a[a.zs_infer_s_per_window.notna()]
    infer = {m: _linfit(g.L, g.zs_infer_s_per_window) for m, g in inf.groupby("model")}
    return steps, infer


def line(fit: tuple[float, float], L: float) -> float:
    return fit[0] + fit[1] * L


def fit_phase_b(b: pd.DataFrame, step_fits: dict, max_steps: int) -> dict:
    """(model, method) -> steps-vs-budget fit and Phase-B/Phase-A step-time ratio."""
    ok = b[b.status == "ok"].assign(L=lambda d: d.context_length + d.horizon)
    out = {}
    for key, g in ok.groupby(["model", "method"]):
        s0, s1 = _linfit_log(g.budget_effective.clip(lower=1), g.steps)
        per_step = g.compute_s / g.steps.clip(lower=1)
        k = float(np.median(per_step / g.L.map(lambda L: line(step_fits[key], L)))) if key in step_fits else np.nan
        out[key] = {"s0": s0, "s1": s1, "min_steps": float(g.steps.min()), "max_steps": max_steps,
                    "k": k, "per_step_per_L": float(np.median(per_step / g.L)),
                    "eval_every": int(g.cfg_eval_every.iloc[0]), "n": len(g)}
    return out


def _linfit_log(budget: pd.Series, steps: pd.Series) -> tuple[float, float]:
    x = np.log(budget)
    if len(x) >= 2 and x.nunique() > 1:
        s1, s0 = np.polyfit(x, steps, 1)
        return float(s0), float(s1)
    return float(steps.median()), 0.0


def run_seconds(model: str, method: str, L: float, budget: int, fits: dict, sc: dict) -> float | None:
    step_fits, infer_fits, ft = fits["step"], fits["infer"], fits["ft"]
    f = ft.get((model, method))
    if f is None or model not in infer_fits:
        return None
    steps = float(np.clip(f["s0"] + f["s1"] * np.log(budget), f["min_steps"], f["max_steps"]))
    if (model, method) in step_fits and np.isfinite(f["k"]):
        per_step = f["k"] * line(step_fits[(model, method)], L)
    else:
        per_step = f["per_step_per_L"] * L
    inf = line(infer_fits[model], L)
    n_evals = 1 + steps / f["eval_every"]
    return (steps * per_step + n_evals * sc["val_windows"] * inf
            + sc["test_windows"] * inf + sc["run_overhead_s"])


def scenario_cost(sc: dict, fits: dict) -> pd.DataFrame:
    """GPU-hours per (model, method); NaN where a pair has no timing data."""
    rows = []
    for model in sc["models"]:
        for method in sc["methods"]:
            total = 0.0
            for mix in sc["dataset_mix"]:
                L = mix["context_length"] + mix["horizon"]
                for budget in sc["budgets"]:
                    s = run_seconds(model, method, L, budget, fits, sc)
                    total = np.nan if s is None else total + s * mix["fraction"] * sc["n_datasets"]
            rows.append({"model": model, "method": method,
                         "gpu_h": total * sc["n_hp_trials"] * sc["n_seeds"] / 3600})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", type=Path, default=Path("results/timing"))
    ap.add_argument("--scenarios", type=Path, default=Path("configs/grid_scenarios.yaml"))
    ap.add_argument("--out", type=Path, default=None, help="also write the tables (markdown)")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.scenarios.read_text())
    a, b = load(args.timing / "raw" / "phaseA"), load(args.timing / "raw" / "phaseB")
    step_fits, infer_fits = fit_phase_a(a, cfg["batch_size"])
    fits = {"step": step_fits, "infer": infer_fits, "ft": fit_phase_b(b, step_fits, cfg["max_steps"])}

    days = (dt.date.fromisoformat(cfg["deadline"]) - dt.date.fromisoformat(cfg["start"])).days
    out = [f"Compute window {cfg['start']} → {cfg['deadline']}: {days} days "
           f"({days * 24 * 4:,} GPU-h on 4 GPUs, {days * 24 * 8:,} on 8; packing {cfg['packing']:.0%}).\n",
           "| scenario | runs | GPU-h | wall 4 GPUs (days) | wall 8 GPUs (days) | fits on 4? | top cost cells (share) |",
           "|---|---|---|---|---|---|---|"]
    breakdowns = []
    for name, sc in cfg["scenarios"].items():
        sc = {**cfg["run_defaults"], **sc}
        br = scenario_cost(sc, fits)
        missing = br[br.gpu_h.isna()]
        br = br.dropna().sort_values("gpu_h", ascending=False)
        gpu_h = br.gpu_h.sum()
        share = br.gpu_h / gpu_h
        top = ", ".join(f"{r.model}/{r.method} {s:.0%}" for r, s in zip(br.head(3).itertuples(), share.head(3)))
        if len(missing):
            top += f"; no data: {', '.join(missing.model + '/' + missing.method)}"
        n_runs = (len(sc["models"]) * len(sc["methods"]) * len(sc["budgets"]) * sc["n_datasets"]
                  * sc["n_hp_trials"] * sc["n_seeds"])
        w = {g: gpu_h / (g * cfg["packing"] * sc.get("sharing_speedup", 1.0)) / 24 for g in (4, 8)}
        out.append(f"| {name} | {n_runs:,} | {gpu_h:,.0f} | {w[4]:.1f} | {w[8]:.1f} | "
                   f"{'yes' if w[4] <= days else 'NO'} | {top} |")
        breakdowns.append(br.assign(scenario=name, share=share))
    first = breakdowns[0]
    out += ["", f"Per-(model, method) GPU-h in `{first.scenario.iloc[0]}`:", "",
            "| model | head | lora | full |", "|---|---|---|---|"]
    piv = first.pivot(index="model", columns="method", values="gpu_h")
    for model, r in piv.iterrows():
        out.append(f"| {model} | " + " | ".join(f"{r.get(m, np.nan):,.0f}" for m in ("head", "lora", "full")) + " |")
    text = "\n".join(out)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
