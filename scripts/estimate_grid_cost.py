"""Phase C: estimate GPU-hours and wall-clock for the main FT grid from Phase A+B timings.

Per (model, method), with ``L = context + horizon`` (time steps one window touches):

* step time at the grid batch size: ``step_s(L) = a + b * L``, least squares over the
  Phase A bf16 rows at that batch size (median step times; >=2 settings needed).
  Phase B's measured per-step compute is used to rescale A (``k_B = median over B runs of
  (compute_s / steps) / step_s_A(L_B)``) so loop overheads not in A are included.
* steps to early stop: ``steps(budget) = clip(s0 + s1 * log(budget), min, max_steps)``,
  fit over Phase B runs of that (model, method) (all datasets pooled).
* validation cost: ``val_s(L) = v * L`` per evaluation (Phase B val_s / n_evals / L,
  median), times ``1 + steps / eval_every`` evaluations.
* fixed cost per run: median Phase B model_load_s + data_prep_s + 2 test-eval passes.

A grid scenario multiplies runs: models x datasets x budgets x methods x HP trials x
seeds; datasets are drawn from a mix of (context, horizon) settings. Wall-clock assumes
``n_gpus`` independent single-GPU workers with ``packing`` efficiency.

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


def fit_step_time(a: pd.DataFrame, batch_size: int) -> dict:
    """(model, method) -> (intercept, slope) of median step seconds vs context+horizon."""
    ok = a[(a.status == "ok") & a.bf16 & (a.batch_size == batch_size)].copy()
    ok["L"] = ok.context_length + ok.horizon
    fits = {}
    for key, g in ok.groupby(["model", "method"]):
        if len(g) >= 2:
            b, c = np.polyfit(g.L, g.step_s_median, 1)
            fits[key] = (max(c, 0.0), max(b, 0.0))
        elif len(g) == 1:
            fits[key] = (0.0, float(g.step_s_median.iloc[0] / g.L.iloc[0]))
    return fits


def step_seconds(fit: tuple[float, float], L: float) -> float:
    return fit[0] + fit[1] * L


def fit_ft(b: pd.DataFrame, step_fits: dict, max_steps: int) -> dict:
    """(model, method) -> calibrated Phase B quantities."""
    ok = b[b.status == "ok"].copy()
    ok["L"] = ok.context_length + ok.horizon
    out = {}
    for key, g in ok.groupby(["model", "method"]):
        x = np.log(g.budget_effective.clip(lower=1))
        if len(g) >= 2 and x.nunique() > 1:
            s1, s0 = np.polyfit(x, g.steps, 1)
        else:
            s0, s1 = float(g.steps.median()), 0.0
        per_step_b = g.compute_s / g.steps.clip(lower=1)
        k = 1.0
        if key in step_fits:
            pred = g.L.map(lambda L: step_seconds(step_fits[key], L))
            k = float(np.median(per_step_b / pred))
        out[key] = {
            "s0": s0, "s1": s1, "min_steps": float(g.steps.min()), "max_steps": max_steps,
            "k": k, "per_step_b_per_L": float(np.median(per_step_b / g.L)),
            "val_per_eval_per_L": float(np.median(g.val_s / g.n_evals.clip(lower=1) / g.L)),
            "fixed_s": float(np.median(g.model_load_s + g.data_prep_s + 2 * g.zs_test_infer_s)),
            "data_frac": float(np.median(g.data_s / (g.data_s + g.compute_s))),
            "eval_every": int(g.cfg_eval_every.iloc[0]),
        }
    return out


def run_seconds(model: str, method: str, L: float, budget: int, step_fits: dict, ft: dict) -> float | None:
    f = ft.get((model, method))
    if f is None:
        return None
    steps = float(np.clip(f["s0"] + f["s1"] * np.log(budget), f["min_steps"], f["max_steps"]))
    if (model, method) in step_fits:
        per_step = f["k"] * step_seconds(step_fits[(model, method)], L)
    else:
        per_step = f["per_step_b_per_L"] * L
    n_evals = 1 + steps / f["eval_every"]
    return steps * per_step + n_evals * f["val_per_eval_per_L"] * L + f["fixed_s"]


def scenario_cost(sc: dict, models: list[str], step_fits: dict, ft: dict) -> tuple[float, pd.DataFrame]:
    """Total GPU-seconds and a per-(model, method) breakdown."""
    rows = []
    for model in models:
        for method in sc["methods"]:
            total = 0.0
            for mix in sc["dataset_mix"]:
                L = mix["context_length"] + mix["horizon"]
                for budget in sc["budgets"]:
                    s = run_seconds(model, method, L, budget, step_fits, ft)
                    if s is None:
                        total = np.nan
                        break
                    total += s * mix["fraction"] * sc["n_datasets"]
            rows.append({"model": model, "method": method,
                         "gpu_h": total * sc["n_hp_trials"] * sc["n_seeds"] / 3600})
    df = pd.DataFrame(rows)
    return float(df.gpu_h.sum()), df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", type=Path, default=Path("results/timing"))
    ap.add_argument("--scenarios", type=Path, default=Path("configs/grid_scenarios.yaml"))
    ap.add_argument("--out", type=Path, default=None, help="write the scenario table (markdown)")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.scenarios.read_text())
    a, b = load(args.timing / "raw" / "phaseA"), load(args.timing / "raw" / "phaseB")
    step_fits = fit_step_time(a, cfg["batch_size"]) if len(a) else {}
    ft = fit_ft(b, step_fits, cfg["max_steps"]) if len(b) else {}

    days = (dt.date.fromisoformat(cfg["deadline"]) - dt.date.fromisoformat(cfg["start"])).days
    lines = [f"Deadline {cfg['deadline']}, start {cfg['start']}: {days} days of compute.\n",
             "| scenario | models | GPU-h | wall 4 GPU (days) | wall 8 GPU (days) | fits on 4? | top cost cells |",
             "|---|---|---|---|---|---|---|"]
    for name, sc in cfg["scenarios"].items():
        models = sc["models"]
        gpu_h, br = scenario_cost(sc, models, step_fits, ft)
        missing = br[br.gpu_h.isna()]
        br = br.dropna().sort_values("gpu_h", ascending=False)
        share = br.gpu_h / br.gpu_h.sum()
        top = ", ".join(f"{r.model}/{r.method} {s:.0%}" for r, s in zip(br.head(3).itertuples(), share.head(3)))
        w4 = gpu_h / (4 * cfg["packing"]) / 24
        w8 = gpu_h / (8 * cfg["packing"]) / 24
        note = f" (no data: {', '.join(missing.model + '/' + missing.method)})" if len(missing) else ""
        lines.append(f"| {name} | {len(models)} | {gpu_h:,.0f} | {w4:.1f} | {w8:.1f} | "
                     f"{'yes' if w4 <= days else 'NO'} | {top}{note} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
