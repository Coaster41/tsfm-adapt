"""Phase C: estimate GPU-hours and wall-clock for the main FT grid from Phase A+B timings.

Per (model, method), with ``L = context + horizon`` (time steps one window touches):

* train step time at the grid batch size, ``step_s(L)``: piecewise-linear through the
  Phase A bf16 median step times (one point per setting; flat below the shortest L,
  proportional to L beyond the longest). Step time is far from linear in L for the
  autoregressive decoders, so no global line is fitted. Where the grid batch OOMs, the
  largest batch that fit is scaled up, which is what the FT loop's micro-batching does.
  Phase B's synchronized per-step compute rescales it
  (``k = median_B(compute_s / steps) / step_s(L_B)``) for loop effects Phase A lacks.
* steps to early stop: ``steps(budget) = clip(s0 + s1 * log(budget), min_B, max_steps)``,
  least squares over that (model, method)'s Phase B runs (datasets pooled).
* evaluation: per-window ZS inference time ``inf_s(L)``, interpolated the same way (Phase A),
  times ``val_windows`` per validation pass (``1 + steps / eval_every`` passes) and
  ``test_windows`` once per run. Phase A is used rather than Phase B's ``val_s`` because
  Phase B shared CPU cores with other jobs, which inflated its CPU-bound eval time by up to
  ~2.5x on some workers (compute per step was unaffected; see TIMING_REPORT).
* a fixed per-run overhead ``run_overhead_s`` (model load, DataLoader startup, weight
  copies), set in the scenario file from Phase B's uncontended worker.
* a global calibration factor: every Phase B run is re-predicted with its own window
  counts (``backtest``), and costs are scaled by measured / predicted GPU time.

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


def _points(L: pd.Series, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    g = pd.Series(y.values, index=L.values).groupby(level=0).median().sort_index()
    return g.index.to_numpy(float), g.to_numpy(float)


def fit_phase_a(a: pd.DataFrame, batch_size: int) -> tuple[dict, dict]:
    """(model, method) -> step-time line; model -> per-window inference-time line (vs L)."""
    a = a.assign(L=a.context_length + a.horizon)
    ok = a[(a.status == "ok") & a.bf16 & (a.batch_size <= batch_size)]
    # Where batch_size OOMs, the FT loop micro-batches: use the largest batch that fit, scaled.
    ok = ok.loc[ok.groupby(["model", "method", "L"]).batch_size.idxmax()]
    ok = ok.assign(step_s=ok.step_s_median * batch_size / ok.batch_size)
    steps = {k: _points(g.L, g.step_s) for k, g in ok.groupby(["model", "method"])}
    inf = a[a.zs_infer_s_per_window.notna()]
    infer = {m: _points(g.L, g.zs_infer_s_per_window) for m, g in inf.groupby("model")}
    return steps, infer


def line(fit: tuple[np.ndarray, np.ndarray], L: float) -> float:
    """Piecewise-linear in L through the measured points; flat below the shortest,
    proportional to L beyond the longest."""
    Ls, ys = fit
    return float(np.interp(L, Ls, ys)) if L <= Ls[-1] else float(ys[-1] * L / Ls[-1])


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
    lo = max(f["min_steps"], sc.get("min_run_steps", 0))  # round-3 loop never stops before 300 steps
    steps = float(np.clip(f["s0"] + f["s1"] * np.log(budget), lo, f["max_steps"]))
    if (model, method) in step_fits and np.isfinite(f["k"]):
        per_step = f["k"] * line(step_fits[(model, method)], L)
    else:
        per_step = f["per_step_per_L"] * L
    inf = line(infer_fits[model], L)
    n_evals = 1 + steps / f["eval_every"]
    return fits.get("calibration", 1.0) * (steps * per_step + n_evals * sc["val_windows"] * inf
            + sc["test_windows"] * inf) + sc["run_overhead_s"]


def runs_per_cell(sc: dict) -> int:
    """Round 3: ``runs_per_cell`` (3 LRs at seed 0 + 2 more seeds = 5); round 2: HP trials x seeds."""
    return sc.get("runs_per_cell", sc.get("n_hp_trials", 1) * sc.get("n_seeds", 1))


def packing_speedups(path: Path) -> dict:
    """model -> best measured aggregate-throughput gain from k concurrent runs per GPU (A4),
    taken over k and mode (plain / MPS) at the method with the smaller gain (conservative)."""
    if not path.exists():
        return {}
    df = pd.read_json(path, lines=True)
    df = df[df.status == "ok"]
    if df.empty:
        return {}
    df = df.assign(rate=df.k / df.wall_s_mean)
    out = {}
    for model, g in df.groupby("model"):
        per_method = []
        for _, gm in g.groupby("method"):
            base = gm[gm.k == 1].rate
            if len(base):
                per_method.append(float(gm.rate.max() / base.iloc[0]))
        if per_method:
            out[model] = min(per_method)
    return out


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
            rows.append({"model": model, "method": method, "gpu_h": total * runs_per_cell(sc) / 3600})
    return pd.DataFrame(rows)


def backtest(b: pd.DataFrame, fits: dict) -> pd.DataFrame:
    """Predict every Phase B run with its own val/test window counts and compare with the
    measured GPU time, excluding the CPU-contended 'other' overhead (modelled separately)."""
    ok = b[b.status == "ok"]
    pred = [run_seconds(r.model, r.method, r.context_length + r.horizon, int(r.budget_effective), fits,
                        {"val_windows": r.n_val_windows, "test_windows": r.n_test_windows, "run_overhead_s": 0})
            for r in ok.itertuples()]
    actual = ok.compute_s + ok.data_s + ok.val_s + 2 * ok.zs_test_infer_s  # ZS and FT test passes
    return ok[["model", "method", "dataset"]].assign(pred_s=pred, actual_s=actual).dropna()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", type=Path, default=Path("results/timing"))
    ap.add_argument("--scenarios", type=Path, default=Path("configs/grid_scenarios.yaml"))
    ap.add_argument("--out", type=Path, default=None, help="also write the tables (markdown)")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.scenarios.read_text())
    a = load(args.timing / "raw" / "phaseA")
    b2, b3 = load(args.timing / "raw" / "phaseB"), load(args.timing / "raw" / "phaseB_r3")
    if len(b3):  # round-3 loop (two checkpoints, TF, grid-centre LRs) supersedes round 2 per (model, method)
        new_keys = set(zip(b3.model, b3.method))
        b2 = b2[[k not in new_keys for k in zip(b2.model, b2.method)]]
        b2 = b2.assign(phase="B_r2")
        b3 = b3.assign(phase="B_r3")
    b = pd.concat([b2, b3], ignore_index=True) if len(b3) else b2
    step_fits, infer_fits = fit_phase_a(a, cfg["batch_size"])
    fits = {"step": step_fits, "infer": infer_fits, "ft": fit_phase_b(b, step_fits, cfg["max_steps"])}

    bt = backtest(b, fits)
    calib = bt.actual_s.sum() / bt.pred_s.sum()
    by_ds = (bt.groupby("dataset").actual_s.sum() / bt.groupby("dataset").pred_s.sum()).round(2)
    fits["calibration"] = calib

    speedups = packing_speedups(Path(cfg.get("packing_results", "results/r3/packing/rows.jsonl")))
    days = (dt.date.fromisoformat(cfg["deadline"]) - dt.date.fromisoformat(cfg["start"])).days
    out = [f"Compute window {cfg['start']} → {cfg['deadline']}: {days} days "
           f"({days * 24 * 4:,} GPU-h on 4 GPUs, {days * 24 * 8:,} on 8; packing {cfg['packing']:.0%}).\n",
           f"Backtest on {len(bt)} Phase B runs: measured / predicted GPU time = {calib:.2f} "
           f"(per dataset: {', '.join(f'{k} {v}' for k, v in by_ds.items())}); "
           "all costs below are multiplied by it.\n",
           "Wall-clock columns: without / with the measured per-model packing speedup (A4: "
           + (", ".join(f"{m} ×{v:.2f}" for m, v in sorted(speedups.items())) or "not measured")
           + "; unmeasured models ×1).\n",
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
                  * runs_per_cell(sc))
        packed_h = float((br.gpu_h / br.model.map(lambda m: speedups.get(m, 1.0))).sum())
        w = {g: gpu_h / (g * cfg["packing"]) / 24 for g in (4, 8)}
        wp = {g: packed_h / (g * cfg["packing"]) / 24 for g in (4, 8)}
        out.append(f"| {name} | {n_runs:,} | {gpu_h:,.0f} | {w[4]:.1f} / {wp[4]:.1f} | {w[8]:.1f} / {wp[8]:.1f} | "
                   f"{'yes' if w[4] <= days else ('with packing' if wp[4] <= days else 'NO')} | {top} |")
        if sc.get("offloaded_models"):
            off = {**cfg["run_defaults"], **sc, "models": sc["offloaded_models"]}
            ob = scenario_cost(off, fits).dropna()
            out.append(f"| ↳ moved off the A5000s: {', '.join(sc['offloaded_models'])} | "
                       f"{len(sc['offloaded_models']) * len(sc['methods']) * len(sc['budgets']) * sc['n_datasets'] * runs_per_cell(sc):,} | "
                       f"{ob.gpu_h.sum():,.0f} A5000-equivalent | | | | per model: "
                       + ", ".join(f"{m} {v:,.0f}" for m, v in ob.groupby('model').gpu_h.sum().sort_values(ascending=False).items()) + " |")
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
