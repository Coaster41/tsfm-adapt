"""diag4096 item 4: re-run the A8 grid cost model with the measured step distributions.

Reuses scripts/estimate_grid_cost.py unchanged (Phase A step/inference fits, Phase B fits for the
small budgets, backtest calibration, A4 packing speedups). Only the number of steps per run, the
eval cadence and the runs per cell change:

* budget 4096: Arm A's measured stop steps at patience 6, truncated at the cap (``c{cap}_steps``),
  per (model, method), mean of the ecg and nar_pos means. LR-stage runs use the mean over the grid's
  LRs; the 2 extra seeds use the selected-LR run's steps. Other patiences: scaled per method by
  Arm C's emulated stop(p, cap) / stop(6, cap) (median over its 7 models).
* budget 32768: the 4096 steps x the per-method median of Arm B stop(p, cap) / Arm C stop(p, cap)
  over the 7 shared models.
* budgets 64 and 512: A8's fitted steps (cap 2000, eval 50 / patience 5) x 0.8 (A5: median steps
  400 vs 500 under 25/6 vs 50/5), floor 175 (25 x 7 evaluations).
* eval every 25; runs per cell = grid points + 2 seeds (4-point grid at 64/512).
* datasets: 25, horizon 48, context 512 or 2048 (v5 §3.3); a 50/50 mix is the central figure.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, "scripts")
from diag4096_report import CAPS, emulate, load, parse_hist, select  # noqa: E402

spec = importlib.util.spec_from_file_location("egc", "scripts/estimate_grid_cost.py")
egc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(egc)

ALL18 = ["chronos2-28m", "chronos3-25m", "toto2-22m", "timestral-28m", "moirai2-11m", "flowstate-r1.1", "kairos-23m",
         "timestral-5m", "timestral-123m", "timestral-209m", "chronos3-46m", "chronos3-156m",
         "toto2-4m", "toto2-313m", "chronos2-120m", "timesfm25-200m", "timesfm3-331m", "tirex2-83m"]
OFF = ["chronos3-156m", "toto2-313m", "timesfm25-200m", "timesfm3-331m", "tirex2-83m"]  # timestral-209m stays
METHODS = ["head", "lora", "full"]
EVAL_EVERY = 25


def fits():
    cfg = yaml.safe_load(Path("configs/grid_scenarios.yaml").read_text())
    a = egc.load(Path("results/timing/raw/phaseA"))
    b2, b3 = egc.load(Path("results/timing/raw/phaseB")), egc.load(Path("results/timing/raw/phaseB_r3"))
    keys = set(zip(b3.model, b3.method))
    b = pd.concat([b2[[k not in keys for k in zip(b2.model, b2.method)]], b3], ignore_index=True)
    step_fits, infer_fits = egc.fit_phase_a(a, cfg["batch_size"])
    f = {"step": step_fits, "infer": infer_fits, "ft": egc.fit_phase_b(b, step_fits, cfg["max_steps"])}
    bt = egc.backtest(b, f)
    f["calibration"] = bt.actual_s.sum() / bt.pred_s.sum()
    return f, cfg, egc.packing_speedups(Path(cfg["packing_results"]))


def steps_4096(a: pd.DataFrame, cap: int, grid: list[int]) -> pd.DataFrame:
    """Per (model, method): mean LR-stage steps over ``grid`` and the selected-LR run's steps (patience 6)."""
    rows = []
    for (ds, m, meth), g in a.groupby(["ds", "model", "method"]):
        gg = g[g.lr_idx.isin(grid)]
        if gg.empty:
            continue
        s = select(g, cap, grid)
        rows.append({"ds": ds, "model": m, "method": meth, "lr_steps": gg[f"c{cap}_steps"].mean(),
                     "sel_steps": (s[f"c{cap}_steps"] if s is not None else gg[f"c{cap}_steps"].mean())})
    return pd.DataFrame(rows).groupby(["model", "method"])[["lr_steps", "sel_steps"]].mean().reset_index()


def emul_stops(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        st, v = parse_hist(r.val_history)
        for p in (6, 12, 20):
            for c in CAPS:
                e = emulate(st, v, p, c, r.steps if r.diverged else None)
                rows.append({"model": r.model, "method": r.method, "patience": p, "cap": c, "stop": max(e["stop"], 1)})
    return pd.DataFrame(rows)


def run_s(model, method, L, steps, f, val_windows=512, test_windows=1000, overhead=5.0) -> float | None:
    st, inf, ft = f["step"], f["infer"], f["ft"]
    fm = ft.get((model, method))
    if fm is None or model not in inf:
        return None
    per_step = fm["k"] * egc.line(st[(model, method)], L) if (model, method) in st and np.isfinite(fm["k"]) else fm["per_step_per_L"] * L
    i = egc.line(inf[model], L)
    return f["calibration"] * (steps * per_step + (1 + steps / EVAL_EVERY) * val_windows * i + test_windows * i) + overhead


def small_steps(model, method, budget, f) -> float:
    fm = f["ft"][(model, method)]
    s = float(np.clip(fm["s0"] + fm["s1"] * np.log(budget), max(fm["min_steps"], 300), 2000))
    return max(175.0, 0.8 * s)


def project(a, bC, bB, cap: int, patience: int, grid4096: list[int], contexts=(512, 2048)) -> pd.DataFrame:
    f, cfg, speed = fits()
    s4 = steps_4096(a, cap, grid4096).set_index(["model", "method"])
    eC, eB = emul_stops(bC), emul_stops(bB)
    ratio_p = {}
    ratio_b = {}
    for meth in METHODS:
        mc = "lora" if meth == "head" else meth  # Arms B/C have no head runs: head uses LoRA's ratios
        c = eC[(eC.method == mc) & (eC.cap == cap)]
        ratio_p[meth] = float((c[c.patience == patience].set_index("model").stop / c[c.patience == 6].set_index("model").stop).median())
        bb = eB[(eB.method == mc) & (eB.cap == cap) & (eB.patience == patience)].set_index("model").stop
        cc = c[c.patience == patience].set_index("model").stop
        ratio_b[meth] = float((bb / cc).dropna().median())
    rows = []
    for model in ALL18:
        for meth in METHODS:
            if (model, meth) not in s4.index:
                continue
            for C in contexts:
                L = C + 48
                tot = 0.0
                for budget in (64, 512, 4096, 32768):
                    if budget in (64, 512):
                        s = small_steps(model, meth, budget, f)
                        runs = [(s, 4), (s, 2)]
                    else:
                        r = s4.loc[(model, meth)]
                        k = ratio_p[meth] * (ratio_b[meth] if budget == 32768 else 1.0)
                        n_lr = len(grid4096) if budget == 4096 else 3
                        runs = [(min(cap, r.lr_steps * k), n_lr), (min(cap, r.sel_steps * k), 2)]
                    for s, n in runs:
                        x = run_s(model, meth, L, s, f)
                        tot += np.nan if x is None else x * n * 25
                rows.append({"model": model, "method": meth, "context": C, "gpu_h": tot / 3600, "speedup": speed.get(model, 1.0)})
    return pd.DataFrame(rows), ratio_p, ratio_b, cfg


def summarize(p: pd.DataFrame, packing: float) -> dict:
    out = {}
    for name, models in (("all_a5000", ALL18), ("split_markov2", [m for m in ALL18 if m not in OFF]), ("offloaded", OFF)):
        d = p[p.model.isin(models)]
        for C, g in list(d.groupby("context")) + [("mix", d)]:
            gh = g.gpu_h.sum() / (2 if C == "mix" else 1)
            packed = (g.gpu_h / g.speedup).sum() / (2 if C == "mix" else 1)
            out[(name, C)] = {"gpu_h": gh, "days4": gh / (4 * packing) / 24, "days8": gh / (8 * packing) / 24,
                              "days4_packed": packed / (4 * packing) / 24}
    return out


def main() -> None:
    a, bC, bB = load("A"), load("C"), load("B")
    lines = ["| scenario | cap (≥4096) | 4096 grid | context | GPU-h | days on 4 GPUs (plain / packed) | days on 8 GPUs |", "|---|---|---|---|---|---|---|"]
    res = {}
    patience = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    for cap in (5000, 10000):
        for gname, grid in (("3-pt", [1, 2, 3]), ("5-pt", [0, 1, 2, 3, 4])):
            p, rp, rb, cfg = project(a, bC, bB, cap, patience, grid)
            s = summarize(p, cfg["packing"])
            res[(cap, gname)] = s
            for (name, C), v in s.items():
                lines.append(f"| {name} | {cap} | {gname} | {C} | {v['gpu_h']:,.0f} | {v['days4']:.1f} / {v['days4_packed']:.1f} | {v['days8']:.1f} |")
    lines += ["", f"Patience {patience}; step ratios (patience vs 6, from Arm C): {rp}; 32768 vs 4096 (Arm B / Arm C): {rb}."]
    Path("results/diag4096/summary").mkdir(parents=True, exist_ok=True)
    Path("results/diag4096/summary/cost.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
