"""Part D: tables + figures for docs/PILOT_REPORT.md from results/pilot/rows (phase `pilot`).

Definitions (fixed before the pilot ran):
  run          one FT run; ZS / deployed / ft_effect test metrics on the same test windows.
  cell         (dataset, model, method, budget): 3 LRs at seed 0, then 2 more seeds at the LR with
               the best ft_effect val loss among non-diverged runs.
  gain         g = log(err_ZS / err_FT) per run (> 0 = FT helps), for err in {MASE, WQL} and
               FT in {deployed, ft_effect}.
  cell gain    mean +- sd over the 3 runs at the selected LR (seed 0, 1, 2).
  above noise  |mean gain| > 2 x seed sd.
Writes results/pilot/summary/{cells.csv, runs.csv, tables.md, numbers.json} and docs/figs/pilot/*.png.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

from tsfm_adapt.settings import get_settings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROWS = Path("results/pilot/rows")
OUT = Path("results/pilot/summary")
FIGS = Path("docs/figs/pilot")
DATA_ROOT = get_settings().pilot_data
ROLE = {"nar_pos": "positive control", "dysts": "OOD synthetic", "ecg": "OOD real", "electricity/H": "negative control"}
MODEL_ORDER = ["chronos2-28m", "chronos2-120m", "chronos3-25m", "chronos3-46m", "chronos3-156m", "toto2-4m",
               "toto2-22m", "toto2-313m", "timestral-5m", "timestral-28m", "timestral-123m", "timestral-209m",
               "moirai2-11m", "flowstate-r1.1", "kairos-23m", "timesfm25-200m", "timesfm3-331m", "tirex2-83m", "nbeats"]
SIZE_M = {m: float(m.split("-")[-1].rstrip("m")) if m.split("-")[-1].rstrip("m").replace(".", "").isdigit() else np.nan
          for m in MODEL_ORDER}
SIZE_M.update({"flowstate-r1.1": 18.5, "nbeats": np.nan})


def dname(name: str) -> str:
    return name.replace("custom:", "")


def load_runs() -> pd.DataFrame:
    fs = glob.glob(str(ROWS / "*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df = df[df.status == "ok"].copy()
    df["ds"] = df.dataset.map(dname)
    for e in ("mase", "wql"):
        for ck in ("ft", "dep"):
            df[f"g_{ck}_{e}"] = np.log(df[f"zs_{e}"] / df[f"{ck}_{e}"])
    df["gpu_min"] = df.gpu_s / 60
    return df


def cells(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(["ds", "model", "method", "budget"]):
        sel = g.selected_lr.dropna()
        r = {"ds": key[0], "model": key[1], "method": key[2], "budget": key[3],
             "n_runs": len(g), "gpu_min": g.gpu_min.sum(), "selection": g.selection.iloc[0] if "selection" in g else "",
             "zs_mase": g.zs_mase.iloc[0], "zs_wql": g.zs_wql.iloc[0], "zs_pce": g.zs_pce.iloc[0],
             "n_diverged": int(g.diverged.sum())}
        if len(sel) == 0:
            rows.append(r); continue
        lr = sel.iloc[0]
        s = g[np.isclose(g.lr, lr)]
        grid = sorted(g[g.stage == "lr"].lr.unique())
        r.update(selected_lr=lr, lr_index=int(np.argmin([abs(math.log(x / lr)) for x in grid])) if grid else -1,
                 n_seeds=len(s), steps_mean=s.steps.mean(), best_step_mean=s.best_step.mean(),
                 deployed_zs_frac=float((s.deployed_step == 0).mean()))
        for c in ("ft_mase", "ft_wql", "ft_pce", "dep_mase", "dep_wql", "dep_pce", "ft_iw80_rel", "zs_iw80_rel"):
            if c in s:
                r[c] = s[c].mean()
        for c in ("g_ft_mase", "g_dep_mase", "g_ft_wql", "g_dep_wql"):
            r[c] = s[c].mean()
            r[c + "_sd"] = s[c].std(ddof=1) if len(s) > 1 else np.nan
        rows.append(r)
    c = pd.DataFrame(rows)
    for k in ("ft", "dep"):
        c[f"above_noise_{k}"] = c[f"g_{k}_mase"].abs() > 2 * c[f"g_{k}_mase_sd"]
    return c


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"


def cell_table(c: pd.DataFrame, ds: str) -> list[str]:
    out = [f"| model | method | budget | ZS MASE | deployed MASE | ft_effect MASE | g_dep (MASE) | g_ft (MASE) mean ± sd | g_ft (WQL) | ZS / ft PCE | LR (grid idx) | steps | GPU-min |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    d = c[c.ds == ds].copy()
    d["mo"] = d.model.map({m: i for i, m in enumerate(MODEL_ORDER)})
    for _, r in d.sort_values(["mo", "method", "budget"]).iterrows():
        if not math.isfinite(r.get("g_ft_mase", np.nan)):
            out.append(f"| {r.model} | {r.method} | {r.budget} | {fmt(r.zs_mase)} | — | — | — | all diverged | — | — | — | — | {r.gpu_min:.1f} |")
            continue
        out.append(f"| {r.model} | {r.method} | {r.budget} | {fmt(r.zs_mase)} | {fmt(r.dep_mase)} | {fmt(r.ft_mase)} | "
                   f"{r.g_dep_mase:+.3f} | {r.g_ft_mase:+.3f} ± {fmt(r.g_ft_mase_sd)}{' *' if r.above_noise_ft else ''} | "
                   f"{r.g_ft_wql:+.3f} | {fmt(r.zs_pce)} / {fmt(r.get('ft_pce', np.nan))} | {r.selected_lr:.2g} ({r.lr_index}) | "
                   f"{r.steps_mean:.0f} | {r.gpu_min:.1f} |")
    return out


def fig_gain_heatmap(c: pd.DataFrame) -> None:
    dss = [d for d in ROLE if d in set(c.ds)]
    cols = [(m, b) for b in sorted(c.budget.unique()) for m in ("head", "lora", "full")]
    fig, axes = plt.subplots(1, len(dss), figsize=(4.2 * len(dss), 7), sharey=True, squeeze=False)
    models = [m for m in MODEL_ORDER if m in set(c.model) and m != "nbeats"]  # N-BEATS "ZS" = random init
    for ax, ds in zip(axes[0], dss):
        M = np.full((len(models), len(cols)), np.nan)
        for i, m in enumerate(models):
            for j, (meth, b) in enumerate(cols):
                v = c[(c.ds == ds) & (c.model == m) & (c.method == meth) & (c.budget == b)].g_ft_mase
                if len(v):
                    M[i, j] = v.iloc[0]
        lim = max(0.05, np.nanmax(np.abs(M))) if np.isfinite(M).any() else 1
        im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(cols)), [f"{m}\n{b}" for m, b in cols], fontsize=7)
        ax.set_yticks(range(len(models)), models, fontsize=8)
        ax.set_title(f"{ds} ({ROLE[ds]})", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, label="g = log(MASE_ZS / MASE_FT)")
    fig.suptitle("ft_effect gain per cell (mean over 3 seeds; blue = FT helps)")
    fig.tight_layout()
    fig.savefig(FIGS / "gain_heatmap.png", dpi=130)
    plt.close(fig)


def fig_noise(c: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for ds, g in c.groupby("ds"):
        ax.scatter(g.g_ft_mase_sd, g.g_ft_mase.abs(), s=12, label=f"{ds} ({ROLE.get(ds, '')})")
    x = np.linspace(0, np.nanmax(c.g_ft_mase_sd) if c.g_ft_mase_sd.notna().any() else 0.1, 10)
    ax.plot(x, 2 * x, "k--", lw=1, label="|gain| = 2 sd")
    ax.set_xlabel("seed sd of gain (3 seeds)")
    ax.set_ylabel("|mean gain| (ft_effect, MASE)")
    ax.legend(fontsize=7)
    ax.set_title("Gains vs seed-noise floor (one point per cell)")
    fig.tight_layout()
    fig.savefig(FIGS / "gain_vs_seed_noise.png", dpi=130)
    plt.close(fig)


def fig_positive(c: pd.DataFrame, oracle: dict | None) -> None:
    d = c[c.ds == "nar_pos"]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    models = [m for m in MODEL_ORDER if m in set(d.model)]
    x = np.arange(len(models))
    ax.scatter(x, [d[d.model == m].zs_mase.iloc[0] for m in models], marker="_", s=200, c="k", label="ZS")
    for k, (meth, b) in enumerate([(m, b) for b in sorted(d.budget.unique()) for m in ("head", "lora", "full")]):
        y = [d[(d.model == m) & (d.method == meth) & (d.budget == b)].ft_mase.mean() for m in models]
        ax.scatter(x + (k - 2.5) * 0.08, y, s=12, label=f"{meth} {b}")
    if oracle:
        ax.axhline(oracle["mase"], color="g", ls="--", label=f"oracle (noise floor) {oracle['mase']:.3f}")
    ax.set_xticks(x, models, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("test MASE")
    ax.set_title("Positive control: ZS vs ft_effect vs the Bayes-optimal oracle")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "positive_control.png", dpi=130)
    plt.close(fig)


def fig_size(c: pd.DataFrame) -> None:
    d = c[c.model != "nbeats"].copy()
    d["size"] = d.model.map(SIZE_M)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, meth in zip(axes, ("head", "lora", "full")):
        for (ds, b), g in d[d.method == meth].groupby(["ds", "budget"]):
            ax.scatter(g["size"], g.g_ft_mase, s=12, label=f"{ds} {b}")
        ax.set_xscale("log")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(meth)
        ax.set_xlabel("parameters (M)")
    axes[0].set_ylabel("gain (ft_effect, MASE)")
    axes[-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGS / "gain_vs_size.png", dpi=130)
    plt.close(fig)


ARIMA = Path("results/pilot/arima/rows")
MAX_STEPS = 2000


def extras(c: pd.DataFrame, df: pd.DataFrame) -> tuple[dict, list[str]]:
    """Breakdown tables: gain by method x budget, LR-grid edge selections, step-cap hits,
    references (N-BEATS from scratch, capped AutoARIMA)."""
    fm = c[(c.model != "nbeats") & c.g_ft_mase.notna()].copy()
    out: dict = {}
    lines = ["### Median ft_effect gain (MASE) and share of cells positive above noise, by method x budget", "",
             "| dataset | method | budget | n | median g_ft | positive above noise | median seed sd |", "|---|---|---|---|---|---|---|"]
    for (ds, meth, b), g in fm.groupby(["ds", "method", "budget"]):
        lines.append(f"| {ds} | {meth} | {b} | {len(g)} | {g.g_ft_mase.median():+.3f} | "
                     f"{((g.g_ft_mase > 0) & g.above_noise_ft).mean():.0%} | {g.g_ft_mase_sd.median():.4f} |")
    lines += ["", "### Selected LR position in the 3-point grid (0 = lowest, 2 = highest), foundation models", "",
              "| method | budget | n | idx 0 | idx 1 | idx 2 |", "|---|---|---|---|---|---|"]
    lr = {}
    for (meth, b), g in fm.groupby(["method", "budget"]):
        f = g.lr_index.value_counts(normalize=True)
        lr[f"{meth}_{b}"] = {int(k): float(v) for k, v in f.items()}
        lines.append(f"| {meth} | {b} | {len(g)} | {f.get(0, 0):.0%} | {f.get(1, 0):.0%} | {f.get(2, 0):.0%} |")
    out["lr_index_share"] = lr
    sel = df[(df.model != "nbeats") & df.selected_lr.notna() & np.isclose(df.lr, df.selected_lr)]
    cap = sel.assign(capped=sel.steps >= MAX_STEPS).groupby(["ds", "budget"]).capped.mean()
    out["step_cap_share"] = {f"{d}_{b}": float(v) for (d, b), v in cap.items()}
    lines += ["", f"### Share of selected-LR runs that reached the {MAX_STEPS}-step cap (no early stop)", "",
              "| dataset | budget 512 | budget 32768 |", "|---|---|---|"]
    for ds in [d for d in ROLE if d in set(sel.ds)]:
        lines.append(f"| {ds} | {cap.get((ds, 512), np.nan):.0%} | {cap.get((ds, 32768), np.nan):.0%} |")
    lines += ["", "### References: zero-shot / best FT foundation model vs N-BEATS (from scratch) and capped AutoARIMA (test MASE)", "",
              "| dataset | median FM ZS | best FM ZS | median FM ft 512 | best FM ft 512 | median FM ft 32768 | best FM ft 32768 | N-BEATS 512 | N-BEATS 32768 | AutoARIMA |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    ar = {}
    if ARIMA.exists() and glob.glob(str(ARIMA / "*.parquet")):
        a = pd.concat([pd.read_parquet(f) for f in glob.glob(str(ARIMA / "*.parquet"))])
        ar = dict(zip(a.dataset.map(dname), a.zs_mase))
    refs = {}
    for ds in [d for d in ROLE if d in set(c.ds)]:
        d = fm[fm.ds == ds]
        zs = d.groupby("model").zs_mase.first()
        nb = c[(c.ds == ds) & (c.model == "nbeats")].set_index("budget").ft_mase
        r = {"fm_zs_median": float(zs.median()), "fm_zs_best": float(zs.min()),
             "nbeats_512": float(nb.get(512, np.nan)), "nbeats_32768": float(nb.get(32768, np.nan)),
             "arima": float(ar.get(ds, np.nan))}
        for b in (512, 32768):
            r[f"fm_ft_median_{b}"] = float(d[d.budget == b].ft_mase.median())
            r[f"fm_ft_best_{b}"] = float(d[d.budget == b].ft_mase.min())
        refs[ds] = r
        lines.append(f"| {ds} | {r['fm_zs_median']:.3f} | {r['fm_zs_best']:.3f} | {r['fm_ft_median_512']:.3f} | {r['fm_ft_best_512']:.3f} | "
                     f"{r['fm_ft_median_32768']:.3f} | {r['fm_ft_best_32768']:.3f} | {r['nbeats_512']:.3f} | {r['nbeats_32768']:.3f} | {r['arima']:.3f} |")
    out["references"] = refs
    # per-model median OOD gain (skeptic check)
    ood = fm[fm.ds.isin(["dysts", "ecg"])]
    out["per_model_median_ood_gain"] = {m: float(v) for m, v in ood.groupby("model").g_ft_mase.median().items()}
    neg = fm[fm.ds == "electricity/H"]
    if len(neg):
        lines += ["", "### Negative control: per-model median ft_effect / deployed gain (MASE)", "",
                  "| model | median g_ft | median g_dep | max g_ft | cells deployed = ZS |", "|---|---|---|---|---|"]
        for m in [m for m in MODEL_ORDER if m in set(neg.model)]:
            g = neg[neg.model == m]
            lines.append(f"| {m} | {g.g_ft_mase.median():+.3f} | {g.g_dep_mase.median():+.3f} | {g.g_ft_mase.max():+.3f} | {g.deployed_zs_frac.mean():.0%} |")
    pc = Path("results/pilot/pctrl/rows")
    if glob.glob(str(pc / "*.parquet")):
        d = pd.concat([pd.read_parquet(f) for f in glob.glob(str(pc / "*.parquet"))])
        base = c[(c.ds == "nar_pos") & (c.budget == 32768)][["model", "method", "ft_mase", "steps_mean"]]
        d = d.merge(base, on=["model", "method"], suffixes=("", "_pilot"))
        lines += ["", "### Positive-control diagnostic (nar_pos, 32768, seed 0): 10000-step cap, patience 20, LR = grid top x {1, 4}", "",
                  "| model | method | pilot ft MASE (3 seeds) | pilot steps | x1: ft MASE / steps | x4: ft MASE / steps |", "|---|---|---|---|---|---|"]
        for (m, meth), g in d.groupby(["model", "method"]):
            r = {k: g[g.lr_mult == k] for k in (1, 4)}
            cell = lambda k: (f"{r[k].ft_mase.iloc[0]:.3f} / {int(r[k].steps.iloc[0])}" + (" (cap)" if r[k].steps.iloc[0] >= 10000 else "")) if len(r[k]) else "—"
            lines.append(f"| {m} | {meth} | {g.ft_mase_pilot.iloc[0]:.3f} | {g.steps_mean.iloc[0]:.0f} | {cell(1)} | {cell(4)} |")
        best = d.groupby(["model", "method"]).ft_mase.min()
        out["pctrl"] = {"n_runs": len(d), "best_mase": float(d.ft_mase.min()),
                        "median_rel_improvement_vs_pilot": float((1 - best / d.groupby(["model", "method"]).ft_mase_pilot.first()).median()),
                        "gpu_h": float(d.gpu_s.sum() / 3600)}
    return out, lines


def main() -> None:
    import sys

    global ROWS, OUT, FIGS
    if len(sys.argv) > 1:  # rows dir, summary dir, figs dir (testing)
        ROWS, OUT, FIGS = map(Path, sys.argv[1:4])
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    df = load_runs()
    c = cells(df)
    df.to_csv(OUT / "runs.csv", index=False)
    c.to_csv(OUT / "cells.csv", index=False)
    oracle = None
    meta = DATA_ROOT / "nar_pos.json"
    if meta.exists():
        oracle = json.loads(meta.read_text()).get("oracle_test")
    nums = {"n_runs": len(df), "n_cells": len(c), "gpu_h": float(df.gpu_s.sum() / 3600),
            "oracle": oracle, "per_dataset": {}}
    lines = []
    for ds in [d for d in ROLE if d in set(c.ds)]:
        d = c[(c.ds == ds) & c.g_ft_mase.notna()]
        fm = d[d.model != "nbeats"]
        per = {"role": ROLE[ds], "n_cells": len(d),
               "median_g_ft_mase": float(fm.g_ft_mase.median()), "median_g_dep_mase": float(fm.g_dep_mase.median()),
               "median_g_ft_wql": float(fm.g_ft_wql.median()),
               "frac_above_noise_ft": float(fm.above_noise_ft.mean()),
               "frac_positive_above_noise_ft": float(((fm.g_ft_mase > 0) & fm.above_noise_ft).mean()),
               "frac_deployed_is_zs": float(fm.deployed_zs_frac.mean()),
               "median_seed_sd": float(fm.g_ft_mase_sd.median()),
               "gpu_h": float(df[df.ds == ds].gpu_s.sum() / 3600)}
        by_model = fm.groupby("model").apply(lambda g: ((g.g_ft_mase > 0) & g.above_noise_ft).mean(), include_groups=False)
        per["models_majority_positive_above_noise"] = int((by_model > 0.5).sum())
        per["n_models"] = int(by_model.size)
        if ds == "nar_pos" and oracle:
            big = fm[fm.budget == fm.budget.max()]
            per["oracle_mase"] = oracle["mase"]
            per["best_ft_mase_at_max_budget"] = float(big.ft_mase.min())
            per["median_ft_mase_at_max_budget"] = float(big.ft_mase.median())
            per["median_excess_over_oracle_at_max_budget"] = float((big.ft_mase / oracle["mase"] - 1).median())
            per["median_zs_mase"] = float(fm.zs_mase.median())
        nums["per_dataset"][ds] = per
        lines += [f"### {ds} ({ROLE[ds]})", ""] + cell_table(c, ds) + [""]
    ex, ex_lines = extras(c, df)
    nums.update(ex)
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")
    (OUT / "breakdown.md").write_text("\n".join(ex_lines) + "\n")
    (OUT / "numbers.json").write_text(json.dumps(nums, indent=1, default=float))
    fig_gain_heatmap(c)
    fig_noise(c)
    fig_positive(c, oracle)
    fig_size(c)
    print(json.dumps(nums, indent=1, default=float))


if __name__ == "__main__":
    main()
