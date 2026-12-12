"""Merge raw timing rows into results/timing/summary/*.parquet and print markdown tables.

    python scripts/summarize_timing.py --timing results/timing > results/timing/summary/tables.md
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd


def load(d: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(d / "rows" / "*.parquet")))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if "cfg_method" in df:  # early Phase B rows only carried the method as cfg_method
        df["method"] = df.get("method", pd.Series(index=df.index, dtype=object)).fillna(df.cfg_method)
    return df


def with_physical_gpu(df: pd.DataFrame, uuid_map: Path) -> pd.DataFrame:
    if "gpu_uuid" not in df or not uuid_map.exists():
        return df
    m = pd.read_csv(uuid_map, header=None, names=["phys_gpu", "gpu_uuid"], skipinitialspace=True)
    return df.merge(m, on="gpu_uuid", how="left")


def fmt(x, spec=".3f"):
    return "–" if pd.isna(x) else format(x, spec)


def phase_a_table(a: pd.DataFrame) -> str:
    ok = a[(a.status == "ok") & a.bf16 & (a.batch_size == 32)]
    mb = a[a.status == "max_batch"]
    lines = ["| model | method | trainable | step s (bs32) short / med / long | peak GB (bs32) short / med / long | max batch short / med / long | ZS ms/window short / med / long | bf16 ok |",
             "|---|---|---|---|---|---|---|---|"]
    for (model, method), g in a.groupby(["model", "method"], sort=False):
        o, m = ok[(ok.model == model) & (ok.method == method)], mb[(mb.model == model) & (mb.method == method)]
        zs = mb[mb.model == model]

        def by(df, col, s, scale=1.0, spec=".3f"):
            v = df[df.setting == s][col]
            return fmt(v.iloc[0] * scale, spec) if len(v) and pd.notna(v.iloc[0]) else ("OOM" if col != "zs_infer_s_per_window" else "–")

        st = " / ".join(by(o, "step_s_median", s) for s in ("short", "medium", "long"))
        pk = " / ".join(by(o, "peak_mem_mb", s, 1 / 1024, ".1f") for s in ("short", "medium", "long"))
        bs = " / ".join(str(int(v)) if v else "OOM@8" for v in [m[m.setting == s].batch_size.iloc[0] if len(m[m.setting == s]) else 0 for s in ("short", "medium", "long")])
        inf = " / ".join(by(zs[zs.zs_infer_s_per_window.notna()], "zs_infer_s_per_window", s, 1e3, ".2f") for s in ("short", "medium", "long"))
        fin = a[(a.model == model) & (a.method == method) & (a.status == "ok")].loss_finite
        bf = "yes" if len(fin) and fin.all() else ("NaN loss" if len(fin) else "–")
        tr = g.trainable_params.dropna()
        lines.append(f"| {model} | {method} | {int(tr.iloc[0]) / 1e6:.2f}M | {st} | {pk} | {bs} | {inf} | {bf} |")
    return "\n".join(lines)


def phase_b_table(b: pd.DataFrame) -> str:
    ok = b[b.status == "ok"].copy()
    ok["gpu_min"] = (ok.wall_s + ok.model_load_s + ok.data_prep_s + 2 * ok.zs_test_infer_s) / 60
    ok["val_frac"] = ok.val_s / ok.wall_s
    ok["data_frac"] = ok.data_s / (ok.data_s + ok.compute_s)
    ok["other_frac"] = (ok.wall_s - ok.compute_s - ok.data_s - ok.val_s) / ok.wall_s
    ok["dmase"] = ok.ft_mase - ok.zs_mase
    lines = ["| model | method | budget | n | steps (median, range) | early-stopped | GPU-min/run median (max) | val share | data share | other share | s/step | ZS→FT MASE (median Δ) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (model, method, budget), g in ok.groupby(["model", "method", "budget_requested"], sort=False):
        lines.append(
            f"| {model} | {method} | {budget} | {len(g)} | {g.steps.median():.0f} ({g.steps.min()}–{g.steps.max()}) | "
            f"{g.early_stopped.mean():.0%} | {g.gpu_min.median():.1f} ({g.gpu_min.max():.1f}) | {g.val_frac.median():.0%} | "
            f"{g.data_frac.median():.0%} | {g.other_frac.median():.0%} | {(g.compute_s / g.steps).median():.3f} | {g.zs_mase.median():.3f}→{g.ft_mase.median():.3f} ({g.dmase.median():+.3f}) |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", type=Path, default=Path("results/timing"))
    args = ap.parse_args()
    out = args.timing / "summary"
    out.mkdir(parents=True, exist_ok=True)
    uuid_map = args.timing / "gpu_uuid_map.csv"
    for phase in ("smoke", "phaseA", "phaseB", "arima"):
        df = with_physical_gpu(load(args.timing / "raw" / phase), uuid_map)
        if len(df):
            df.to_parquet(out / f"{phase}.parquet", index=False)
            shared = int(df.get("gpu_shared", pd.Series(dtype=bool)).fillna(False).sum())
            errors = df[df.status.astype(str).str.startswith("error")]
            print(f"\n## {phase}: {len(df)} rows, {shared} flagged gpu_shared, {len(errors)} errors\n")
            for r in errors.itertuples():
                print(f"- {r.task_id}: {str(r.status)[:200]}")
            if phase == "phaseA":
                print(phase_a_table(df))
            if phase == "phaseB":
                print(phase_b_table(df))
            if phase == "arima":
                cols = ["dataset", "horizon", "n_test_windows", "fit_predict_s_per_window_median", "zs_mase", "zs_wql"]
                print(df[cols].to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
