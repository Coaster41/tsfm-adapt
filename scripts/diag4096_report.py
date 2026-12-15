"""diag4096 summaries: tables -> results/diag4096/summary/, figures -> docs/figs/diag4096/.

PREREGISTRATION HYGIENE: ecg test metrics are dropped at load time (``load``) and never
reach a table, figure or printout. Every ecg analysis uses validation loss, step counts and
coverage only. nar_pos test metrics may be reported.

Selection (as in the main grid, v5 §5.4): at seed 0, the LR with the lowest ft_effect
validation loss among non-diverged runs with best_step > 0; ties -> the lower LR. At cap c the
run is truncated at c (``c{c}_*`` columns: exactly what a run with max_steps = c would give).
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("results/diag4096")
OUT = ROOT / "summary"
FIGS = Path("docs/figs/diag4096")
CAPS = (2000, 5000, 10000)
METHODS = ("head", "lora", "full")
MULT = {0: "1/16", 1: "1/4", 2: "1", 3: "4", 4: "16"}
SAFE_CAP_SUFFIX = {"steps", "best_step", "best_val", "diverged", "early_stopped", "windows_seen_distinct", "window_cov",
                   "entities_in_draw", "entities_seen", "entity_cov", "series_seen"}
# MIT-BIH contamination codes (data/contamination.csv, row 23) -> checkpoints coded N
FAMILY = {"chronos2": "Chronos-2", "chronos3": "Chronos-3", "timesfm25": "TimesFM-2.5", "timesfm3": "TimesFM-3",
          "toto2": "Toto-2", "timestral": "Timestral", "tirex2": "TiRex-2", "moirai2": "Moirai-2",
          "flowstate": "FlowState", "kairos": "Kairos"}


def is_test_col(c: str) -> bool:
    """Columns computed from test targets: zs_/ft_/dep_ metrics and c{cap}_ metrics."""
    m = re.match(r"^(c\d+)_(.+)$", c)
    if m:
        return m.group(2) not in SAFE_CAP_SUFFIX
    return bool(re.match(r"^(zs|ft|dep)_", c)) and c not in ("zs_val_loss",)


def load(arm: str) -> pd.DataFrame:
    fs = glob.glob(str(ROOT / f"arm{arm}" / "rows" / "*.parquet"))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df = df[df.status == "ok"].copy()
    df["ds"] = df.dataset.str.replace("custom:", "", regex=False)
    test = [c for c in df.columns if is_test_col(c)]
    df.loc[df.ds == "ecg", test] = np.nan  # hygiene: ecg test metrics never leave the row files
    assert df.loc[df.ds == "ecg", test].isna().all().all()
    return df


def n_coded(model: str) -> bool:
    """True if the model's family is coded N for MIT-BIH in data/contamination.csv ("?" and absent = not N)."""
    c = pd.read_csv("data/contamination.csv")
    row = c[c.dataset == "MIT-BIH Arrhythmia"].iloc[0]
    fam = family_of(model)
    return fam in row.index and str(row[fam]).strip() == "N"


def family_of(model: str) -> str:
    for k, v in sorted(FAMILY.items(), key=lambda kv: -len(kv[0])):
        if model.startswith(k):
            return v
    return model


# ---------------------------------------------------------------- selection

def select(g: pd.DataFrame, cap: int, idxs) -> pd.Series | None:
    """Selected run among lr_idx in ``idxs`` at cap ``cap`` (validation only)."""
    t = f"c{cap}"
    v = g[g.lr_idx.isin(idxs) & ~g[f"{t}_diverged"].astype(bool) & (g[f"{t}_best_step"] > 0)]
    if v.empty:
        return None
    return v.sort_values([f"{t}_best_val", "lr_idx"]).iloc[0]


def selection_table(a: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, m, meth), g in a.groupby(["ds", "model", "method"]):
        avail = sorted(g.lr_idx.unique())
        for cap in CAPS:
            s3 = select(g, cap, [1, 2, 3])
            s5 = select(g, cap, avail) if len(avail) == 5 else None
            r = {"ds": ds, "model": m, "method": meth, "cap": cap, "n_coded": n_coded(m) if ds == "ecg" else np.nan,
                 "sel3": np.nan if s3 is None else int(s3.lr_idx), "sel5": np.nan if s5 is None else int(s5.lr_idx),
                 "n_diverged": int(g[f"c{cap}_diverged"].astype(bool).sum())}
            if s3 is not None and s5 is not None:
                t = f"c{cap}"
                r["val_regret3"] = s3[f"{t}_best_val"] / s5[f"{t}_best_val"] - 1  # >= 0 by construction
                if ds != "ecg":
                    r["mase_regret3"] = s3[f"{t}_mase"] / s5[f"{t}_mase"] - 1
            if s3 is not None:
                r["sel3_val"] = s3[f"c{cap}_best_val"]
                if ds != "ecg":
                    r["sel3_mase"], r["sel3_wql"] = s3[f"c{cap}_mase"], s3[f"c{cap}_wql"]
            rows.append(r)
    return pd.DataFrame(rows)


def edge_shares(sel: pd.DataFrame, cap: int) -> list[str]:
    out = [f"| dataset | subset | method | pairs | bottom (×1/4) | top (×4) |", "|---|---|---|---|---|---|"]
    s = sel[(sel.cap == cap) & sel.sel3.notna()]
    for ds in ("ecg", "nar_pos"):
        subsets = [("all", s.ds == ds)] + ([("N-coded (13 models)", (s.ds == ds) & (s.n_coded == True))] if ds == "ecg" else [])  # noqa: E712
        for name, mask in subsets:
            for meth in METHODS + ("all",):
                g = s[mask & ((s.method == meth) if meth != "all" else True)]
                if len(g):
                    out.append(f"| {ds} | {name} | {meth} | {len(g)} | {(g.sel3 == 1).mean():.0%} ({(g.sel3 == 1).sum()}) | "
                               f"{(g.sel3 == 3).mean():.0%} ({(g.sel3 == 3).sum()}) |")
    return out


def five_point(sel: pd.DataFrame, cap: int) -> list[str]:
    s = sel[(sel.cap == cap) & (sel.ds == "ecg") & sel.sel5.notna()]
    out = ["| method | pairs | outside {1/4,1,4} | at ×1/16 | at ×16 | val regret of 3-pt: median | max | share > 0.5% |",
           "|---|---|---|---|---|---|---|---|"]
    for meth in METHODS + ("all",):
        g = s if meth == "all" else s[s.method == meth]
        if len(g):
            r = g.val_regret3
            out.append(f"| {meth} | {len(g)} | {(~g.sel5.isin([1, 2, 3])).mean():.0%} | {(g.sel5 == 0).mean():.0%} | "
                       f"{(g.sel5 == 4).mean():.0%} | {r.median():.2%} | {r.max():.2%} | {(r > 0.005).mean():.0%} |")
    return out


# ---------------------------------------------------------------- step cap (Arm A)

def cap_tables(a: pd.DataFrame, sel: pd.DataFrame, grid: str) -> tuple[list[str], pd.DataFrame]:
    """At the LR selected at cap 10000 (3- or 5-point), steps and cap effects."""
    col = "sel3" if grid == "3" else "sel5"
    s = sel[(sel.cap == 10000) & sel[col].notna()]
    runs = a.merge(s[["ds", "model", "method", col]], left_on=["ds", "model", "method", "lr_idx"],
                   right_on=["ds", "model", "method", col])
    out = [f"| dataset | method | runs | best step median / p90 / max | stop step median / p90 / max | hit 2000 | hit 5000 | hit 10000 |",
           "|---|---|---|---|---|---|---|---|"]
    for (ds, meth), g in runs.groupby(["ds", "method"]):
        bs, st = g.c10000_best_step, g.c10000_steps
        hit = {c: ((g.c10000_steps >= c) & ~g.c10000_diverged.astype(bool)).mean() for c in CAPS}
        out.append(f"| {ds} | {meth} | {len(g)} | {bs.median():.0f} / {bs.quantile(.9):.0f} / {bs.max():.0f} | "
                   f"{st.median():.0f} / {st.quantile(.9):.0f} / {st.max():.0f} | {hit[2000]:.0%} | {hit[5000]:.0%} | {hit[10000]:.0%} |")
    out += ["", "Gain from raising the cap (same run truncated; positive = the longer cap is better). "
            "ecg: validation loss, g = log(L_short / L_long). nar_pos: test MASE / WQL, g = log(err_short / err_long).", "",
            "| dataset | method | 2000→5000 median | max | 5000→10000 median | max | 2000→10000 median | max | share > 0.5% (2000→10000) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for (ds, meth), g in runs.groupby(["ds", "method"]):
        for metric in (["best_val"] if ds == "ecg" else ["best_val", "mase", "wql"]):
            v = {c: g[f"c{c}_{metric}"] for c in CAPS}
            d1, d2, d3 = np.log(v[2000] / v[5000]), np.log(v[5000] / v[10000]), np.log(v[2000] / v[10000])
            lab = {"best_val": "val loss", "mase": "test MASE", "wql": "test WQL"}[metric]
            out.append(f"| {ds} ({lab}) | {meth} | {d1.median():+.2%} | {d1.max():+.2%} | {d2.median():+.2%} | {d2.max():+.2%} | "
                       f"{d3.median():+.2%} | {d3.max():+.2%} | {(d3 > 0.005).mean():.0%} |")
    return out, runs


# ---------------------------------------------------------------- Arms B/C: patience x cap emulation

def parse_hist(h: str) -> tuple[np.ndarray, np.ndarray]:
    st, v = zip(*(x.split(":") for x in h.split(";")))
    return np.array(st, int), np.array(v, float)


def emulate(steps: np.ndarray, vals: np.ndarray, patience: int | None, cap: int, diverged_at: int | None) -> dict:
    """Replay early stopping on a no-early-stop validation curve (eval at 0, 25, 50, ...)."""
    best, bstep, bad = np.inf, 0, 0
    stop = 0
    for s, v in zip(steps, vals):
        if s == 0:
            continue
        if s > cap:
            break
        stop = s
        if not np.isfinite(v):
            return {"best": best, "best_step": bstep, "stop": s, "diverged": True, "hit": False}
        if v < best:
            best, bstep, bad = v, s, 0
        else:
            bad += 1
            if patience is not None and bad >= patience:
                return {"best": best, "best_step": bstep, "stop": s, "diverged": False, "hit": False}
    div = diverged_at is not None and diverged_at <= cap
    return {"best": best, "best_step": bstep, "stop": stop, "diverged": div, "hit": (stop >= cap) and not div}


def emulation_table(b: pd.DataFrame, label: str) -> tuple[list[str], pd.DataFrame]:
    rows = []
    for r in b.itertuples():
        st, v = parse_hist(r.val_history)
        dv = r.steps if r.diverged else None
        ref = emulate(st, v, None, 10000, dv)
        for p in (6, 12, 20):
            for c in CAPS:
                e = emulate(st, v, p, c, dv)
                rows.append({"model": r.model, "method": r.method, "patience": p, "cap": c, "ratio": e["best"] / ref["best"] - 1,
                             "best_step": e["best_step"], "stop": e["stop"], "hit": e["hit"], "diverged": e["diverged"],
                             "ref_best_step": ref["best_step"]})
    e = pd.DataFrame(rows)
    out = [f"{label}: r = L(cap, patience) / L(10000, no early stop) − 1 (validation loss; 0 = no loss from stopping early).", "",
           "| method | patience | cap | runs | r median | r p90 | r max | cap-hit rate | median stop step |", "|---|---|---|---|---|---|---|---|---|"]
    for (meth, p, c), g in e.groupby(["method", "patience", "cap"]):
        out.append(f"| {meth} | {p} | {c} | {len(g)} | {g.ratio.median():.2%} | {g.ratio.quantile(.9):.2%} | {g.ratio.max():.2%} | "
                   f"{g.hit.mean():.0%} | {g.stop.median():.0f} |")
    return out, e


# ---------------------------------------------------------------- coverage

def expected_cov(n_draws: float, b: int) -> float:
    return 1 - np.exp(-n_draws / b)


def coverage_table(runs4096: pd.DataFrame, bem: pd.DataFrame | None, b_rows: pd.DataFrame | None) -> list[str]:
    out = ["Coverage up to the ft_effect step (selected-LR runs). Windows: distinct sampled windows / budget draw. "
           "Entities: share of the draw's entities (ecg: MIT-BIH records; nar_pos: series) with ≥ 1 sampled window.", "",
           "| budget | dataset | method | runs | ft_effect step median | window coverage median (min–max) | entity coverage median (min) | with-replacement expectation at the median step |",
           "|---|---|---|---|---|---|---|---|"]
    for (ds, meth), g in runs4096.groupby(["ds", "method"]):
        out.append(f"| 4096 | {ds} | {meth} | {len(g)} | {g.c10000_best_step.median():.0f} | {g.c10000_window_cov.median():.1%} "
                   f"({g.c10000_window_cov.min():.1%}–{g.c10000_window_cov.max():.1%}) | {g.c10000_entity_cov.median():.0%} ({g.c10000_entity_cov.min():.0%}) | "
                   f"{expected_cov(32 * g.c10000_best_step.median(), 4096):.1%} |")
    if b_rows is not None and len(b_rows):
        for meth, g in b_rows.groupby("method"):
            out.append(f"| 32768 (Arm B, patience 6, cap 10000 emulated) | ecg | {meth} | {len(g)} | {g.cov_step.median():.0f} | "
                       f"{g.cov_window.median():.1%} ({g.cov_window.min():.1%}–{g.cov_window.max():.1%}) | {g.cov_entity.median():.0%} ({g.cov_entity.min():.0%}) | "
                       f"{expected_cov(32 * g.cov_step.median(), 32768):.1%} |")
    return out


def armb_coverage(b: pd.DataFrame, bem: pd.DataFrame) -> pd.DataFrame:
    """Coverage up to the emulated (patience 6, cap 10000) ft_effect step, from the saved index streams."""
    from tsfm_adapt.protocol.common import Data, Task
    from tsfm_adapt.protocol.diag4096 import coverage, entities, v5_seed

    data = Data(Task.from_dict({"name": "custom:ecg", "term": "short", "context_length": 512}), data_seed=v5_seed("ecg|budget|0"))
    train = data.train(32768)
    ent = entities(data)
    rows = []
    for r in b.itertuples():
        e = bem[(bem.model == r.model) & (bem.method == r.method) & (bem.patience == 6) & (bem.cap == 10000)].iloc[0]
        s = np.load(ROOT / "armB" / "streams" / f"{r.task_id}.npy").astype(np.int64)
        c = coverage(s, int(e.best_step), train, ent)
        rows.append({"model": r.model, "method": r.method, "cov_step": e.best_step, "cov_window": c["window_cov"], "cov_entity": c["entity_cov"]})
    return pd.DataFrame(rows)


def pilot_coverage() -> list[str]:
    """The pilot's sampler shuffled without replacement per epoch: coverage = min(1, 32 x steps / b)."""
    r = pd.read_csv("results/pilot/summary/runs.csv")
    r = r[(r.model != "nbeats") & r.selected_lr.notna() & np.isclose(r.lr, r.selected_lr)]
    out = ["", "Pilot (epoch-shuffled sampler, cap 2000, eval 50 / patience 5), coverage at the ft_effect step = min(1, 32 × best_step / b):", "",
           "| budget | dataset | method | runs | best step median | coverage median | v5 with-replacement sampler at that step |", "|---|---|---|---|---|---|---|"]
    for (b, ds, meth), g in r[r.ds.isin(["ecg", "nar_pos"])].groupby(["budget", "ds", "method"]):
        cov = np.minimum(1, 32 * g.best_step / b)
        out.append(f"| {b} | {ds} | {meth} | {len(g)} | {g.best_step.median():.0f} | {cov.median():.1%} | {expected_cov(32 * g.best_step.median(), b):.1%} |")
    return out


# ---------------------------------------------------------------- anomalies

def anomalies(a: pd.DataFrame) -> list[str]:
    out = ["| arm | dataset | model | method | LR ×| reason |", "|---|---|---|---|---|---|"]
    for r in a[a.diverged.astype(bool)].itertuples():
        out.append(f"| {r.arm} | {r.ds} | {r.model} | {r.method} | {MULT.get(r.lr_idx, r.lr_idx)} | {r.diverge_reason} |")
    return out


def test_regressions(a: pd.DataFrame) -> list[str]:
    """nar_pos only: a later cap's checkpoint (better on validation by construction) worse on test."""
    n = a[a.ds == "nar_pos"]
    out = ["| model | method | LR × | test MASE c2000 | c5000 | c10000 |", "|---|---|---|---|---|---|"]
    bad = n[(n.c5000_mase > n.c2000_mase * 1.005) | (n.c10000_mase > n.c5000_mase * 1.005)]
    for r in bad.itertuples():
        out.append(f"| {r.model} | {r.method} | {MULT[r.lr_idx]} | {r.c2000_mase:.4f} | {r.c5000_mase:.4f} | {r.c10000_mase:.4f} |")
    return out, len(bad), len(n)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    a, b, c = load("A"), load("B"), load("C")
    nums: dict = {"armA_runs": len(a), "armB_runs": len(b), "armC_runs": len(c)}
    md: list[str] = []
    if len(a):
        sel = selection_table(a)
        sel.to_csv(OUT / "armA_selection.csv", index=False)
        for cap in (10000, 2000):
            md += [f"## 1a. Edge selection on the 3-point sub-grid, cap {cap}", ""] + edge_shares(sel, cap) + [""]
            md += [f"## 1b. 5-point grid (ecg), cap {cap}", ""] + five_point(sel, cap) + [""]
        flips = sel.pivot_table(index=["ds", "model", "method"], columns="cap", values="sel3")
        nums["sel3_changes_2000_vs_10000"] = int((flips[2000] != flips[10000]).sum())
        nums["sel3_pairs"] = int(len(flips))
        for grid in ("3", "5"):
            t, runs = cap_tables(a, sel, grid)
            md += [f"## 2. Step cap at the LR selected on the {grid}-point grid (cap 10000)", ""] + t + [""]
            if grid == "3":
                runs3 = runs
        md += ["## 3. Coverage", ""]
        bem = None
        brow = None
        if len(b):
            et, bem = emulation_table(b, "Arm B (ecg, 32768)")
            brow = armb_coverage(b, bem)
        md += coverage_table(runs3, bem, brow) + pilot_coverage() + [""]
        md += ["## 5. Divergences (all Arm A runs)", ""] + anomalies(a) + [""]
        tr, nbad, nn = test_regressions(a)
        md += [f"nar_pos runs where a longer cap's checkpoint is > 0.5% worse on test MASE: {nbad} of {nn}", ""] + tr + [""]
        nums["armA_diverged"] = int(a.diverged.astype(bool).sum())
        fig_lr(a, sel)
        fig_steps(runs3)
    for arm, df in (("C", c), ("B", b)):
        if len(df):
            et, em = emulation_table(df, f"Arm {arm}")
            em.to_csv(OUT / f"arm{arm}_emulation.csv", index=False)
            md += [f"## Arm {arm}: patience × cap emulation", ""] + et + [""]
            fig_emulation(em, arm)
    if len(c) and len(a):  # consistency: Arm C replays the Arm A stream; patience-6 emulation must equal Arm A
        chk = []
        for r in c.itertuples():
            ar = a[(a.ds == "ecg") & (a.model == r.model) & (a.method == r.method) & (a.lr_idx == r.lr_idx)]
            if len(ar):
                st, v = parse_hist(r.val_history)
                e = emulate(st, v, 6, 10000, r.steps if r.diverged else None)
                chk.append({"model": r.model, "method": r.method, "armA_best_step": int(ar.c10000_best_step.iloc[0]),
                            "emul_best_step": e["best_step"], "rel_diff_val": e["best"] / ar.c10000_best_val.iloc[0] - 1})
        ck = pd.DataFrame(chk)
        ck.to_csv(OUT / "armC_vs_armA_check.csv", index=False)
        nums["armC_replay_same_best_step"] = int((ck.armA_best_step == ck.emul_best_step).sum())
        nums["armC_replay_max_abs_rel_val_diff"] = float(ck.rel_diff_val.abs().max())
    if len(a):
        rmd, rres = apply_rules(a, b, c, sel)
        (OUT / "rules.md").write_text("\n".join(rmd) + "\n")
        nums["rules"] = rres
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    (OUT / "numbers.json").write_text(json.dumps(nums, indent=1, default=float))
    print(json.dumps(nums, indent=1, default=float))


def fig_lr(a: pd.DataFrame, sel: pd.DataFrame) -> None:
    """ecg: validation loss (relative to the best LR of the pair) vs LR multiplier, per method. Validation only."""
    e = a[a.ds == "ecg"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, meth in zip(axes, METHODS):
        for (m,), g in e[e.method == meth].groupby(["model"]):
            g = g.sort_values("lr_idx")
            ok = ~g.c10000_diverged.astype(bool) & (g.c10000_best_step > 0)
            v = g.c10000_best_val.where(ok)
            ax.plot(g.lr_idx, v / v.min(), marker="o", lw=0.8, alpha=0.7)
        ax.set_xticks(range(5), [f"×{MULT[i]}" for i in range(5)])
        ax.axvspan(0.5, 3.5, color="0.9", zorder=0)
        ax.set_title(f"ecg, {meth}")
        ax.set_yscale("log")
    axes[0].set_ylabel("val loss / best over LRs (cap 10000)")
    fig.suptitle("ecg, budget 4096: validation loss vs LR (grey = the 3-point sub-grid); one line per model")
    fig.tight_layout()
    fig.savefig(FIGS / "ecg_val_vs_lr.png", dpi=130)
    plt.close(fig)


def fig_steps(runs: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, ds in zip(axes, ("ecg", "nar_pos")):
        d = runs[runs.ds == ds]
        ax.boxplot([d[d.method == m].c10000_best_step for m in METHODS], tick_labels=METHODS)
        for c in (2000, 5000):
            ax.axhline(c, ls="--", lw=0.8, c="k")
        ax.set_title(f"{ds}, 4096: ft_effect step at the selected LR (cap 10000, patience 6)")
    axes[0].set_ylabel("best step")
    fig.tight_layout()
    fig.savefig(FIGS / "best_step_by_method.png", dpi=130)
    plt.close(fig)


def fig_emulation(em: pd.DataFrame, arm: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, meth in zip(axes, ("lora", "full")):
        for p, g in em[em.method == meth].groupby("patience"):
            m = g.groupby("cap").ratio.median()
            q = g.groupby("cap").ratio.quantile(0.9)
            ax.plot(m.index, m.values * 100, marker="o", label=f"patience {p}: median")
            ax.plot(q.index, q.values * 100, marker="x", ls="--", label=f"patience {p}: p90")
        ax.set_xscale("log")
        ax.set_xticks(CAPS, [str(c) for c in CAPS])
        ax.set_title(f"Arm {arm}, {meth}")
        ax.set_xlabel("step cap")
    axes[0].set_ylabel("val loss excess over no-stop-10k (%)")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / f"arm{arm}_patience_cap.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- frozen decision rules (DECISIONS.md, 2026-12-14)

def _ok(med, p90):
    return med <= 0.002 and p90 <= 0.010


def rule_patience(emC: pd.DataFrame) -> tuple[int | None, list[str]]:
    out = ["| patience | runs | median r (cap 10000) | p90 r | passes | LoRA median / p90 | full median / p90 |", "|---|---|---|---|---|---|---|"]
    chosen = None
    for p in (6, 12, 20):
        g = emC[(emC.patience == p) & (emC.cap == 10000)]
        med, p90 = g.ratio.median(), g.ratio.quantile(0.9)
        per = {m: (g[g.method == m].ratio.median(), g[g.method == m].ratio.quantile(0.9)) for m in ("lora", "full")}
        ok = _ok(med, p90)
        out.append(f"| {p} | {len(g)} | {med:.3%} | {p90:.3%} | {'yes' if ok else 'no'} | {per['lora'][0]:.3%} / {per['lora'][1]:.3%} | {per['full'][0]:.3%} / {per['full'][1]:.3%} |")
        if ok and chosen is None:
            chosen = p
    return chosen, out


def rule_cap(em: pd.DataFrame, patience: int, armA_runs: dict | None, label: str) -> tuple[int | None, list[str]]:
    out = [f"{label} (patience {patience}):", "", "| cap | method | runs | cap-hit | median r | p90 r | passes |" + (" Arm A cap-hit (18 models) |" if armA_runs is not None else ""),
           "|---|---|---|---|---|---|---|" + ("---|" if armA_runs is not None else "")]
    chosen = None
    for c in CAPS:
        all_ok = True
        for meth in ("lora", "full"):
            g = em[(em.patience == patience) & (em.cap == c) & (em.method == meth)]
            hit, med, p90 = g.hit.mean(), g.ratio.median(), g.ratio.quantile(0.9)
            ok = hit <= 0.10 and _ok(med, p90)
            extra = ""
            if armA_runs is not None:  # dict cap -> Arm A runs at the LR selected at that cap (interpretation vii)
                ga = armA_runs[c][(armA_runs[c].ds == "ecg") & (armA_runs[c].method == meth)]
                ahit = ((ga[f"c{c}_steps"] >= c) & ~ga[f"c{c}_diverged"].astype(bool)).mean()
                ok = ok and ahit <= 0.10
                extra = f" {ahit:.0%} |"
            all_ok &= ok
            out.append(f"| {c} | {meth} | {len(g)} | {hit:.0%} | {med:.3%} | {p90:.3%} | {'yes' if ok else 'no'} |{extra}")
        if all_ok and chosen is None:
            chosen = c
    return chosen, out


def rule_grid(sel: pd.DataFrame, cap: int, patience: int) -> tuple[dict, list[str]]:
    s = sel[(sel.cap == cap) & (sel.ds == "ecg") & sel.sel5.notna() & sel.sel3.notna()]
    note = "" if patience == 6 else f" (Arm A ran patience 6 only; used for the chosen patience {patience}, see interpretation iv)"
    out = [f"ecg, cap {cap}{note}:", "",
           "| method | models | argmin at ×1/16 | p90 regret, low side | low fires | argmin at ×16 | p90 regret, high side | high fires | grid |",
           "|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for meth in ("head", "lora", "full"):
        g = s[s.method == meth]
        low = (g.sel5 == 0)
        high = (g.sel5 == 4)
        rl = np.where(low, g.val_regret3, 0.0)
        rh = np.where(high, g.val_regret3, 0.0)
        fl = (low.mean() > 0.30) or (np.quantile(rl, 0.9) > 0.01)
        fh = (high.mean() > 0.30) or (np.quantile(rh, 0.9) > 0.01)
        grid = ["×1/16"] * int(fl) + ["×1/4", "×1", "×4"] + ["×16"] * int(fh)
        res[meth] = {"low": bool(fl), "high": bool(fh), "grid": grid, "n": len(g)}
        out.append(f"| {meth} | {len(g)} | {low.mean():.0%} ({low.sum()}) | {np.quantile(rl, 0.9):.2%} | {'yes' if fl else 'no'} | "
                   f"{high.mean():.0%} ({high.sum()}) | {np.quantile(rh, 0.9):.2%} | {'yes' if fh else 'no'} | {{{', '.join(grid)}}} |")
    return res, out


def armA_selected(a: pd.DataFrame, sel: pd.DataFrame, cap: int) -> pd.DataFrame:
    s = sel[(sel.cap == cap) & sel.sel3.notna()]
    return a.merge(s[["ds", "model", "method", "sel3"]], left_on=["ds", "model", "method", "lr_idx"], right_on=["ds", "model", "method", "sel3"])


def cost_days(cap: int, patience: int) -> dict:
    """Rule 2 cost check (interpretation iii, vi): plain days on 4 GPUs, 3-point grid, context mix; per scenario."""
    import diag4096_cost as dc
    a, bC, bB = load("A"), load("C"), load("B")
    p, rp, rb, cfg = dc.project(a, bC, bB, cap, patience, [1, 2, 3])
    s = dc.summarize(p, cfg["packing"])
    return {f"{n}|{C}": v for (n, C), v in s.items()}


def apply_rules(a, b, c, sel) -> tuple[list[str], dict]:
    md = ["# Decision rules (frozen 2026-12-14, DECISIONS.md; interpretations i–vii)", ""]
    res: dict = {}
    complete = {"A": len(a) == 432, "B": len(b) == 14, "C": len(c) == 14}
    res["complete"] = complete
    md += [f"Arms complete: {complete}", ""]
    # rule 1
    if complete["C"]:
        emC = emulation_table(c, "C")[1]
        p, t = rule_patience(emC)
        md += ["## Rule 1: patience (Arm C, cap 10000, LoRA + full pooled)", ""] + t + [""]
        if p is None:
            p, how = 6, "rule 4 (no patience passes rule 1; interpretation vii)"
        else:
            how = "rule 1"
    else:
        emC, p, how = None, 6, "rule 4 (Arm C incomplete)"
    res["patience"] = {"value": p, "fired": how}
    md += [f"**Patience = {p}** ({how}).", ""]
    # rule 2
    res["cap"] = {}
    for budget, em_df, ok in ((4096, c, complete["C"] and complete["A"]), (32768, b, complete["B"])):
        if not ok:
            res["cap"][budget] = {"value": 5000, "fired": "rule 4 (arm incomplete)"}
            md += [f"**Cap at {budget} = 5000** (rule 4, arm incomplete).", ""]
            continue
        em = emulation_table(em_df, "x")[1]
        armA = {cc: armA_selected(a, sel, cc) for cc in CAPS} if (budget == 4096 and p == 6) else None
        cap, t = rule_cap(em, p, armA, f"Budget {budget} ({'Arm C' if budget == 4096 else 'Arm B'})")
        md += [f"## Rule 2: step cap at {budget}", ""] + t + [""]
        how = "rule 2"
        if cap is None:
            cap, how = 10000, "rule 2 (no cap qualifies -> 10000)"
        if cap == 10000:
            days = cost_days(10000, p)
            d_split, d_all = days["split_markov2|mix"]["days4"], days["all_a5000|mix"]["days4"]
            md += [f"Cost check at cap 10000 (plain days on 4 GPUs, mix of contexts): split scenario markov-2 {d_split:.1f}, "
                   f"all on A5000 {d_all:.1f} (512: {days['split_markov2|512']['days4']:.1f} / {days['all_a5000|512']['days4']:.1f}; "
                   f"2048: {days['split_markov2|2048']['days4']:.1f} / {days['all_a5000|2048']['days4']:.1f}).", ""]
            if (d_split > 8) != (d_all > 8):
                md += ["The two hardware scenarios disagree; the split scenario decides (interpretation iii).", ""]
            if d_split > 8:
                cap, how = 5000, how + "; cost check (> 8 days on 4 GPUs) -> 5000"
            res.setdefault("cost_check", {})[budget] = {"split_days4": d_split, "all_days4": d_all}
        res["cap"][budget] = {"value": cap, "fired": how}
        md += [f"**Cap at {budget} = {cap}** ({how}).", ""]
    # rule 3
    cap4096 = res["cap"][4096]["value"]
    if complete["A"]:
        g, t = rule_grid(sel, cap4096, p)
        md += ["## Rule 3: LR grid at 4096 (ecg, 18 models)", ""] + t + [""]
        res["grid"] = {m: {**v, "fired": "rule 3"} for m, v in g.items()}
    else:
        res["grid"] = {m: {"grid": ["×1/4", "×1", "×4"], "fired": "rule 4 (Arm A incomplete)"} for m in METHODS}
    for m, v in res["grid"].items():
        md += [f"**{m}: {{{', '.join(v['grid'])}}}** ({v['fired']}{'; ×1/16 rule fired' if v.get('low') else ''}{'; ×16 rule fired' if v.get('high') else ''})."]
    return md, res


if __name__ == "__main__":
    main()
