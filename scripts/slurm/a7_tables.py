"""A7: storage table in bytes and the updated cost model (A5000 GPU-hours), from datasets.csv + the cost model.

    PYTHONPATH=src python scripts/slurm/a7_tables.py --datasets-csv data/datasets.csv [--json out.json]

Storage follows CONTRACTS §4/§4a (schema 2, M10): per training run one float16 forecast file (q / s_w, ft_effect
only, no deployed file) + its float32 scale [n] over the M3 test-entity sample (both groups, sealed included);
ZS forecasts once per (model, dataset) + L1 ZS (9 levels) on the union of the seeds 0-2 draws at the dataset's
largest run budget; sampled-index logs; records. NAS sidecar areas, selected LR only (seed 0 + seeds 1-2):
adapters = head/LoRA trainable params (fp32), all models; ΔW = fp32 full-FT diff, Part 2 models, development,
4096/32768. Node-local staging holds every seed-0 sweep run's file until LR selection (peak per cell shown).
D14 checkpoints off. Replacement seeds (3-4) not counted (rare; same size as a seed run).
"""

from __future__ import annotations

import argparse
import json

from tsfm_adapt.contracts.runspec import PROTOCOL_ROWS, CellSpec
from tsfm_adapt.runner import costmodel as cm
from tsfm_adapt.runner.bundles import build_cells
from tsfm_adapt.runner.hfcache import ROSTER

from tsfm_adapt.contracts.sidecar import DELTAW_BUDGETS, PART2_MODELS

SELECTED_RUNS = 3  # seeds 0-2 at the selected LR
MARKOV2_MODELS = ("chronos2-28m", "chronos2-120m", "chronos2-synth", "toto2-4m", "toto2-22m", "toto2-313m")
LEVELS = {m: (21 if m.startswith("timestral") else 9) for m in ROSTER}
# trainable params (head, lora, full) from the pilot run table; chronos2-synth = chronos2-120m
TRAINABLE = {
    "chronos2-28m": (1583520, 540672, 27934624), "chronos2-120m": (3653280, 1622016, 119477664),
    "chronos3-25m": (3758816, 294912, 16085920), "chronos3-46m": (5272800, 540672, 32730432),
    "chronos3-156m": (8693984, 1622016, 127039232), "toto2-4m": (632384, 131584, 4144448),
    "toto2-22m": (1788480, 393600, 21915584), "toto2-313m": (5673536, 3148800, 312684608),
    "timestral-5m": (792576, 245760, 5208960), "timestral-28m": (1880064, 737280, 27821184),
    "timestral-123m": (3788800, 2050560, 122606720), "timestral-209m": (4939776, 2949120, 209312256),
    "flowstate-r1.1": (1181952, 270336, 18524928), "moirai2-11m": (591360, 350208, 11387208),
    "kairos-23m": (1698432, 589824, 23000576), "tirex2-83m": (1788480, 700800, 82510960),
    "timesfm25-200m": (32768000, 2048000, 231289280), "timesfm3-331m": (737856, 3276800, 330710976),
}
TRAINABLE["chronos2-synth"] = TRAINABLE["chronos2-120m"]
RECORD_BYTES = 100e3  # record.json + DONE.json + logs per run


def datasets(path: str) -> dict:
    return {d: i for d, i in cm.load_datasets(path).items() if i.role in ("development", "holdout")}


def storage(ds: dict, models=tuple(ROSTER)) -> tuple[dict, float]:
    """NAS bytes by item, and the largest node-local staging of one cell (bytes)."""
    mi = cm.METHOD_IX
    tot = {"forecasts": 0.0, "zs": 0.0, "zs_l1": 0.0, "sampled_idx": 0.0, "records": 0.0,
           "adapters (NAS)": 0.0, "delta_w (NAS)": 0.0}
    stage_max = 0.0
    for m in models:
        L = LEVELS[m]
        for d, i in ds.items():
            tot["zs"] += i.n_test * (L * i.H * 2 + 4)
            tot["zs_l1"] += i.n_l1 * (9 * i.H * 2 + 4)
        for c in build_cells([m], ds):
            i = ds[c.dataset]
            row = PROTOCOL_ROWS[c.budget]
            R = row["runs_per_cell"]
            steps = cm.EXPECTED_STEPS[m][cm.BUDGET_IX[c.budget]][mi[c.method]]
            p = TRAINABLE[m][mi[c.method]] * 4
            tot["forecasts"] += R * i.n_test * (L * i.H * 2 + 4)
            tot["sampled_idx"] += R * steps * 32 * 4
            tot["records"] += R * RECORD_BYTES
            staged = False
            if c.method in ("head", "lora"):
                tot["adapters (NAS)"] += SELECTED_RUNS * p
                staged = True
            elif m in PART2_MODELS and i.role == "development" and c.budget in DELTAW_BUDGETS:
                tot["delta_w (NAS)"] += SELECTED_RUNS * p
                staged = True
            if staged:
                stage_max = max(stage_max, len(row["lr_mults"]) * p)
    return tot, stage_max


def costs(ds: dict, cluster: str = "markov2") -> dict:
    out = {}
    for m in ROSTER:
        cells = build_cells([m], ds)
        exp = sum(cm.cell_seconds(c, ds[c.dataset], worst=False, cluster=cluster, include_zs=False) for c in cells)
        worst = sum(cm.cell_seconds(c, ds[c.dataset], worst=True, cluster=cluster, include_zs=False) for c in cells)
        zs = sum(cm.zs_seconds(m, i, cluster) for i in ds.values())
        hold = sum(cm.cell_seconds(c, ds[c.dataset], worst=False, cluster=cluster, include_zs=False)
                   for c in cells if ds[c.dataset].role == "holdout")
        out[m] = {"cells": len(cells), "expected_h": exp / 3600, "zs_h": zs / 3600, "worst_h": worst / 3600,
                  "holdout_h": hold / 3600}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets-csv", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--usd-per-gpu-h", type=float, default=0.62, help="Denali spot.p rate (lead 12-16)")
    a = ap.parse_args()
    ds = datasets(a.datasets_csv)
    s_all, stage_max = storage(ds)
    tb = 1e12
    print(f"datasets: {len(ds)} ({sum(i.role == 'development' for i in ds.values())} dev, "
          f"{sum(i.role == 'holdout' for i in ds.values())} hold-out) from {a.datasets_csv}")
    print("\n| item | bytes | TB |\n|---|---|---|")
    for k, v in s_all.items():
        print(f"| {k} | {v:,.0f} | {v / tb:.3f} |")
    tot = sum(s_all.values())
    print(f"| **total NAS (M10, D14 off)** | {tot:,.0f} | **{tot / tb:.3f}** |")
    print(f"| node-local staging, largest cell | {stage_max:,.0f} | {stage_max / tb:.3f} |")
    c = costs(ds)
    print("\n| model | cells | expected GPU-h (A5000) | of which hold-out | ZS GPU-h | worst-case GPU-h |\n|---|---|---|---|---|---|")
    for m, v in sorted(c.items(), key=lambda kv: -kv[1]["expected_h"]):
        print(f"| {m} | {v['cells']} | {v['expected_h']:,.0f} | {v['holdout_h']:,.0f} | {v['zs_h']:,.1f} | {v['worst_h']:,.0f} |")
    te = sum(v["expected_h"] + v["zs_h"] for v in c.values())
    tw = sum(v["worst_h"] + v["zs_h"] for v in c.values())
    print(f"| **total** | {sum(v['cells'] for v in c.values())} | **{te:,.0f}** (incl. ZS) | "
          f"{sum(v['holdout_h'] for v in c.values()):,.0f} | {sum(v['zs_h'] for v in c.values()):,.0f} | {tw:,.0f} |")
    usd = a.usd_per_gpu_h
    from pathlib import Path

    from tsfm_adapt.runner.submit import DEFAULT_PACK, PACK_SLOWDOWN, model_max_pack
    mp = model_max_pack(list(MARKOV2_MODELS), Path(__file__).resolve().parents[2] / "configs" / "protocol_microbatch.yaml")
    kk = {m: min(DEFAULT_PACK["markov2"], mp.get(m, DEFAULT_PACK["markov2"])) for m in MARKOV2_MODELS}
    mk = {m: v for m, v in c.items() if m in MARKOV2_MODELS}
    dn = {m: v for m, v in c.items() if m not in MARKOV2_MODELS}
    g = {m: PACK_SLOWDOWN[kk[m]] / kk[m] for m in mk}
    me = sum(v["expected_h"] + v["zs_h"] for v in mk.values())
    mg = sum((v["expected_h"] + v["zs_h"]) * g[m] for m, v in mk.items())
    mw = sum((v["worst_h"] + v["zs_h"]) * g[m] for m, v in mk.items())
    de = sum(v["expected_h"] + v["zs_h"] for v in dn.values())
    dw = sum(v["worst_h"] + v["zs_h"] for v in dn.values())
    print(f"\nmarkov-2 ({len(mk)} models, packed k = {kk}; slowdown {PACK_SLOWDOWN}): {me:,.0f} task GPU-h expected "
          f"-> {mg:,.0f} GPU-h ({mg / 8 / 24:,.1f} days on 8 GPUs, {mg / 4 / 24:,.1f} on 4); worst {mw:,.0f} GPU-h")
    if usd:
        print(f"Denali ({len(dn)} models, k = 1) at ${usd:.2f}/GPU-h, A5000-equivalent hours (Pro 6000 speed not yet "
              f"measured, so an upper bound): expected {de:,.0f} GPU-h ≈ ${de * usd:,.0f}, worst {dw:,.0f} ≈ ${dw * usd:,.0f}")
    if a.json:
        json.dump({"storage_bytes": s_all, "staging_max_cell_bytes": stage_max, "costs": c,
                   "usd_per_gpu_h": usd}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
