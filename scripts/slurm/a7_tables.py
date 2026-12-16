"""A7: storage table in bytes and the updated cost model (A5000 GPU-hours), from datasets.csv + the cost model.

    PYTHONPATH=src python scripts/slurm/a7_tables.py --datasets-csv data/datasets.csv [--json out.json]

Storage follows what train's run.py writes (12-16 WIP): one float16 forecast file per run (ft_effect; the
deployed checkpoint never needs its own file) over the M3 test-entity sample (both groups, sealed included),
ZS forecasts once per (model, dataset) + L1 ZS on the union of the three seeds' draws (9 levels), sampled-index
logs, adapters (head/LoRA trainable params, fp32) for every run, ΔW (fp32 trainable diff; Part 2 models,
development, 4096/32768, head and full), D14 checkpoints (matched tier, 4096, steps 25..1600, trainable params).
Every run of a cell keeps its outputs (seed-0 sweep at all LRs + seeds 1-2). Datasets not yet in datasets.csv
are added with conservative assumptions (ASSUMED).
"""

from __future__ import annotations

import argparse
import json

from tsfm_adapt.contracts.runspec import PROTOCOL_ROWS, CellSpec
from tsfm_adapt.runner import costmodel as cm
from tsfm_adapt.runner.bundles import build_cells
from tsfm_adapt.runner.hfcache import ROSTER

PART2 = ("chronos2-28m", "chronos3-25m", "toto2-22m", "timestral-28m", "flowstate-r1.1", "moirai2-11m",
         "kairos-23m", "timestral-5m", "timestral-123m", "timestral-209m")
MATCHED = ("chronos2-28m", "chronos3-25m", "toto2-22m", "timestral-28m", "moirai2-11m", "flowstate-r1.1", "kairos-23m")
D14_STEPS = (25, 50, 100, 200, 400, 800, 1600)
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
ASSUMED = {  # not yet in datasets.csv (12-16): sample capped at 10k, all budgets
    "mit_bih": ("development", 60, 2048), "sleep_edf": ("development", 60, 2048),
    "tennessee_eastman": ("development", 48, 2048), "ppg_dalia": ("holdout", 60, 2048),
}
RECORD_BYTES = 100e3  # record.json + DONE.json + logs per run


def datasets(path: str) -> dict:
    ds = {d: i for d, i in cm.load_datasets(path).items() if i.role in ("development", "holdout")}
    for d, (role, H, C) in ASSUMED.items():
        if d not in ds:
            ds[d] = cm.DatasetInfo(d, role, H, C, 512, 10000, 10**7, (4096,) if role == "holdout" else (64, 512, 4096, 32768))
    return ds


def storage(ds: dict, models=tuple(ROSTER)) -> dict:
    mi = cm.METHOD_IX
    tot = {"forecasts": 0.0, "zs": 0.0, "zs_l1": 0.0, "sampled_idx": 0.0, "adapters": 0.0, "delta_w": 0.0,
           "d14": 0.0, "records": 0.0}
    for m in models:
        L = LEVELS[m]
        for d, i in ds.items():
            tot["zs"] += i.n_test * L * i.H * 2
            tot["zs_l1"] += i.n_l1 * 9 * i.H * 2
        for c in build_cells([m], ds):
            i = ds[c.dataset]
            R = PROTOCOL_ROWS[c.budget]["runs_per_cell"]
            steps = cm.EXPECTED_STEPS[m][cm.BUDGET_IX[c.budget]][mi[c.method]]
            p = TRAINABLE[m][mi[c.method]] * 4
            tot["forecasts"] += R * i.n_test * L * i.H * 2
            tot["sampled_idx"] += R * steps * 32 * 4
            tot["records"] += R * RECORD_BYTES
            if c.method in ("head", "lora"):
                tot["adapters"] += R * p
            if m in PART2 and i.role == "development" and c.budget in (4096, 32768) and c.method != "lora":
                tot["delta_w"] += R * p
            if m in MATCHED and c.budget == 4096:
                tot["d14"] += R * sum(s <= steps for s in D14_STEPS) * p
    return tot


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
    a = ap.parse_args()
    ds = datasets(a.datasets_csv)
    s_all = storage(ds)
    tb = 1e12
    print(f"datasets: {len(ds)} ({sum(i.role == 'development' for i in ds.values())} dev, "
          f"{sum(i.role == 'holdout' for i in ds.values())} hold-out; assumed: {sorted(set(ASSUMED) - set(cm.load_datasets(a.datasets_csv)))})")
    print("\n| item | bytes | TB |\n|---|---|---|")
    for k, v in s_all.items():
        print(f"| {k} | {v:,.0f} | {v / tb:.3f} |")
    no14 = sum(v for k, v in s_all.items() if k != "d14")
    print(f"| **total, D14 off** | {no14:,.0f} | **{no14 / tb:.3f}** |")
    print(f"| **total, D14 on** | {no14 + s_all['d14']:,.0f} | **{(no14 + s_all['d14']) / tb:.3f}** |")
    c = costs(ds)
    print("\n| model | cells | expected GPU-h (A5000) | of which hold-out | ZS GPU-h | worst-case GPU-h |\n|---|---|---|---|---|---|")
    for m, v in sorted(c.items(), key=lambda kv: -kv[1]["expected_h"]):
        print(f"| {m} | {v['cells']} | {v['expected_h']:,.0f} | {v['holdout_h']:,.0f} | {v['zs_h']:,.1f} | {v['worst_h']:,.0f} |")
    te = sum(v["expected_h"] + v["zs_h"] for v in c.values())
    tw = sum(v["worst_h"] + v["zs_h"] for v in c.values())
    print(f"| **total** | {sum(v['cells'] for v in c.values())} | **{te:,.0f}** (incl. ZS) | "
          f"{sum(v['holdout_h'] for v in c.values()):,.0f} | {sum(v['zs_h'] for v in c.values()):,.0f} | {tw:,.0f} |")
    if a.json:
        json.dump({"storage_bytes": s_all, "costs": c}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
