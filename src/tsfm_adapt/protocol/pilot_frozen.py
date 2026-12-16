"""Test fixtures only: write a legacy pilot/GIFT dataset in the frozen-table format (CONTRACTS §2).

Until the data worktree's frozen tables exist, train's GPU tests (cell tests, packing, gates) need a
``FrozenDataset``. This builds one from ``data.custom.load_dataset(name, term)`` with a simplified
version of the §3 rules: one entity per series; test = last w*H points, validation = previous w*H
(w from the GIFT rule), pool = everything earlier from the first observed value; stride-1 pool
windows need >= min(C, H) observed context points; per-seed keyed draws (``{id}|budget|{k}``);
valsub <= 512 and test sample <= 10,000 (keyed); optional unseen entities (20%, keyed) when
``unseen=True``. It is NOT the data worktree's builder and must never produce study tables.

    PYTHONPATH=src python -m tsfm_adapt.protocol.pilot_frozen m4_hourly --root <dir> [--C 512]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from tsfm_adapt.contracts import seeding as sk
from tsfm_adapt.contracts import tables as tb


def build(name: str, root: Path, term: str = "short", C: int = 512, dataset_id: str | None = None,
          role: str = "development", budgets: str = "64;512;4096;32768", unseen: bool = False,
          domain: str = "energy") -> Path:
    from tsfm_adapt.data.custom import load_dataset

    ds = load_dataset(name, term)
    did = dataset_id or name.replace("custom:", "").replace("/", "_").lower()
    H = int(ds.prediction_length)
    series = [np.asarray(s, np.float32) for s in ds.series]
    w = int(ds.test_windows)
    pdir, fdir = tb.processed_dir(root, did), tb.frozen_dir(root, did)
    if (fdir / "MANIFEST.json").exists():
        return root / f"{did}.datasets.csv"
    (fdir / "draws").mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    lens = np.array([len(s) for s in series])
    off = np.r_[0, np.cumsum(lens)[:-1]]
    np.save(pdir / "values.npy", np.concatenate(series))
    ents = [f"e{i}" for i in range(len(series))]
    pd.DataFrame({"series_idx": np.arange(len(series), dtype=np.int32), "series_id": [f"s{i}" for i in range(len(series))],
                  "entity_id": ents, "variable": "", "offset": off, "length": lens, "start": "",
                  "test_sealed": False}).to_parquet(pdir / "series.parquet")
    tb.write_manifest(pdir, did, "fixture", {}, {})

    n_unseen = math.ceil(0.2 * len(series)) if unseen else 0
    unseen_set = set(sk.rng(sk.key_unseen(did)).permutation(len(series))[:n_unseen].tolist())
    first_obs = np.array([int(np.argmax(np.isfinite(s))) for s in series])
    test_start = lens - w * H
    val_start = test_start - w * H
    pd.DataFrame({"series_idx": np.arange(len(series), dtype=np.int32), "pool_start": first_obs,
                  "val_start": val_start, "test_start": test_start, "test_end": lens}).to_parquet(fdir / "splits.parquet")
    need = min(C, H)
    seg = []
    for i, s in enumerate(series):
        if i in unseen_set:
            continue
        t0 = first_obs[i] + need
        n = val_start[i] - H - t0 + 1
        if n > 0:
            seg.append((i, t0, n))
    seg = pd.DataFrame(seg, columns=["series_idx", "t0", "n"]).astype({"series_idx": np.int32})
    seg["first_id"] = np.r_[0, np.cumsum(seg.n.to_numpy())[:-1]].astype(np.int64)
    seg.to_parquet(fdir / "pool_segments.parquet")
    n_pool = int(seg.n.sum())

    val = [(i, val_start[i] + k * H) for i in range(len(series)) if i not in unseen_set for k in range(w)]
    val = pd.DataFrame(val, columns=["series_idx", "target_start"]).astype({"series_idx": np.int32})
    vs = np.zeros(len(val), bool)
    vs[sk.rng(sk.key_valsub(did)).permutation(len(val))[:512]] = True
    sg = np.zeros(len(val), bool)
    sg[sk.rng(sk.key_sigval(did)).permutation(len(val))[:4096]] = True
    val["in_valsub"], val["in_sigval"] = vs, sg
    val.to_parquet(fdir / "val_windows.parquet")

    test = [(i, test_start[i] + k * H, ents[i], "unseen" if i in unseen_set else "test")
            for i in range(len(series)) for k in range(w)]
    test = pd.DataFrame(test, columns=["series_idx", "target_start", "entity_id", "group"]).astype({"series_idx": np.int32})
    order = sk.rng(sk.key_testsub(did)).permutation(len(series))
    keep, tot = set(), 0
    for i in order:
        if tot + w > tb.TESTSUB_CAP:
            break
        keep.add(ents[i])
        tot += w
    test["in_testsub"] = test.entity_id.isin(keep)
    test["half"] = np.int8(-1)
    test.to_parquet(fdir / "test_windows.parquet")
    pd.DataFrame({"entity_id": ents, "n_series": 1, "n_pool_windows_full": 0, "unseen": [i in unseen_set for i in range(len(series))],
                  "in_testsub": [e in keep for e in ents], "half": np.int8(-1), "pool_len_tercile": np.int8(0)}
                 ).to_parquet(fdir / "entities.parquet")
    nd = min(tb.MAX_DRAW, n_pool)
    for k in tb.DRAW_SEEDS:
        np.save(fdir / "draws" / f"seed{k}.npy", sk.rng(sk.key_budget_draw(did, k)).choice(n_pool, nd, replace=False))
    tb.write_manifest(fdir, did, "fixture", {}, {"n_pool": n_pool})
    row = {c: 0 for c in tb.DATASETS_COLUMNS} | {
        "dataset_id": did, "display_name": did, "domain": domain, "role": role, "pilot_status": "seen",
        "raw_source": name, "source_config": "", "freq": ds.freq, "H": H, "C": C, "entity_definition": "series",
        "n_series": len(series), "n_entities": len(series), "budgets_run": budgets,
        "n_pool_windows": n_pool, "licence": "", "processed_sha256": "", "frozen_sha256": "",
        **{f"b_eff_{b}": min(b, n_pool) for b in tb.BUDGETS}}
    csv = root / f"{did}.datasets.csv"
    pd.DataFrame([row]).to_csv(csv, index=False)
    return csv


def merge_csvs(root: Path, out: Path | None = None) -> Path:
    out = out or root / "datasets.csv"
    dfs = [pd.read_csv(p, keep_default_na=False, dtype={"budgets_run": str}) for p in sorted(root.glob("*.datasets.csv"))]
    pd.concat(dfs).to_csv(out, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--term", default="short")
    ap.add_argument("--C", type=int, default=512)
    ap.add_argument("--id", default=None)
    ap.add_argument("--unseen", action="store_true")
    ap.add_argument("--budgets", default="64;512;4096;32768")
    a = ap.parse_args()
    build(a.name, a.root, a.term, a.C, a.id, budgets=a.budgets, unseen=a.unseen)
    print(merge_csvs(a.root))


if __name__ == "__main__":
    main()
