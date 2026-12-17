"""Build processed/<id>/ and frozen/<id>/ on the NAS for the given datasets (docs/CONTRACTS.md §2).

    PYTHONPATH=src python scripts/data/build_datasets.py all            # or ids...
    PYTHONPATH=src python scripts/data/build_datasets.py boom --dry-run # compute + print, write nothing

Per dataset it writes data/build_log/<id>.json (repo; counts used by build_tables.py for datasets.csv).
Sealed test targets are not written here (see scripts/data/seal_targets.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from tsfm_adapt.data.build import registry, sources, tables, write
from tsfm_adapt.settings import REPO_ROOT, get_settings

LOG_DIR = REPO_ROOT / "data" / "build_log"


def _licence(raw_dir: Path) -> str:
    p = raw_dir / "SOURCE.json"
    if not p.exists():
        return ""
    m = json.loads(p.read_text())
    return str(m.get("licence") or m.get("license") or "")


def build_one(dataset_id: str, dry_run: bool = False) -> dict:
    t0 = time.time()
    spec = registry.BY_ID[dataset_id]
    s = get_settings()
    recs = sources.read(spec, s.nas.raw)
    n_read = len(recs)
    prep = tables.prepare(recs, spec.H)
    fz = tables.compute(dataset_id, prep, spec.H, spec.role, spec.single_window)
    lengths = fz.series.length.to_numpy()
    info = {
        "dataset_id": dataset_id, "n_read": n_read, **fz.counts,
        "budgets_run": tables.budgets_run(fz.counts["n_pool_windows"], spec.role),
        "mase_season": registry.mase_season(spec),
        "model_season": registry.model_season(spec, int(np.median(lengths))),
        "length_min": int(lengths.min()), "length_median": int(np.median(lengths)), "length_max": int(lengths.max()),
        "licence": _licence(s.nas.raw / spec.raw_source),
    }
    if not dry_run:
        pman, fman, sealed = write.write_dataset(s.nas.root, fz, prep.recs, spec.role,
                                                 {"n_read": n_read}, write.code_hash())
        from tsfm_adapt.contracts.tables import frozen_dir, processed_dir
        from tsfm_adapt.contracts.hashing import sha256_file

        info["processed_sha256"] = sha256_file(processed_dir(s.nas.root, dataset_id) / "MANIFEST.json")
        info["frozen_sha256"] = sha256_file(frozen_dir(s.nas.root, dataset_id) / "MANIFEST.json")
        info["n_sealed_series"] = len(sealed)
        info["code_hash"] = fman["code_hash"]
        LOG_DIR.mkdir(parents=True, exist_ok=True)
    info["seconds"] = round(time.time() - t0, 1)
    if not dry_run:
        (LOG_DIR / f"{dataset_id}.json").write_text(json.dumps(info, indent=1, sort_keys=True, default=int))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    ids = [x.dataset_id for x in registry.SPECS] if a.ids == ["all"] else a.ids
    keep = ("n_read", "n_series", "n_entities", "w", "C", "n_pool_windows_full", "n_pool_windows", "unseen_eligible",
            "n_unseen_entities", "n_val_windows", "n_test_windows", "n_test_windows_sampled", "budgets_run", "seconds")
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            futs = {ex.submit(build_one, i, a.dry_run): i for i in ids}
            for f in as_completed(futs):
                try:
                    info = f.result()
                    print(json.dumps({k: info[k] for k in ("dataset_id",) + keep}, default=int), flush=True)
                except Exception as e:  # report and continue with the others
                    print(json.dumps({"dataset_id": futs[f], "error": repr(e)}), flush=True)
    else:
        for i in ids:
            info = build_one(i, a.dry_run)
            print(json.dumps({k: info[k] for k in ("dataset_id",) + keep}, default=int), flush=True)


if __name__ == "__main__":
    sys.exit(main())
