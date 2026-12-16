"""Build the reference corpus (spec §7.0) -> $NAS/data/processed/refcorpus/ + data/refcorpus.csv.

    PYTHONPATH=src python scripts/data/build_refcorpus.py --dry-run   # family counts and quotas
    PYTHONPATH=src python scripts/data/build_refcorpus.py             # build + disjointness checks

Source roots: --gift / $GIFT_EVAL_PRETRAIN, --chronos / $CHRONOS_DATASETS (parquet, chronos eval
configs), --chronos-real / $CHRONOS_REAL (arrow, chronos training subsets). The library is
tsfm_adapt.data.build.refcorpus.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from tsfm_adapt.data.build import refcorpus as rc
from tsfm_adapt.settings import REPO_ROOT, get_settings

GIFT = os.environ.get("GIFT_EVAL_PRETRAIN", "/srv/disk00/ctadler/uni2ts/datasets/giftevalpretrain")
CHRONOS = os.environ.get("CHRONOS_DATASETS", "/srv/disk00/ctadler/uni2ts/datasets/c2repro/eval/chronos_datasets")
CHRONOS_REAL = os.environ.get("CHRONOS_REAL", "/srv/disk00/ctadler/uni2ts/datasets/c2repro/real")

# raw study folders (HF arrow) checked by the 256-value hash; GIFT-Eval + local copies + TIME
RAW_IDS = ["electricity", "solar", "loop_seattle", "jena", "kdd_cup_2018", "ett", "hierarchical_sales",
           "m4_daily", "m4_monthly", "m4_hourly", "london_smart_meters", "pedestrian", "wiki", "m5",
           "ilinet", "wind_farms", "bitbrains", "hospital", "azure_vm_2019", "boom",
           "imos_coastal_ts", "imos_current_velocity", "oil_prices", "sg_carpark", "smart_manufacturing",
           "us_treasury", "metropt3", "eweld"]


# study datasets that may not be in data/datasets.csv yet (reported as skipped until built)
EXPECTED_IDS = ["mitbih", "sleep_edf", "ppg_dalia", "tennessee_eastman", "freshretailnet_50k", "dysts"]


def study_ids() -> list[str]:
    """data/datasets.csv ids (if present) plus EXPECTED_IDS."""
    ids = set(EXPECTED_IDS)
    p = REPO_ROOT / "data" / "datasets.csv"
    if p.exists():
        import pandas as pd

        ids |= set(pd.read_csv(p)["dataset_id"].astype(str))
    return sorted(ids)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gift", default=GIFT)
    ap.add_argument("--chronos", default=CHRONOS)
    ap.add_argument("--chronos-real", default=CHRONOS_REAL)
    ap.add_argument("--n", type=int, default=rc.N_DEFAULT)
    ap.add_argument("--exact-max-gb", type=float, default=4.0,
                    help="families above this size are sampled lazily (no full validity scan)")
    ap.add_argument("--out", default=None, help="default: <nas>/data/processed/refcorpus")
    ap.add_argument("--csv", default=str(REPO_ROOT / "data" / "refcorpus.csv"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-disjoint", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    s = get_settings()
    out = Path(a.out) if a.out else s.nas.processed / "refcorpus"
    folders, excluded = rc.discover(Path(a.gift), Path(a.chronos), Path(a.chronos_real))
    print(f"{len(folders)} candidate folders; {len(excluded)} excluded entries:")
    for k, why in sorted(excluded.items()):
        print(f"  - {k}: {why}")
    print("hashing study series (processed + raw) ...")
    proc = rc.processed_hashes(s.nas.processed, study_ids())
    print(f"  processed: {proc.n:,} series from {len(proc.checked)} datasets; not built: {proc.skipped}")
    raw = rc.raw_hashes(s.nas.raw, RAW_IDS)
    block = rc.StudyHashes().update(proc).update(raw)
    print("finding chronos copies of GIFT-Eval-Pretrain folders ...")
    twins = rc.find_twins(folders, int(a.exact_max_gb * 1e9))
    print("scanning families ...")
    fams = rc.build_families(folders, int(a.exact_max_gb * 1e9), block=block, twins=twins)
    rc.allocate(fams, a.n)
    print(f"{len(fams)} families; quotas (sum {sum(f.quota for f in fams)}):")
    for f in fams:
        print(f"  {f.name:34s} valid={int(f.n_valid):>10,d} allnan={f.n_allnan:>6,d} short={f.n_short:>6,d}"
              f" overlap={f.n_overlap:>4,d} dup={f.n_dup:>4,d} quota={f.quota}")
    if a.dry_run:
        print(f"dry run, {time.time() - t0:.0f}s")
        return 0

    print("sampling ...")
    rc.sample(fams, block)
    rows, values = rc.materialise(fams)
    rc.assert_no_excluded(rows)
    freq = collections.Counter(r["freq"] for r in rows)
    code_hash = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()
    summary = {"n_series": len(rows), "n_families": len(fams), "n_target": a.n,
               "exact_max_bytes": int(a.exact_max_gb * 1e9), "min_finite": rc.MIN_FINITE,
               "sources": {"giftevalpretrain": a.gift, "chronos_parquet": a.chronos,
                           "chronos_arrow": a.chronos_real},
               "excluded": excluded, "twins": twins.family, "twin_matches": twins.match,
               "families": rc.family_table(fams), "freq_mix": dict(freq)}
    counts = rc.write_outputs(rows, values, out, Path(a.csv), code_hash, summary)
    print(f"wrote {out} {counts} and {a.csv}")
    print("frequency mix:", dict(freq.most_common()))

    if not a.skip_disjoint:
        ref = rc.refcorpus_hashes(out)
        nd = [h for h, d in ref.values() if not d]
        print(f"within-refcorpus duplicate head hashes: {len(ref) - len({h for h, _ in ref.values()})}"
              f" ({len(nd) - len(set(nd))} non-degenerate); degenerate windows: {len(ref) - len(nd)}")
        r1 = rc.check_overlap(ref, proc, "processed")
        print("processed check:", json.dumps({k: r1[k] for k in ("n_collisions", "n_degenerate_window",
                                                              "checked", "skipped")}))
        r2 = rc.check_overlap(ref, raw, "raw")
        print("raw check:", json.dumps({k: r2[k] for k in ("n_collisions", "n_degenerate_window",
                                                        "checked", "skipped", "n_study_series")}))
        print("degenerate-window collisions (not failures), e.g.:", r1["degenerate_examples"][:3],
              r2["degenerate_examples"][:3])
        print("disjointness: PASS")
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
