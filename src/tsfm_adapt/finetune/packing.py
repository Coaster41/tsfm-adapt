"""F10: packing k runs on one GPU, and the packed-vs-unpacked bit-identity check (§13.1).

Packing = k independent worker processes on the same GPU, each executing its own list of cells
(``finetune.cli``); nothing is shared between them but the device. Results are bit-identical to an
unpacked run iff every output file a run publishes is identical, which ``compare_roots`` checks
via the DONE hashes (``record.json`` excluded: host, timing and the packed flag legitimately differ;
sealed forecasts compared by their path below the results root).

    PYTHONPATH=src python -m tsfm_adapt.finetune.packing check CELLS.json --k 4 --out DIR [cli options]
runs every cell alone (sequentially, root DIR/unpacked) and then k at a time concurrently (root
DIR/packed_k<k>), and writes DIR/packing_check.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from tsfm_adapt.contracts import outputs as out


def _norm_done(done: dict, root: Path) -> dict:
    o = {k: v for k, v in done["outputs"].items() if k != "record.json"}
    for p, h in done.get("sealed_outputs", {}).items():
        o["sealed:" + str(Path(p).relative_to(root))] = h
    return o


def _sidecars(root: Path) -> dict:
    """{run_id: {area: file sha256}} of the published ΔW/adapter areas (M10)."""
    o: dict = {}
    for area in ("deltaw", "adapters"):
        for m in (Path(root) / area).glob("*/*/*/MANIFEST.json"):
            o.setdefault(m.parent.name, {})[area] = json.loads(m.read_text())["files"]
    return o


def compare_roots(a: Path, b: Path) -> dict:
    """Per run_id: 'identical' | 'different' | 'missing_in_b' | 'missing_in_a' (run outputs from the
    DONE hashes plus the published ΔW/adapter files)."""
    res = {}
    sa, sb = _sidecars(a), _sidecars(b)
    da = {p.parent.name: p for p in (Path(a) / "runs").rglob("DONE.json")}
    db = {p.parent.name: p for p in (Path(b) / "runs").rglob("DONE.json")}
    for rid in sorted(set(da) | set(db)):
        if rid not in db:
            res[rid] = "missing_in_b"
        elif rid not in da:
            res[rid] = "missing_in_a"
        else:
            x = _norm_done(json.loads(da[rid].read_text()), Path(a)) | {"sidecar": sa.get(rid)}
            y = _norm_done(json.loads(db[rid].read_text()), Path(b)) | {"sidecar": sb.get(rid)}
            res[rid] = "identical" if x == y else "different"
            if x != y:
                res[rid] = "different: " + ",".join(sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k)))
    return res


def _cli(cells: list[dict], results: Path, extra: list[str], tag: str, packed: bool) -> subprocess.Popen:
    results.mkdir(parents=True, exist_ok=True)
    f = results / f"cells_{tag}.json"
    f.write_text(json.dumps(cells))
    log = open(results / f"log_{tag}.txt", "w")
    cmd = [sys.executable, "-m", "tsfm_adapt.finetune.cli", str(f), "--results", str(results),
           "--local-root", str(results / "_local"),
           "--report", str(results / f"report_{tag}.json"), *extra] + (["--packed"] if packed else [])
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))


def run_unpacked(cells: list[dict], results: Path, extra: list[str]) -> float:
    t0 = time.time()
    for i, c in enumerate(cells):
        if _cli([c], results, extra, f"u{i}", False).wait() != 0:
            raise RuntimeError(f"unpacked worker {i} failed (see {results}/log_u{i}.txt)")
    return time.time() - t0


def run_packed(cells: list[dict], results: Path, extra: list[str], k: int) -> float:
    """k concurrent workers; worker j takes cells j, j+k, ... (fixed lists, no claiming)."""
    t0 = time.time()
    procs = [_cli(cells[j::k], results, extra, f"p{j}", True) for j in range(min(k, len(cells)))]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"packed workers failed: {codes}")
    return time.time() - t0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check"])
    ap.add_argument("cells", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=4)
    a, extra = ap.parse_known_args(argv)
    cells = json.loads(a.cells.read_text())
    tu = run_unpacked(cells, a.out / "unpacked", extra)
    tp = run_packed(cells, a.out / f"packed_k{a.k}", extra, a.k)
    cmp = compare_roots(a.out / "unpacked", a.out / f"packed_k{a.k}")
    n_ok = sum(v == "identical" for v in cmp.values())
    rep = {"k": a.k, "n_cells": len(cells), "wall_unpacked_s": round(tu, 1), "wall_packed_s": round(tp, 1),
           "n_runs": len(cmp), "n_identical": n_ok, "all_identical": n_ok == len(cmp) and len(cmp) > 0, "runs": cmp}
    (a.out / "packing_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "runs"}))


if __name__ == "__main__":
    main()
