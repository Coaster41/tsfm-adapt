"""Check a results root against CONTRACTS §4, §4a, §5 (validation side only: no test target is read).

    PYTHONPATH=src python -m tsfm_adapt.finetune.check_outputs --results R [--local-root L] [--status S]
        [--report CELLS_REPORT.json] [--nas-root N] [--datasets-csv CSV] [--out check.json]

Per published run: DONE hashes verify (run dir and sealed files), record passes ``check_record`` with
schema_version 2, no weights/checkpoints in the run dir, sampled_idx int32 [steps_run, 32], and every
forecast is a float16 q / s_w file (|z| <= 1) with its float32 s_w (> 0) whose rows match the contract
row order length (test/unseen: ``test_windows(group)``; draws: ``zs_l1_ids()``, 9 levels). Diverged runs
have no forecasts. Sidecars: ΔW/adapter manifests only for selected-LR runs that ``sidecar.wants``,
file hashes match, ΔW all F32, node-local staging empty. Heartbeats carry every HEARTBEAT_FIELDS key.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tsfm_adapt.contracts import SCHEMA_VERSION
from tsfm_adapt.contracts import outputs as out
from tsfm_adapt.contracts import sidecar as sc
from tsfm_adapt.contracts import status as st
from tsfm_adapt.contracts.hashing import sha256_file
from tsfm_adapt.contracts.runspec import CellSpec
from tsfm_adapt.contracts.tables import FrozenDataset


def _fd(cache, ds, nas_root, csv):
    if ds not in cache:
        cache[ds] = FrozenDataset.open(ds, nas_root=nas_root, datasets_csv=csv)
    return cache[ds]


def check_root(results: Path, local_root: Path | None = None, status_root: Path | None = None,
               cells_report: list | None = None, nas_root=None, datasets_csv=None) -> dict:
    results = Path(results)
    issues: list[str] = []
    n_runs = n_fc = 0
    cache: dict = {}
    dones = sorted((results / "runs").rglob("DONE.json"))
    for dp in dones:
        d = dp.parent
        done = json.loads(dp.read_text())
        rid = done["run_id"]
        n_runs += 1
        if not out.is_finished(d, done["config_hash"], done["code_hash"], verify_outputs=True):
            issues.append(f"{rid}: DONE hashes do not verify")
        if done.get("schema_version") != SCHEMA_VERSION:
            issues.append(f"{rid}: DONE schema_version {done.get('schema_version')}")
        bad = [k for k in done["outputs"] if out.RUN_DIR_FORBIDDEN.search(k)]
        if bad:
            issues.append(f"{rid}: weights in run dir {bad}")
        rec = json.loads((d / "record.json").read_text())
        try:
            out.check_record(rec)
        except Exception as e:  # noqa: BLE001
            issues.append(f"{rid}: record {e}")
        if rec.get("schema_version") != SCHEMA_VERSION:
            issues.append(f"{rid}: record schema_version {rec.get('schema_version')}")
        fd = _fd(cache, done["spec"]["dataset"], nas_root, datasets_csv)
        if rec["status"] == "diverged":
            if rec.get("forecast_files") or done.get("sealed_outputs") or any(
                    k.startswith("forecasts/") for k in done["outputs"]):
                issues.append(f"{rid}: diverged run has forecasts")
            continue
        if rec.get("steps_run"):
            idx = np.load(d / "sampled_idx.npy")
            if idx.dtype != np.int32 or idx.shape != (rec["steps_run"], 32):
                issues.append(f"{rid}: sampled_idx {idx.dtype} {idx.shape}")
        for f in rec.get("forecast_files") or []:
            p = Path(f["file"]) if Path(f["file"]).is_absolute() else d / f["file"]
            group, ckpt = p.name[:-4].split("__")
            if ckpt not in out.CKPTS or group not in out.FORECAST_GROUPS:
                issues.append(f"{rid}: forecast name {p.name}")
            z, s = out.load_forecast_scaled(p)
            n_fc += 1
            n_exp = len(fd.zs_l1_ids()) if group == "draws" else len(fd.test_windows(group))
            levels = len(rec["quantile_levels"])
            if z.dtype != np.float16 or z.shape != (n_exp, levels, fd.H):
                issues.append(f"{rid}: {p.name} {z.dtype} {z.shape} != ({n_exp}, {levels}, {fd.H})")
            if group == "draws" and levels != 9:
                issues.append(f"{rid}: draws has {levels} levels")
            if s.dtype != np.float32 or s.shape != (len(z),) or not (s > 0).all() or not np.isfinite(s).all():
                issues.append(f"{rid}: {p.name} bad s_w")
            zf = np.asarray(z, np.float32)
            if np.nanmax(np.abs(zf)) > 1.0 or np.isinf(zf).any():
                issues.append(f"{rid}: {p.name} |q/s_w| > 1 or inf")
            if Path(f["file"]).is_absolute() != ("sealed" in f):
                issues.append(f"{rid}: {p.name} sealed flag")
            role = fd.row["role"]
            root = out.sealed_root_for(role, group)
            if (root is None) == Path(f["file"]).is_absolute():
                issues.append(f"{rid}: {p.name} sealed in the wrong place (role {role})")
    # sidecars
    n_side = 0
    for area in sc.AREAS:
        for m in sc.index(results, area):
            n_side += 1
            rid = m["run_id"]
            fdir = results / area / m["spec"]["model"] / m["spec"]["dataset"] / rid
            for name, h in m["files"].items():
                if sha256_file(fdir / name) != h:
                    issues.append(f"{rid}: {area}/{name} hash")
                if area == "deltaw" and sc.safetensors_dtypes(fdir / name) != {"F32"}:
                    issues.append(f"{rid}: ΔW not F32")
            if m["spec"]["lr_mult"] != m["selected_lr"]:
                issues.append(f"{rid}: {area} published at a non-selected LR")
    if cells_report:  # every selected-LR ok run that wants a sidecar has one
        for c in cells_report:
            if c.get("status") != "complete":
                continue
            cell = CellSpec.from_dict(c["cell"])
            fd = _fd(cache, cell.dataset, nas_root, datasets_csv)
            lr = c["selected_lr"]
            for r in [*cell.sweep_runs(), *cell.seed_runs(lr), *cell.replacement_runs(lr, 2)]:
                if r.lr_mult != lr or r.run_id not in c["runs"]:
                    continue
                dn = out.read_done(out.run_dir(results, r))
                for area in sc.AREAS:
                    want = sc.wants(area, r, fd.row["role"]) and dn and dn["status"] == "ok"
                    has = sc.read_manifest(sc.area_dir(results, area, r)) is not None
                    if bool(want) != has:
                        issues.append(f"{r.run_id}: {area} published={has} expected={bool(want)}")
    if local_root is not None:
        left = [str(p) for p in (Path(local_root) / "sidecar").rglob("*") if p.is_file()]
        if left:
            issues.append(f"staging not empty: {left[:5]}")
    n_hb = 0
    if status_root is not None:
        for p in (Path(status_root) / "heartbeats").rglob("*.json"):
            n_hb += 1
            hb = json.loads(p.read_text())
            miss = st.HEARTBEAT_FIELDS - hb.keys()
            if miss:
                issues.append(f"heartbeat {p.name} missing {sorted(miss)}")
    return {"n_runs": n_runs, "n_forecast_files": n_fc, "n_sidecars": n_side, "n_heartbeats": n_hb,
            "n_issues": len(issues), "issues": issues}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--local-root", type=Path, default=None)
    ap.add_argument("--status", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--nas-root", type=Path, default=None)
    ap.add_argument("--datasets-csv", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    rep = json.loads(a.report.read_text()) if a.report else None
    r = check_root(a.results, a.local_root, a.status, rep, a.nas_root, a.datasets_csv)
    if a.out:
        a.out.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "issues"} | {"issues": r["issues"][:20]}, indent=1))


if __name__ == "__main__":
    main()
