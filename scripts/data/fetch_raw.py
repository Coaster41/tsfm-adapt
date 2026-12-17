"""Fetch / copy raw study datasets to $NAS_ROOT/data/raw/<dataset_id>/ with a SOURCE.json each.

Owned by the `data` worktree after step 0. Started by the lead session (step 0) because the
downloads are network-bound. Contract: docs/CONTRACTS.md §2 (raw layout).

Each item is written to `<raw>/.partial-<id>/` and renamed to `<raw>/<id>/` only after every file
is fetched and hashed, so a present `<raw>/<id>/SOURCE.json` means the item is complete.

Usage:
    python -I scripts/data/fetch_raw.py --list
    python -I scripts/data/fetch_raw.py ITEM [ITEM ...]     # or: all-remote, all-local
Run with the project venv; it imports nothing from the repo.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

NAS_ROOT = Path(os.environ.get("NAS_ROOT", "/extra/datalab_scratch0/ctadler/tsfm-adapt"))
RAW = NAS_ROOT / "data" / "raw"
GT = Path(os.environ.get("GIFT_EVAL", "/srv/disk00/ctadler/uni2ts/datasets/giftevaltest"))
GP = Path(os.environ.get("GIFT_EVAL_PRETRAIN", "/srv/disk00/ctadler/uni2ts/datasets/giftevalpretrain"))
PILOT_ROOT = Path(os.environ.get("PILOT_SRC", "/scratch/ctadler/tsfm-adapt-data"))
GIFT_PROPS = Path("/srv/disk00/ctadler/gift-eval/notebooks/dataset_properties.json")

TIME_REPO = "Real-TSF/TIME"
TIME_LIC = "CC BY-NC 4.0 (TIME README)"

# dataset_id -> TIME folder(s)
TIME_ITEMS = {
    "sg_carpark": ["SG_Carpark"],
    "imos_coastal_ts": ["Coastal_T_S"],
    "imos_current_velocity": ["current_velocity"],
    "oil_prices": ["Oil_Price"],
    "smart_manufacturing": ["Smart_Manufacturing"],
    "eweld": ["EWELD_Load"],
    "us_treasury": ["US_Term_Structure"],
    "metropt3": ["MetroPT-3"],
    "azure_vm_2019": ["azure2019_D", "azure2019_I", "azure2019_U"],
}
# dataset_id -> GIFT-Eval test folders (copied whole; frequency choice is the data worktree's)
GT_ITEMS = {
    "electricity": ["electricity"],
    "solar": ["solar"],
    "loop_seattle": ["LOOP_SEATTLE"],
    "hierarchical_sales": ["hierarchical_sales"],
    "jena": ["jena_weather"],
    "kdd_cup_2018": ["kdd_cup_2018_with_missing"],
    "m4_daily": ["m4_daily"],
    "m4_monthly": ["m4_monthly"],
    "ett": ["ett1", "ett2"],
    "bitbrains": ["bitbrains_fast_storage", "bitbrains_rnd"],
    "m4_hourly": ["m4_hourly"],  # m4_hourly, hospital: not study datasets: ZS-parity gate (§13.2) and unit tests only
    "hospital": ["hospital"],
}
# dataset_id -> GIFT-Eval-Pretrain folder (only these six; never the rest of the corpus)
GP_ITEMS = {
    "london_smart_meters": "london_smart_meters_with_missing",
    "pedestrian": "pedestrian_counts",
    "m5": "m5",
    "wiki": "wiki-rolling_nips",
    "ilinet": "cdc_fluview_ilinet",
    "wind_farms": "wind_farms_with_missing",
}

SLEEP_BASE = "https://physionet.org/files/sleep-edfx/1.0.0/"
PPG_URL = "https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip"
TEP_DOI = "doi:10.7910/DVN/6C3JR1"
DV = "https://dataverse.harvard.edu"


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def file_table(root: Path) -> list[dict]:
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "SOURCE.json" and ".cache" not in p.parts:
            out.append({"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256(p)})
    return out


def finish(item: str, tmp: Path, meta: dict) -> None:
    meta = {"dataset_id": item, **meta, "fetched_utc": now(), "files": file_table(tmp)}
    meta["total_bytes"] = sum(f["bytes"] for f in meta["files"])
    shutil.rmtree(tmp / ".cache", ignore_errors=True)  # huggingface_hub local_dir metadata
    (tmp / "SOURCE.json").write_text(json.dumps(meta, indent=1))
    final = RAW / item
    if final.exists():
        raise SystemExit(f"{final} exists; refusing to overwrite")
    os.rename(tmp, final)
    print(f"[{now()}] DONE {item}: {meta['total_bytes'] / 1e6:.1f} MB, {len(meta['files'])} files", flush=True)


def start(item: str) -> Path | None:
    if (RAW / item / "SOURCE.json").exists():
        print(f"skip {item}: complete", flush=True)
        return None
    tmp = RAW / f".partial-{item}"
    tmp.mkdir(parents=True, exist_ok=True)  # resumable: hf/curl skip or resume existing files
    print(f"[{now()}] START {item}", flush=True)
    return tmp


def hf(repo: str, patterns: list[str] | None, tmp: Path):
    from huggingface_hub import HfApi, snapshot_download

    rev = HfApi().dataset_info(repo).sha
    snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=patterns, local_dir=tmp,
                      max_workers=4)
    return rev


def do_time(item: str) -> None:
    if (tmp := start(item)) is None:
        return
    folders = TIME_ITEMS[item]
    rev = hf(TIME_REPO, [f"{f}/*" for f in folders] + [f"{f}/**" for f in folders] + ["README.md"], tmp)
    finish(item, tmp, {"source": f"hf://datasets/{TIME_REPO}", "folders": folders, "revision": rev,
                       "licence": TIME_LIC})


def do_hf_whole(item: str, repo: str, licence: str) -> None:
    if (tmp := start(item)) is None:
        return
    rev = hf(repo, None, tmp)
    finish(item, tmp, {"source": f"hf://datasets/{repo}", "revision": rev, "licence": licence})


def curl(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", str(dest), url], check=True)


def do_sleep() -> None:
    item = "sleep_edf"
    if (tmp := start(item)) is None:
        return
    sums = urllib.request.urlopen(SLEEP_BASE + "SHA256SUMS.txt").read().decode()
    want = [(h, f) for h, f in (ln.split(maxsplit=1) for ln in sums.splitlines() if ln.strip())
            if f.endswith("-PSG.edf")]
    (tmp / "SHA256SUMS.txt").write_text(sums)
    for i, (h, f) in enumerate(want):
        dest = tmp / f
        if dest.exists() and sha256(dest) == h:
            continue
        curl(SLEEP_BASE + f, dest)
        if sha256(dest) != h:
            raise SystemExit(f"sha256 mismatch {f}")
        if i % 20 == 0:
            print(f"  sleep_edf {i + 1}/{len(want)}", flush=True)
    finish(item, tmp, {"source": SLEEP_BASE, "revision": "1.0.0", "licence": "ODC-By 1.0",
                       "note": "PSG EDF files only (all channels incl. EEG Fpz-Cz; channels cannot be "
                               "fetched separately). Hypnograms not fetched. sha256 verified vs SHA256SUMS.txt",
                       "n_records": len(want)})


def do_sleep_hyp() -> None:
    """The 153 Sleep-Cassette hypnograms (EDF+ annotations), sha256-verified against SHA256SUMS.txt."""
    item = "sleep_edf_hypnograms"
    if (tmp := start(item)) is None:
        return
    sums = urllib.request.urlopen(SLEEP_BASE + "SHA256SUMS.txt").read().decode()
    want = [(h, f) for h, f in (ln.split(maxsplit=1) for ln in sums.splitlines() if ln.strip())
            if f.startswith("sleep-cassette/SC") and f.endswith("-Hypnogram.edf")]
    (tmp / "SHA256SUMS.txt").write_text(sums)
    for i, (h, f) in enumerate(want):
        dest = tmp / f
        if dest.exists() and sha256(dest) == h:
            continue
        curl(SLEEP_BASE + f, dest)
        if sha256(dest) != h:
            raise SystemExit(f"sha256 mismatch {f}")
        if i % 20 == 0:
            print(f"  sleep_edf_hypnograms {i + 1}/{len(want)}", flush=True)
    finish(item, tmp, {"source": SLEEP_BASE + "sleep-cassette/", "revision": "1.0.0", "licence": "ODC-By 1.0",
                       "note": "Sleep-Cassette (SC) *-Hypnogram.edf only; sha256 verified vs SHA256SUMS.txt. "
                               "Names differ from PSG files in the last two letters; match on the first 6 chars.",
                       "n_records": len(want)})


def do_ppg() -> None:
    item = "ppg_dalia"
    if (tmp := start(item)) is None:
        return
    curl(PPG_URL, tmp / "ppg+dalia.zip")
    finish(item, tmp, {"source": PPG_URL, "revision": "UCI id 495 (static download)",
                       "licence": "CC BY 4.0 (UCI)", "note": "zip not unpacked"})


def do_tep() -> None:
    item = "tennessee_eastman"
    if (tmp := start(item)) is None:
        return
    # urllib's default user agent gets 403 from Dataverse; curl's does not
    meta = json.loads(subprocess.run(["curl", "-sSfL", f"{DV}/api/datasets/:persistentId/?persistentId={TEP_DOI}"],
                                     check=True, capture_output=True).stdout)
    ver = meta["data"]["latestVersion"]
    files = []
    for f in ver["files"]:
        df = f["dataFile"]
        dest = tmp / df["filename"]
        if not (dest.exists() and dest.stat().st_size == df["filesize"]):
            curl(f"{DV}/api/access/datafile/{df['id']}", dest)
        md5 = hashlib.md5(dest.read_bytes()).hexdigest()
        if md5 != df.get("md5"):
            raise SystemExit(f"md5 mismatch {df['filename']}")
        files.append({"id": df["id"], "filename": df["filename"], "md5": md5})
    finish(item, tmp, {"source": f"{DV}/dataset.xhtml?persistentId={TEP_DOI}",
                       "revision": f"version {ver.get('versionNumber')}.{ver.get('versionMinorNumber')}",
                       "licence": "CC0 1.0 (Dataverse user agreement)", "dataverse_files": files})


def copy_local(item: str, srcs: list[Path], upstream: str, licence: str, flatten: bool) -> None:
    if (tmp := start(item)) is None:
        return
    for s in srcs:
        dest = tmp if flatten else tmp / s.name
        if s.is_dir():
            shutil.copytree(s, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(s, dest / s.name if dest.is_dir() else dest)
    finish(item, tmp, {"source": "local copy", "local_paths": [str(s) for s in srcs], "upstream": upstream,
                       "revision": "unknown (local copy; upstream revision not recorded)", "licence": licence})


def items() -> dict:
    d = {k: (lambda k=k: do_time(k)) for k in TIME_ITEMS}
    d["freshretailnet_50k"] = lambda: do_hf_whole("freshretailnet_50k", "Dingdong-Inc/FreshRetailNet-50K", "CC BY 4.0")
    d["boom"] = lambda: do_hf_whole("boom", "Datadog/BOOM", "Apache-2.0")
    d["sleep_edf"] = do_sleep
    d["sleep_edf_hypnograms"] = do_sleep_hyp
    d["ppg_dalia"] = do_ppg
    d["tennessee_eastman"] = do_tep
    for k, fs in GT_ITEMS.items():
        d[k] = (lambda k=k, fs=fs: copy_local(k, [GT / f for f in fs], "hf://datasets/Salesforce/GiftEval",
                                              "Apache-2.0 (GIFT-Eval); per-dataset upstream licences apply",
                                              flatten=len(fs) == 1))
    for k, f in GP_ITEMS.items():
        d[k] = (lambda k=k, f=f: copy_local(k, [GP / f], "hf://datasets/Salesforce/GiftEvalPretrain",
                                            "Apache-2.0 (GIFT-Eval-Pretrain); per-dataset upstream licences apply",
                                            flatten=True))
    d["mitbih"] = lambda: copy_local("mitbih", [PILOT_ROOT / "raw" / "mitdb"],
                                     "https://physionet.org/content/mitdb/1.0.0/", "ODC-By 1.0", flatten=True)
    d["pilot_synthetic"] = lambda: copy_local(
        "pilot_synthetic", [PILOT_ROOT / "pilot" / f"{n}.{e}" for n in ("nar_pos", "dysts") for e in ("npz", "json")],
        "generated by scripts/make_pilot_data.py", "n/a (synthetic)", flatten=True)
    d["gift_eval_meta"] = lambda: copy_local("gift_eval_meta", [GIFT_PROPS],
                                             "github.com/SalesforceAIResearch/gift-eval notebooks/dataset_properties.json",
                                             "Apache-2.0", flatten=True)
    d["gift_eval_results"] = lambda: copy_local(
        "gift_eval_results",
        [GIFT_PROPS.parents[1] / "results" / f for f in
         ("chronos-2", "Moirai2", "TimesFM-2.5", "FlowState-r1.1", "Kairos_23m", "seasonal_naive")],
        "github.com/SalesforceAIResearch/gift-eval results/<model>/all_results.csv (published leaderboard rows; "
        "used only by the ZS-parity gate)", "Apache-2.0", flatten=False)
    return d


REMOTE = list(TIME_ITEMS) + ["freshretailnet_50k", "tennessee_eastman", "ppg_dalia", "boom", "sleep_edf",
                                 "sleep_edf_hypnograms"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="*")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    d = items()
    if a.list:
        for k in d:
            print(k, "done" if (RAW / k / "SOURCE.json").exists() else "")
        return
    sel = []
    for x in a.items:
        sel += REMOTE if x == "all-remote" else [k for k in d if k not in REMOTE] if x == "all-local" else [x]
    RAW.mkdir(parents=True, exist_ok=True)
    failed = []
    for k in sel:
        try:
            d[k]()
        except BaseException as e:  # keep going; report at the end
            print(f"[{now()}] FAIL {k}: {e!r}", flush=True)
            failed.append(k)
    print(f"[{now()}] finished; failed={failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
