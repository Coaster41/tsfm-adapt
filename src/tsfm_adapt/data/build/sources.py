"""Readers for the HF/arrow sources (GIFT-Eval test copies, TIME, GIFT-Eval-Pretrain, BOOM), FreshRetailNet
and the pilot synthetic npz. Each returns ``list[SeriesRec]``; see ``records``."""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from tsfm_adapt.data.build.records import SeriesRec


def _load(d: Path):
    import datasets

    return datasets.load_from_disk(str(d))


def _iso(x) -> str:
    if x is None:
        return ""
    import pandas as pd

    try:
        return pd.Timestamp(x).isoformat()
    except Exception:
        return str(x)


def _rows(d: Path):
    ds = _load(d)
    cols = set(ds.column_names)
    for r in ds:
        t = np.asarray(r["target"], dtype=np.float32)
        names = r.get("variate_names") if "variate_names" in cols else None
        yield str(r["item_id"]), _iso(r.get("start")), t, names


def _variates(item: str, t: np.ndarray, names):
    """-> [(series_id, variable, values)]"""
    if t.ndim == 1:
        return [(item, "", t)]
    names = list(names) if names is not None else [f"v{j:02d}" for j in range(t.shape[0])]
    assert len(names) == t.shape[0], (item, len(names), t.shape)
    return [(f"{item}/{nm}", nm, t[j]) for j, nm in enumerate(names)]


def read_arrow(raw_dir: Path, source_config: str = "", entity: str | None = None, entity_from: str | None = None,
               item_prefix: str | None = None, strip_suffix: str | None = None) -> list[SeriesRec]:
    """Generic HF-arrow reader. Entity = item_id unless ``entity`` is a constant, 'variable' (each variable its
    own entity) or ``entity_from='imos_site'`` (mooring site code from the deployment id)."""
    d = raw_dir / source_config if source_config else raw_dir
    out = []
    for item, start, t, names in _rows(d):
        if item_prefix and not item.startswith(item_prefix):
            continue
        if strip_suffix and item.endswith(strip_suffix):
            item = item[: -len(strip_suffix)]
        for sid, var, v in _variates(item, t, names):
            if entity == "variable":
                ent = var
            elif entity:
                ent = entity
            elif entity_from == "imos_site":
                ent = item.split("_")[1]
            else:
                ent = item
            out.append(SeriesRec(sid, ent, v, variable=var, start=start))
    return out


def read_wiki(raw_dir: Path, source_config: str = "") -> list[SeriesRec]:
    """wiki-rolling_nips holds each page 5 times (rolled copies of lengths 792..912 that are prefixes of each other).
    Keep the longest copy per page; assert the others are its prefixes."""
    rows = list(_rows(raw_dir))
    by_prefix: dict[bytes, list] = {}
    for item, start, t, _ in rows:
        by_prefix.setdefault(t[:300].tobytes() + start.encode(), []).append((item, start, t))
    out = []
    for group in by_prefix.values():
        group.sort(key=lambda x: len(x[2]))
        item, start, longest = group[-1]
        for _, _, t in group[:-1]:
            if not np.array_equal(t, longest[: len(t)], equal_nan=True):
                raise ValueError(f"wiki item {item}: copies are not prefixes of each other")
        page = f"p{int(group[0][0]):05d}"
        out.append(SeriesRec(page, page, longest, start=start, meta={"copies": [g[0] for g in group]}))
    return out


def read_ett(raw_dir: Path, source_config: str = "") -> list[SeriesRec]:
    out = []
    for part in ("ett1", "ett2"):
        for item, start, t, names in _rows(raw_dir / part / "H"):
            names = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]  # ETT column order
            for sid, var, v in _variates(part, t, names):
                out.append(SeriesRec(sid, part, v, variable=var, start=start))
    return out


def read_azure(raw_dir: Path, source_config: str = "") -> list[SeriesRec]:
    out, seen = [], {}
    for part in ("D", "I", "U"):
        for item, start, t, names in _rows(raw_dir / f"azure2019_{part}" / "5T"):
            if item in seen:
                raise ValueError(f"azure VM {item} in both {seen[item]} and {part}")
            seen[item] = part
            vm = item.replace("item_", "vm")
            for sid, var, v in _variates(vm, t, names):
                out.append(SeriesRec(sid, vm, v, variable=var, start=start, meta={"part": part}))
    return out


def read_boom(raw_dir: Path, source_config: str = "5T") -> list[SeriesRec]:
    """BOOM: one dataset; entity = sub-dataset; each variable a series; only sub-datasets of ``source_config``."""
    out = []
    subs = sorted((p for p in raw_dir.iterdir() if p.is_dir() and p.name.endswith(f"-{source_config}")),
                  key=lambda p: int(p.name.split("-")[1]))
    for p in subs:
        ent = "-".join(p.name.split("-")[:2])  # ds-<n>
        for item, start, t, names in _rows(p):
            t2 = t if t.ndim == 2 else t[None]
            for j in range(t2.shape[0]):
                out.append(SeriesRec(f"{ent}/v{j:03d}", ent, t2[j], variable=f"v{j:03d}", start=start))
    return out


def _kdd_meta(monash_dir: Path) -> dict[str, tuple[str, str, str, np.ndarray]]:
    z = zipfile.ZipFile(next(monash_dir.glob("*.zip")))
    txt = z.read(z.namelist()[0]).decode("latin1")
    body = txt.split("@data", 1)[1].strip().splitlines()
    meta = {}
    for line in body:
        name, city, station, meas, _start, vals = line.split(":", 5)
        head = np.array([np.nan if x == "?" else float(x) for x in vals.split(",")], np.float32)
        meta[name] = (city, station, meas, head)
    return meta


def read_kdd(raw_dir: Path, source_config: str = "H") -> list[SeriesRec]:
    """KDD Cup 2018 (GIFT hourly copy); station and measurement from the Monash TSF (raw kdd_cup_2018_monash)."""
    meta = _kdd_meta(raw_dir.parent / "kdd_cup_2018_monash")
    out = []
    for item, start, t, names in _rows(raw_dir / source_config):
        city, station, meas, head = meta[item]
        a, b = t, head
        ok = np.isfinite(a) & np.isfinite(b)
        if len(a) != len(b) or (np.isfinite(a) != np.isfinite(b)).any() or not np.allclose(a[ok], b[ok]):
            raise ValueError(f"KDD {item}: GIFT values do not match the Monash series")
        ent = f"{city}:{station}".replace(" ", "_")
        out.append(SeriesRec(f"{ent}/{meas}", ent, t, variable=meas, start=start, meta={"item": item}))
    return out


def read_freshretail(raw_dir: Path, source_config: str = "hours_sale") -> list[SeriesRec]:
    """FreshRetailNet-50K: hourly sales (24 per day) of each store x product, train (90 d) + eval (7 d) days."""
    import pyarrow.parquet as pq
    import pandas as pd

    cols = ["store_id", "product_id", "dt", "hours_sale"]
    df = pd.concat([pq.read_table(raw_dir / "data" / f"{s}.parquet", columns=cols).to_pandas() for s in ("train", "eval")])
    df = df.sort_values(["store_id", "product_id", "dt"], kind="stable")
    out = []
    for (st, pr), g in df.groupby(["store_id", "product_id"], sort=True):
        days = pd.to_datetime(g.dt.to_numpy())
        if len(days) > 1 and (np.diff(days.values).astype("timedelta64[D]").astype(int) != 1).any():
            raise ValueError(f"freshretail st{st} p{pr}: non-consecutive days")
        v = np.concatenate([np.asarray(h, np.float32) for h in g.hours_sale.to_numpy()])
        sid = f"st{st:04d}_p{pr:04d}"
        out.append(SeriesRec(sid, sid, v, start=days[0].isoformat()))
    return out


def read_pilot_npz(raw_dir: Path, source_config: str = "", key: str = "nar_pos") -> list[SeriesRec]:
    meta = json.loads((raw_dir / f"{key}.json").read_text())
    with np.load(raw_dir / f"{key}.npz") as z:
        names = sorted(z.files, key=lambda s: int(s.split("_")[-1]))
        arrs = [z[k].astype(np.float32) for k in names]
    out = []
    if key == "dysts":
        info = [i for i in meta["series_info"] if i.get("status") != "failed"]
        assert len(info) == len(arrs), (len(info), len(arrs))
        for i, (a, inf) in enumerate(zip(arrs, info)):
            ent = f"{inf['system']}_ic{inf['ic']}"
            out.append(SeriesRec(f"{ent}/x{inf['dim']}", ent, a, variable=f"x{inf['dim']}"))
    else:
        for i, a in enumerate(arrs):
            out.append(SeriesRec(f"s{i:03d}", f"s{i:03d}", a))
    return out


def read(spec, raw_root: Path) -> list[SeriesRec]:
    """Dispatch a DatasetSpec to its reader."""
    raw_dir = Path(raw_root) / spec.raw_source
    fn = globals().get(spec.reader)
    if fn is None:
        from tsfm_adapt.data.build import physio

        fn = getattr(physio, spec.reader)
    if spec.reader in ("read_arrow",):
        kw = dict(spec.reader_kw)
        return fn(raw_dir, source_config=kw.pop("subdir", spec.source_config), **kw)
    if spec.reader in ("read_boom", "read_kdd", "read_freshretail", "read_ett", "read_azure", "read_wiki"):
        return fn(raw_dir, **({"source_config": spec.source_config} if spec.reader in ("read_boom", "read_kdd") else {}))
    if spec.reader == "read_pilot_npz":
        return fn(raw_dir, **spec.reader_kw)
    return fn(raw_dir, **spec.reader_kw)
