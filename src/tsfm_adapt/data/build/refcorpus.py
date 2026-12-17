"""Reference corpus (spec §7.0): 5,000 univariate series from GIFT-Eval-Pretrain + chronos_datasets.

Sampling rule (key ``refcorpus``):

- a *family* is one source folder, except ``cmip6_*``, ``era5_*``, ``largest_*`` and ``bdg-2_*``,
  which each form one family;
- a multivariate row with k variates is k univariate series ("units");
- units with < 64 finite values (all-NaN included) are dropped before sampling and counted;
- 5,000 is split equally over families with water-filling (a family with fewer valid units than
  its share gives all of them; the rest is re-split over the others); integer remainders go to
  families chosen with ``rng("refcorpus")``;
- within a family, units are ordered by (folder, row, variate) and sampled uniformly without
  replacement with ``rng("refcorpus|<family>")``;
- the sampling weight of a series is ``quota / n_valid`` (its inclusion probability).

Folders larger than ``exact_max_bytes`` (era5, cmip6, buildings_900k, ...) are not scanned in
full: their units are visited in a uniformly random order (``rng("refcorpus|<family>").permutation``)
and the first ``quota`` valid ones are kept, which is the same distribution as sampling uniformly
among valid units. Their ``n_valid`` is estimated as ``n_units * accepted / examined``.

Source roots are passed in by the caller (``scripts/data/build_refcorpus.py``); no paths here.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tsfm_adapt.contracts.seeding import KEY_REFCORPUS, rng

MIN_FINITE = 64
N_DEFAULT = 5000
HASH_N = 256
GROUPED_PREFIXES = ("cmip6_", "era5_", "largest_", "bdg-2_")

# ---- exclusions ---------------------------------------------------------------------------------
LOCAL_ONLY_PREFIXES = ("rmisc_", "synth_")
LOCAL_ONLY_NAMES = {"chronos_tsmixup_10m", "chronos_kernel_synth_1m", "gift_eval_train_split",
                    "gift_eval_train_split_ew0"}
STUDY_NAMES = {
    "london_smart_meters_with_missing": "study: London Smart Meters",
    "lcl": "study relative: Low Carbon London = source of London Smart Meters",
    "pedestrian_counts": "study: Pedestrian",
    "wiki-rolling_nips": "study: Wiki",
    "m5": "study: M5",
    "cdc_fluview_ilinet": "study: ILINet",
    "cdc_fluview_who_nrevss": "study relative: CDC FluView (ILINet source)",
    "wind_farms_with_missing": "study: Wind Farms",
    "azure_vm_traces_2017": "study relative: Azure VM traces (Azure VM 2019)",
    "beijing_air_quality": "study relative: Beijing air quality (KDD Cup 2018 stations)",
    "monash_kdd_cup_2018": "study: KDD Cup 2018",
    "electricity_15min": "study: Electricity (UCI LD2011-2014)",
    "solar": "study: Solar (NREL)",
    "monash_hospital": "gate dataset: Hospital",
}
STUDY_PATTERNS = [  # (regex on the lower-cased folder name, reason)
    (r"^m4_", "study: M4"),
    (r"^electricity", "study: Electricity"),
    (r"^solar($|_\d|_nrel|_10)", "study: Solar (NREL)"),
    (r"loop_seattle", "study: LOOP Seattle"),
    (r"^ett\d*($|_)", "study: ETT"),
    (r"jena", "study: Jena weather"),
    (r"hierarchical_sales", "study: hierarchical sales"),
    (r"bitbrains", "study: Bitbrains"),
    (r"^boom", "study: BOOM"),
    (r"metropt", "study: MetroPT-3"),
    (r"tennessee", "study: Tennessee Eastman"),
    (r"mitbih|mit-bih", "study: MIT-BIH"),
    (r"sleep", "study: Sleep-EDF"),
    (r"ppg", "study: PPG-DaLiA"),
    (r"treasury|term_structure", "study: US Treasury"),
    (r"oil_price", "study: Oil prices"),
    (r"eweld", "study: EWELD"),
    (r"carpark", "study: SG Carpark"),
    (r"imos|coastal_t_s|current_velocity", "study: IMOS"),
    (r"smart_manufacturing", "study: Smart Manufacturing"),
    (r"freshretail", "study: FreshRetailNet"),
    (r"dysts", "study: dysts"),
    (r"kdd_cup_2018", "study: KDD Cup 2018"),
    (r"london_smart_meters", "study: London Smart Meters"),
    (r"pedestrian", "study: Pedestrian"),
    (r"wiki", "study: Wiki"),
    (r"fluview|ilinet", "study: ILINet"),
    (r"wind_farms", "study: Wind Farms"),
    (r"azure_vm", "study: Azure VM"),
    (r"hospital", "gate dataset: Hospital"),
]


def exclusion_reason(name: str) -> str | None:
    """Why a source folder is excluded, or None if it may be sampled."""
    if name in LOCAL_ONLY_NAMES or name.startswith(LOCAL_ONLY_PREFIXES):
        return "local-only addition (not part of the HF corpora)"
    if name in STUDY_NAMES:
        return STUDY_NAMES[name]
    low = name.lower()
    for pat, why in STUDY_PATTERNS:
        if re.search(pat, low):
            return why
    return None


def family_of(folder: str) -> str:
    for p in GROUPED_PREFIXES:
        if folder.startswith(p):
            return p[:-1]
    return folder


# ---- arrow / parquet access ---------------------------------------------------------------------
def _open_arrow(path: str):
    import pyarrow as pa

    src = pa.memory_map(path)
    try:
        return pa.ipc.open_stream(src).read_all()
    except pa.ArrowInvalid:
        src = pa.memory_map(path)
        return pa.ipc.open_file(src).read_all()


def _np(arr) -> np.ndarray:
    return arr.to_numpy(zero_copy_only=False)


def _lengths(list_arr) -> np.ndarray:
    import pyarrow as pa

    if pa.types.is_fixed_size_list(list_arr.type):
        return np.full(len(list_arr), list_arr.type.list_size, dtype=np.int64)
    return np.nan_to_num(_np(list_arr.value_lengths()).astype(np.float64)).astype(np.int64)


def _is_2d(typ) -> bool:
    import pyarrow as pa

    return pa.types.is_list(typ.value_type) or pa.types.is_large_list(typ.value_type) or \
        pa.types.is_fixed_size_list(typ.value_type)


class _TableCache:
    def __init__(self, maxsize: int = 6):
        self.maxsize, self.d = maxsize, OrderedDict()

    def get(self, path: str):
        if path in self.d:
            self.d.move_to_end(path)
            return self.d[path]
        t = _open_arrow(path)
        self.d[path] = t
        if len(self.d) > self.maxsize:
            self.d.popitem(last=False)
        return t


_CACHE = _TableCache()

REAL_FREQ = {"mexico_city_bikes": "H", "monash_temperature_rain": "D", "ushcn_daily": "D",
             "weatherbench_daily": "D", "weatherbench_weekly": "W"}


@dataclass
class Folder:
    name: str
    kind: str            # 'gift' | 'chronos_parquet' | 'chronos_arrow'
    path: Path
    files: list[str]
    nbytes: int
    shard_rows: np.ndarray = None   # rows per file
    nvar: np.ndarray = None         # variates per row (all rows)
    two_d: bool = False

    @property
    def source_kind(self) -> str:
        return "giftevalpretrain" if self.kind == "gift" else "chronos_datasets"

    @property
    def n_rows(self) -> int:
        return int(self.shard_rows.sum())

    @property
    def n_units(self) -> int:
        return int(self.nvar.sum())

    # -- structure (cheap: metadata + list offsets only) --
    def load_structure(self) -> None:
        if self.shard_rows is not None:
            return
        rows, nv = [], []
        if self.kind == "chronos_parquet":
            import pyarrow.parquet as pq

            for f in self.files:
                pf = pq.ParquetFile(f)
                rows.append(pf.metadata.num_rows)
            nv = [np.ones(sum(rows), dtype=np.int64)]
        else:
            for f in self.files:
                t = _open_arrow(f)
                col = t.column("target")
                rows.append(t.num_rows)
                self.two_d = _is_2d(col.type)
                if self.two_d:
                    nv.extend(_lengths(c) for c in col.chunks)
                else:
                    nv.append(np.ones(t.num_rows, dtype=np.int64))
                del t, col
        self.shard_rows = np.asarray(rows, dtype=np.int64)
        self.nvar = np.concatenate(nv) if nv else np.zeros(0, np.int64)

    def _locate(self, row: int) -> tuple[str, int]:
        cs = np.cumsum(self.shard_rows)
        k = int(np.searchsorted(cs, row, side="right"))
        return self.files[k], int(row - (cs[k - 1] if k else 0))

    # -- exact scan: finite counts of every unit, in (row, variate) order --
    def finite_counts(self, block: "StudyHashes | None" = None) -> tuple[np.ndarray, np.ndarray]:
        """Finite-value count per unit and whether the unit's head window is a study series."""
        out, blk = [], []
        if self.kind == "chronos_parquet":
            import pyarrow.parquet as pq

            chunks = (ch for f in self.files
                      for ch in pq.read_table(f, columns=["target"]).column("target").chunks)
        else:
            chunks = (ch.flatten() if self.two_d else ch
                      for f in self.files for ch in _open_arrow(f).column("target").chunks)
        for ch in chunks:
            c, b = _counts_1d(ch, block)
            out.append(c)
            blk.append(b)
        if not out:
            return np.zeros(0, np.int64), np.zeros(0, bool)
        return np.concatenate(out), np.concatenate(blk)

    # -- random access --
    def read_unit(self, row: int, var: int) -> np.ndarray:
        if self.kind == "chronos_parquet":
            t = self._parquet_rows([row], ["target"])
            v = t.column("target")[0].values
        else:
            f, r = self._locate(row)
            cell = _CACHE.get(f).column("target")[r]
            v = cell.values[var].values if self.two_d else cell.values
        return _np(v).astype(np.float32)

    def row_meta(self, row: int) -> dict:
        """item_id, freq, start (ISO of the untrimmed first point, '' if unknown)."""
        if self.kind == "chronos_parquet":
            t = self._parquet_rows([row], ["id", "timestamp"])
            ts = t.column("timestamp")[0].values
            ts = _np(ts)
            return {"item_id": str(t.column("id")[0]), "freq": _infer_freq(ts), "timestamps": ts}
        f, r = self._locate(row)
        t = _CACHE.get(f)
        names = t.schema.names
        item = str(t.column("item_id")[r]) if "item_id" in names else str(row)
        if self.kind == "chronos_arrow":
            return {"item_id": item, "freq": REAL_FREQ.get(self.name, ""), "start": ""}
        freq = str(t.column("freq")[r]) if "freq" in names else ""
        start = t.column("start")[r].as_py() if "start" in names else None
        return {"item_id": item, "freq": freq, "start": "" if start is None else str(start)}

    def _parquet_rows(self, rows, columns):
        import pyarrow.parquet as pq

        # chronos parquet folders are single-file and small: cache the one being read
        key = self.files[0]
        if key not in _PQ:
            _PQ.clear()
            _PQ[key] = pq.read_table(key, columns=["id", "timestamp", "target"], memory_map=True)
        return _PQ[key].select(columns).take(rows)


_PQ: dict = {}


def _counts_1d(list_arr, block: "StudyHashes | None" = None) -> tuple[np.ndarray, np.ndarray]:
    """Finite-value count per element of a list<float> array (slice-safe), and a mask of elements
    with >= MIN_FINITE finite values whose head window matches a (non-degenerate) study series."""
    lens = _lengths(list_arr)
    vals = _np(list_arr.flatten()).astype(np.float32)
    isf = np.isfinite(vals)
    fin = np.concatenate([[0], np.cumsum(isf)])
    ends = np.cumsum(lens)
    starts = ends - lens
    counts = fin[ends] - fin[starts]
    blocked = np.zeros(len(lens), bool)
    if block is not None and block.first.size:
        ok = np.flatnonzero(counts >= MIN_FINITE)
        first = np.empty(len(ok), np.float32)
        for j, i in enumerate(ok):  # first finite value of each unit
            k = starts[i]
            if not isf[k]:
                k += int(np.argmax(isf[starts[i]: ends[i]]))
            first[j] = vals[k]
        for i in ok[np.isin(first, block.first)]:
            blocked[i] = block.blocks(vals[starts[i]: ends[i]])
    return counts, blocked


def _infer_freq(ts: np.ndarray) -> str:
    import pandas as pd

    try:
        f = pd.infer_freq(pd.DatetimeIndex(ts[: min(len(ts), 8)]))
        return f or ""
    except Exception:
        return ""


def _shift_start(start: str, freq: str, k: int) -> str:
    if not start or k == 0:
        return start
    import pandas as pd

    try:
        return str(pd.Timestamp(start) + k * pd.tseries.frequencies.to_offset(freq))
    except Exception:
        return ""


# ---- discovery ----------------------------------------------------------------------------------
def discover(gift_root: Path | None, chronos_parquet_root: Path | None,
             chronos_arrow_root: Path | None) -> tuple[list[Folder], dict[str, str]]:
    """All candidate folders (sorted) and ``{source/name: reason}`` for every excluded entry."""
    folders, excluded = [], {}

    def size(fs):
        return sum(os.path.getsize(f) for f in fs)

    for root, kind, pat in ((gift_root, "gift", "*.arrow"),
                            (chronos_parquet_root, "chronos_parquet", "*.parquet"),
                            (chronos_arrow_root, "chronos_arrow", "*.arrow")):
        if root is None:
            continue
        tag = "giftevalpretrain" if kind == "gift" else ("chronos_datasets/eval" if kind ==
                                                         "chronos_parquet" else "chronos_datasets/real")
        for name in sorted(os.listdir(root)):
            p = Path(root) / name
            if name.startswith("."):
                continue
            if not p.is_dir():
                excluded[f"{tag}/{name}"] = "not a dataset folder"
                continue
            why = exclusion_reason(name)
            if not why and any(f.name == name for f in folders):
                why = "same folder name already taken from an earlier source (duplicate copy)"
            if why:
                excluded[f"{tag}/{name}"] = why
                continue
            fs = sorted(glob.glob(str(p / pat)))
            if not fs:
                excluded[f"{tag}/{name}"] = "no data files"
                continue
            folders.append(Folder(name, kind, p, fs, size(fs)))
    return folders, excluded


# ---- allocation ---------------------------------------------------------------------------------
def water_fill(n_avail: dict[str, int], total: int, gen: np.random.Generator) -> dict[str, int]:
    """Equal split of ``total`` over families with water-filling; integer remainders go to
    families drawn without replacement by ``gen`` (families visited in sorted order)."""
    quota = {f: 0 for f in n_avail}
    active = sorted(f for f in n_avail if n_avail[f] > 0)
    remaining = min(total, sum(n_avail.values()))
    while active and remaining > 0:
        share = remaining // len(active)
        small = [f for f in active if n_avail[f] <= share]
        if small:
            for f in small:
                quota[f] = n_avail[f]
                remaining -= n_avail[f]
            active = [f for f in active if f not in small]
            continue
        r = remaining - share * len(active)
        for f in active:
            quota[f] = share
        if r:
            for i in gen.choice(len(active), size=r, replace=False):
                quota[active[int(i)]] += 1
        remaining = 0
    return quota


# ---- the build ----------------------------------------------------------------------------------
@dataclass
class Family:
    name: str
    folders: list[Folder]
    exact: bool
    n_units: int = 0
    n_valid: float = 0.0
    n_allnan: int = 0
    n_short: int = 0
    valid_idx: np.ndarray | None = None   # exact families only
    quota: int = 0
    sampled: list = field(default_factory=list)  # unit indices
    examined: int = 0                     # lazy families: units visited
    n_overlap: int = 0                    # valid units dropped because they are study series
    n_dup: int = 0                        # valid chronos units dropped as copies of GIFT units

    @property
    def nbytes(self) -> int:
        return sum(f.nbytes for f in self.folders)

    def unit_index(self):
        """(folder_pos, row, var) arrays mapping family unit index -> location (built lazily)."""
        if not hasattr(self, "_uix"):
            starts = []
            for f in self.folders:
                starts.append(np.concatenate([[0], np.cumsum(f.nvar)]))
            self._uix = starts
            self._fcum = np.cumsum([f.n_units for f in self.folders])
        return self._uix, self._fcum

    def locate(self, u: int) -> tuple[Folder, int, int]:
        starts, fcum = self.unit_index()
        k = int(np.searchsorted(fcum, u, side="right"))
        u0 = u - (int(fcum[k - 1]) if k else 0)
        row = int(np.searchsorted(starts[k], u0, side="right") - 1)
        return self.folders[k], row, int(u0 - starts[k][row])


# ---- chronos copies of GIFT-Eval-Pretrain folders ------------------------------------------------
PREFIX_LEVELS = (32, 256, 2048)


def _prefix_key(seg: np.ndarray, levels=PREFIX_LEVELS) -> str | None:
    """sha256 of the first ``n`` finite values for the smallest ``n`` in ``levels`` whose window is
    non-degenerate (the level is part of the key); None if no level qualifies. Two copies of a
    series that agree on a long enough prefix get the same key even when one is truncated."""
    fin = seg[np.isfinite(seg)]
    for n in levels:
        if len(fin) < n:
            return None
        w = fin[:n]
        if not is_degenerate(w):
            return f"{n}:" + hashlib.sha256(w.tobytes()).hexdigest()
    return None


def prefix_keys(folder: Folder) -> list:
    """:func:`_prefix_key` of every unit, in (row, variate) order. A prefix key (not the 256-value
    head hash) is used because GIFT copies are often truncated versions of the chronos series
    (tourism, M1, NN5 weekly, CIF)."""
    import pyarrow.parquet as pq

    folder.load_structure()
    if folder.kind == "chronos_parquet":
        chunks = (ch for f in folder.files for ch in pq.read_table(f, columns=["target"]).column("target").chunks)
    else:
        chunks = (ch.flatten() if folder.two_d else ch
                  for f in folder.files for ch in _open_arrow(f).column("target").chunks)
    out = []
    for ch in chunks:
        lens = _lengths(ch)
        vals = _np(ch.flatten()).astype(np.float32)
        ends = np.cumsum(lens)
        out.extend(_prefix_key(vals[a:b]) for a, b in zip(ends - lens, ends))
    return out


@dataclass
class Twins:
    family: dict[str, str]           # chronos folder -> GIFT twin folder
    dup: dict[str, np.ndarray]       # twin chronos folder -> mask of units duplicating any GIFT unit
    match: dict[str, dict]           # chronos folder -> {gift folder: n matching units}, n keyed units


def find_twins(folders: list[Folder], exact_max_bytes: int, min_frac: float = 0.5, log=print) -> Twins:
    """A chronos_datasets folder is a copy of a GIFT-Eval-Pretrain folder when >= ``min_frac`` of its
    keyed units share a prefix key with units of that GIFT folder (the folder with most matches is
    the twin). Only folders up to ``exact_max_bytes`` are keyed (large GIFT folders - era5, cmip6,
    buildings_900k, borg, largest - and weatherbench_daily are not compared)."""
    small = [f for f in folders if f.nbytes <= exact_max_bytes]
    gidx: dict[str, set[str]] = {}
    for f in small:
        if f.kind == "gift":
            for k in prefix_keys(f):
                if k:
                    gidx.setdefault(k, set()).add(f.name)
    tw = Twins({}, {}, {})
    for f in small:
        if f.kind == "gift":
            continue
        keys = prefix_keys(f)
        dup = np.array([k is not None and k in gidx for k in keys], bool)
        cnt: dict[str, int] = {}
        for k in keys:
            for g in gidx.get(k, ()) if k else ():
                cnt[g] = cnt.get(g, 0) + 1
        n_keyed = sum(k is not None for k in keys)
        tw.match[f.name] = {"n_keyed": n_keyed, **dict(sorted(cnt.items(), key=lambda x: -x[1]))}
        if cnt:
            g, c = max(sorted(cnt.items()), key=lambda x: x[1])
            if n_keyed and c >= min_frac * n_keyed:
                # only twins are de-duplicated (against any GIFT unit, e.g. CIF 6-step series);
                # sporadic matches of non-twin folders are low-information prefixes, not copies
                tw.family[f.name] = g
                tw.dup[f.name] = dup
                log(f"  twin: {f.name} -> {g} ({c}/{n_keyed} units match; {int(dup.sum())} duplicates dropped)")
    return tw


def build_families(folders: list[Folder], exact_max_bytes: int, log=print,
                   block: "StudyHashes | None" = None, twins: Twins | None = None) -> list[Family]:
    fams: dict[str, list[Folder]] = {}
    tfam = twins.family if twins else {}
    for f in folders:
        fams.setdefault(family_of(tfam.get(f.name, f.name)), []).append(f)
    out = []
    for name in sorted(fams):
        fl = sorted(fams[name], key=lambda f: (f.kind != "gift", f.name))
        fam = Family(name, fl, exact=sum(f.nbytes for f in fl) <= exact_max_bytes)
        for f in fl:
            f.load_structure()
        fam.n_units = sum(f.n_units for f in fl)
        if fam.exact:
            cb = [f.finite_counts(block) for f in fl]
            c = np.concatenate([x[0] for x in cb])
            b = np.concatenate([x[1] for x in cb])
            assert len(c) == fam.n_units, (name, len(c), fam.n_units)
            dup = np.concatenate([twins.dup.get(f.name, np.zeros(f.n_units, bool)) if twins
                                  else np.zeros(f.n_units, bool) for f in fl])
            fam.n_dup = int((dup & (c >= MIN_FINITE) & ~b).sum())
            fam.n_overlap = int(b.sum())
            b = b | dup
            fam.n_allnan = int((c == 0).sum())
            fam.n_short = int(((c > 0) & (c < MIN_FINITE)).sum())
            fam.valid_idx = np.flatnonzero((c >= MIN_FINITE) & ~b)
            fam.n_valid = float(len(fam.valid_idx))
        else:
            fam.n_valid = float(fam.n_units)  # upper bound until sampled; refined after
        log(f"  {name:34s} folders={len(fl):3d} units={fam.n_units:>10,d} "
            f"{'exact' if fam.exact else 'lazy '} valid={int(fam.n_valid):>10,d} "
            f"{fam.nbytes / 1e9:7.2f} GB")
        out.append(fam)
    return out


def allocate(fams: list[Family], total: int = N_DEFAULT) -> None:
    q = water_fill({f.name: int(f.n_valid) for f in fams}, total, rng(KEY_REFCORPUS))
    for f in fams:
        f.quota = q[f.name]


def sample(fams: list[Family], block: "StudyHashes | None" = None) -> None:
    for fam in fams:
        g = rng(f"{KEY_REFCORPUS}|{fam.name}")
        if fam.quota == 0:
            continue
        if fam.exact:
            pick = g.choice(len(fam.valid_idx), size=fam.quota, replace=False)
            fam.sampled = sorted(int(fam.valid_idx[i]) for i in pick)
            continue
        acc, examined, n_allnan, n_short, n_overlap = [], 0, 0, 0, 0
        for u in g.permutation(fam.n_units):
            folder, row, var = fam.locate(int(u))
            v = folder.read_unit(row, var)
            c = int(np.isfinite(v).sum())
            examined += 1
            if c >= MIN_FINITE and block is not None and block.blocks(v):
                n_overlap += 1
            elif c >= MIN_FINITE:
                acc.append(int(u))
                if len(acc) == fam.quota:
                    break
            elif c == 0:
                n_allnan += 1
            else:
                n_short += 1
        if len(acc) < fam.quota:
            raise RuntimeError(f"{fam.name}: only {len(acc)} valid units for quota {fam.quota}")
        fam.sampled, fam.examined = sorted(acc), examined
        fam.n_allnan, fam.n_short, fam.n_overlap = n_allnan, n_short, n_overlap  # among examined units
        fam.n_valid = fam.n_units * len(acc) / examined


def trim(v: np.ndarray) -> tuple[np.ndarray, int]:
    fin = np.flatnonzero(np.isfinite(v))
    return v[fin[0]: fin[-1] + 1].copy(), int(fin[0])


def materialise(fams: list[Family]):
    """Rows for refcorpus.csv / series.parquet and the concatenated values."""
    rows, vals, off = [], [], 0
    for fam in fams:
        w = fam.quota / fam.n_valid if fam.n_valid else 0.0
        for u in fam.sampled:
            folder, row, var = fam.locate(u)
            v = folder.read_unit(row, var)
            v[~np.isfinite(v)] = np.nan
            v, lead = trim(v)
            meta = folder.row_meta(row)
            if "timestamps" in meta:
                ts = meta["timestamps"]
                start = str(np.datetime64(ts[lead], "s")).replace("T", " ") if lead < len(ts) else ""
            else:
                start = _shift_start(meta["start"], meta["freq"], lead)
            sid = f"{folder.name}:{meta['item_id']}" + (f":{var}" if folder.two_d else "")
            rows.append({"source": folder.name, "family": fam.name, "source_kind": folder.source_kind,
                         "row": row, "variate": var, "series_id": sid, "freq": meta["freq"],
                         "length": len(v), "sampling_weight": w, "offset": off, "start": start,
                         "variable": f"v{var}" if folder.two_d else ""})
            vals.append(v.astype(np.float32))
            off += len(v)
    # series_id must be unique within the corpus
    seen: dict[str, int] = {}
    for r in rows:
        seen[r["series_id"]] = seen.get(r["series_id"], 0) + 1
    for r in rows:
        if seen[r["series_id"]] > 1:
            r["series_id"] = f"{r['series_id']}@{r['row']}"
    for i, r in enumerate(rows):
        r["series_idx"] = i
    return rows, (np.concatenate(vals) if vals else np.zeros(0, np.float32))


CSV_COLUMNS = ["series_idx", "source", "family", "source_kind", "row", "variate", "series_id", "freq",
               "length", "sampling_weight"]


def family_table(fams: list[Family]) -> list[dict]:
    return [{"family": f.name, "folders": len(f.folders), "exact": f.exact, "n_units": f.n_units,
             "n_valid": round(f.n_valid, 1), "n_allnan": f.n_allnan, "n_short": f.n_short,
             "n_overlap": f.n_overlap, "n_dup": f.n_dup,
             "folders_list": [fo.name for fo in f.folders],
             "examined": f.examined, "quota": f.quota, "sampled": len(f.sampled),
             "sources": sorted({fo.source_kind for fo in f.folders})} for f in fams]


def write_outputs(rows, values, out_dir: Path, csv_path: Path, code_hash: str, summary: dict) -> dict:
    import pandas as pd

    from tsfm_adapt.contracts.tables import SERIES_COLUMNS, write_manifest

    out_dir = Path(out_dir)
    tmp = out_dir.parent / f".{out_dir.name}.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    np.save(tmp / "values.npy", values.astype(np.float32))
    df = pd.DataFrame(rows)
    s = pd.DataFrame({"series_idx": df["series_idx"].astype("int32"), "series_id": df["series_id"],
                      "entity_id": df["source"], "variable": df["variable"],
                      "offset": df["offset"].astype("int64"), "length": df["length"].astype("int64"),
                      "start": df["start"], "test_sealed": False})
    assert list(s.columns) == list(SERIES_COLUMNS)
    s.to_parquet(tmp / "series.parquet", index=False)
    (tmp / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=str))
    counts = {"n_series": int(len(s)), "n_values": int(len(values)), "n_families": summary["n_families"]}
    write_manifest(tmp, "refcorpus", code_hash=code_hash, keys={"refcorpus": KEY_REFCORPUS}, counts=counts)
    if out_dir.exists():
        old = out_dir.parent / f".{out_dir.name}.old-{os.getpid()}"
        out_dir.rename(old)
        tmp.rename(out_dir)
        shutil.rmtree(old)
    else:
        tmp.rename(out_dir)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df[CSV_COLUMNS].to_csv(csv_path, index=False, float_format="%.10g")
    return counts


# ---- disjointness -------------------------------------------------------------------------------
def head_window(v: np.ndarray, n: int = HASH_N) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v[np.isfinite(v)][:n]


def is_degenerate(w: np.ndarray) -> bool:
    """A head window too uninformative for a hash match to mean "same series": empty, at most two
    distinct values, or >= 95% one value (e.g. leading zeros, sparse 0/1 counts)."""
    if len(w) == 0:
        return True
    _, c = np.unique(w, return_counts=True)
    return len(c) <= 2 or c.max() >= 0.95 * len(w)


def head_hash(v: np.ndarray, n: int = HASH_N) -> tuple[str, bool]:
    """sha256 of the first ``n`` finite values as float32 bytes, and whether that window is degenerate."""
    w = head_window(v, n)
    return hashlib.sha256(w.tobytes()).hexdigest(), is_degenerate(w)


class StudyHashes:
    """Head-window hashes of study series: ``ids[hash] -> labels``; ``first`` holds the first value
    of every non-degenerate window (a cheap pre-filter for the full-corpus scan)."""

    def __init__(self):
        self.ids: dict[str, list[str]] = {}
        self.degenerate: set[str] = set()
        self._first: set[float] = set()
        self.first = np.zeros(0, np.float32)
        self.checked: list[str] = []
        self.skipped: list[str] = []
        self.n = 0

    def add(self, v: np.ndarray, label: str) -> None:
        w = head_window(v)
        h = hashlib.sha256(w.tobytes()).hexdigest()
        self.ids.setdefault(h, []).append(label)
        self.n += 1
        if is_degenerate(w):
            self.degenerate.add(h)
        else:
            self._first.add(float(w[0]))

    def freeze(self) -> "StudyHashes":
        self.first = np.asarray(sorted(self._first), dtype=np.float32)
        return self

    def blocks(self, v: np.ndarray) -> bool:
        h, deg = head_hash(v)
        return (not deg) and h in self.ids

    def update(self, other: "StudyHashes") -> "StudyHashes":
        for h, ids in other.ids.items():
            self.ids.setdefault(h, []).extend(ids)
        self.degenerate |= other.degenerate
        self._first |= other._first
        self.checked += other.checked
        self.skipped += other.skipped
        self.n += other.n
        return self.freeze()


def processed_hashes(processed_root: Path, dataset_ids: list[str]) -> StudyHashes:
    """Hashes of every series of the study datasets already built under ``processed_root/<id>/``."""
    import pandas as pd

    st = StudyHashes()
    for ds in dataset_ids:
        d = Path(processed_root) / ds
        if not (d / "series.parquet").exists() or not (d / "values.npy").exists():
            st.skipped.append(ds)
            continue
        s = pd.read_parquet(d / "series.parquet")
        v = np.load(d / "values.npy", mmap_mode="r")
        for r in s.itertuples():
            st.add(_head_source(v[r.offset: r.offset + r.length]), f"{ds}:{r.series_id}")
        st.checked.append(ds)
    return st.freeze()


def _head_source(v, n: int = 1 << 14) -> np.ndarray:
    """A prefix of ``v`` (numpy or arrow) long enough to hold its first HASH_N finite values."""
    while True:
        part = v[:n] if isinstance(v, np.ndarray) else _np(v.slice(0, n))
        part = np.asarray(part, dtype=np.float32)
        if n >= len(v) or np.isfinite(part).sum() >= HASH_N:
            return part
        n *= 4


def _hf_dirs(root: Path) -> list[Path]:
    return sorted({Path(p).parent for p in glob.glob(str(root / "**" / "*.arrow"), recursive=True)})


def raw_hashes(raw_root: Path, raw_ids: list[str], log=print) -> StudyHashes:
    """Hashes of every series (every variate) in the raw HF-arrow study folders ``raw_root/<id>/``."""
    st = StudyHashes()
    for ds in raw_ids:
        dirs = _hf_dirs(Path(raw_root) / ds) if (Path(raw_root) / ds).exists() else []
        if not dirs:
            st.skipped.append(ds)
            continue
        for d in dirs:
            for f in sorted(glob.glob(str(d / "*.arrow"))):
                t = _open_arrow(f)
                if "target" not in t.schema.names:
                    continue
                col = t.column("target")
                two = _is_2d(col.type)
                ids = _np(t.column("item_id")) if "item_id" in t.schema.names else np.arange(t.num_rows)
                for i in range(t.num_rows):
                    cell = col[i]
                    series = [x.values for x in cell.values] if two else [cell.values]
                    for k, sv in enumerate(series):
                        st.add(_head_source(sv), f"{ds}/{d.name}:{ids[i]}:{k}")
        st.checked.append(ds)
        log(f"  raw {ds}: {len(dirs)} folder(s), cumulative {st.n:,} series hashed")
    return st.freeze()


def refcorpus_hashes(refcorpus_dir: Path) -> dict[str, tuple[str, bool]]:
    import pandas as pd

    d = Path(refcorpus_dir)
    s = pd.read_parquet(d / "series.parquet")
    v = np.load(d / "values.npy", mmap_mode="r")
    return {r.series_id: head_hash(v[r.offset: r.offset + r.length]) for r in s.itertuples()}


def check_overlap(ref: dict[str, tuple[str, bool]], st: StudyHashes, where: str) -> dict:
    """Collisions between refcorpus head hashes and study hashes; raises on a non-degenerate one."""
    hits = {}
    for sid, (h, deg) in ref.items():
        if h in st.ids:
            hits.setdefault(h, ([], deg))[0].append(sid)
    bad = {h[:12]: {"refcorpus": a[:5], "study": st.ids[h][:5]} for h, (a, deg) in hits.items() if not deg}
    res = {"where": where, "n_collisions": len(hits), "n_degenerate_window": len(hits) - len(bad),
           "nonconstant": bad, "checked": st.checked, "skipped": st.skipped, "n_study_series": st.n,
           "degenerate_examples": [(a[0], st.ids[h][0]) for h, (a, deg) in hits.items() if deg][:5]}
    if bad:
        raise AssertionError(f"refcorpus overlaps {where} study series: {bad}")
    return res


def assert_disjoint(refcorpus_dir: Path, processed_root: Path, dataset_ids: list[str],
                    ref_hashes: dict | None = None) -> dict:
    """No refcorpus series shares its first-256-finite-values hash with a series of a built study
    dataset under ``processed_root/<id>/``. Datasets not built yet are skipped and reported
    (``skipped``). Collisions of degenerate windows (see :func:`is_degenerate`) are reported only."""
    ref = ref_hashes or refcorpus_hashes(refcorpus_dir)
    return check_overlap(ref, processed_hashes(processed_root, dataset_ids), "processed")


def assert_disjoint_raw(refcorpus_dir: Path, raw_root: Path, raw_ids: list[str],
                        ref_hashes: dict | None = None, log=print) -> dict:
    """Same check against the raw HF-arrow study folders under ``raw_root/<id>/`` (every variate)."""
    ref = ref_hashes or refcorpus_hashes(refcorpus_dir)
    return check_overlap(ref, raw_hashes(raw_root, raw_ids, log), "raw")


def assert_no_excluded(rows: list[dict]) -> None:
    bad = sorted({r["source"] for r in rows if exclusion_reason(r["source"])} |
                 {r["family"] for r in rows if exclusion_reason(r["family"])})
    if bad:
        raise AssertionError(f"excluded sources present in the refcorpus: {bad}")
