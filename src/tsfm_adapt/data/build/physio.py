"""Source readers for the physiological / process datasets: MIT-BIH, Sleep-EDF (SC), PPG-DaLiA, TEP.

Each ``read_<id>(raw_dir, **kw) -> list[SeriesRec]`` does source-specific work only (parsing, channel
choice, resampling to 60 Hz, chunking into 300 s series, seeded chunk subsampling). Splits, trimming
and everything frozen happen downstream.

Also contains a minimal, dependency-free EDF/EDF+ reader (header, int16 data records,
digital->physical scaling, EDF+ TAL annotations), since no EDF library is installed.
"""

from __future__ import annotations

import datetime as dt
import pickle
import re
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tsfm_adapt.contracts.seeding import rng
from tsfm_adapt.data.build.records import SeriesRec

FS = 60                   # target sampling rate of all physio series (Hz)
CHUNK_S = 300             # series length in seconds
CHUNK = FS * CHUNK_S      # 18,000 points
MAX_CHUNKS = 48           # per recording (Sleep-EDF, PPG-DaLiA)


# ================================================================================================
# minimal EDF / EDF+ reader
# ================================================================================================
@dataclass
class EdfSignal:
    label: str
    dim: str
    pmin: float
    pmax: float
    dmin: int
    dmax: int
    n_per_rec: int
    fs: float


@dataclass
class EdfHeader:
    start: dt.datetime
    header_bytes: int
    reserved: str          # 'EDF+C' / 'EDF+D' for EDF+, blank for plain EDF
    n_records: int
    rec_dur: float
    signals: list[EdfSignal]

    @property
    def rec_len(self) -> int:  # int16 samples per data record (all signals)
        return sum(s.n_per_rec for s in self.signals)

    def index(self, label: str) -> int:
        for i, s in enumerate(self.signals):
            if s.label == label:
                return i
        raise KeyError(f"signal {label!r} not in {[s.label for s in self.signals]}")


def _edf_date(date: str, time: str) -> dt.datetime:
    d, m, y = (int(t) for t in date.strip().split("."))
    hh, mm, ss = (int(t) for t in time.strip().split("."))
    y += 1900 if y >= 85 else 2000  # EDF spec clipping date
    return dt.datetime(y, m, d, hh, mm, ss)


def read_edf_header(path: Path) -> EdfHeader:
    with open(path, "rb") as f:
        h = f.read(256).decode("latin-1")
        ns = int(h[252:256])
        b = f.read(256 * ns).decode("latin-1")
    size = Path(path).stat().st_size

    def field(off: int, width: int) -> list[str]:
        base = off * ns
        return [b[base + i * width: base + (i + 1) * width].strip() for i in range(ns)]

    labels, dims = field(0, 16), field(16 + 80, 8)
    pmin, pmax = field(16 + 80 + 8, 8), field(16 + 80 + 16, 8)
    dmin, dmax = field(16 + 80 + 24, 8), field(16 + 80 + 32, 8)
    nper = field(16 + 80 + 40 + 80, 8)
    header_bytes = int(h[184:192])
    rec_dur = float(h[244:252])
    sigs = [EdfSignal(labels[i], dims[i], float(pmin[i]), float(pmax[i]), int(dmin[i]), int(dmax[i]),
                      int(nper[i]), int(nper[i]) / rec_dur if rec_dur > 0 else 0.0) for i in range(ns)]
    rec_len = sum(s.n_per_rec for s in sigs)
    n_rec = int(h[236:244])
    n_fit = (size - header_bytes) // (2 * rec_len)
    if n_rec < 0 or n_rec > n_fit:  # -1 = unknown during recording; truncated file
        n_rec = n_fit
    return EdfHeader(_edf_date(h[168:176], h[176:184]), header_bytes, h[192:236].strip(), n_rec, rec_dur, sigs)


def _edf_raw(path: Path, hdr: EdfHeader) -> np.ndarray:
    """(n_records, rec_len) little-endian int16 view of the data area."""
    return np.memmap(path, dtype="<i2", mode="r", offset=hdr.header_bytes,
                     shape=(hdr.n_records, hdr.rec_len))


def read_edf_signal(path: Path, label: str, hdr: EdfHeader | None = None) -> tuple[np.ndarray, float]:
    """Physical values (float64) of one ordinary signal and its sampling rate."""
    hdr = hdr or read_edf_header(path)
    i = hdr.index(label)
    s = hdr.signals[i]
    off = sum(t.n_per_rec for t in hdr.signals[:i])
    d = np.asarray(_edf_raw(path, hdr)[:, off:off + s.n_per_rec], dtype=np.float64).reshape(-1)
    gain = (s.pmax - s.pmin) / (s.dmax - s.dmin)
    return (d - s.dmin) * gain + s.pmin, s.fs


_TAL = re.compile(r"([+-]\d+(?:\.\d*)?)(?:\x15(\d+(?:\.\d*)?))?\x14(.*?)\x14\x00", re.S)


def read_edf_annotations(path: Path, hdr: EdfHeader | None = None) -> list[tuple[float, float, str]]:
    """EDF+ annotations as (onset_s, duration_s, text), onset relative to the file start.

    Time-keeping TALs (no annotation text) are dropped; a TAL with several texts yields several rows.
    """
    hdr = hdr or read_edf_header(path)
    raw = _edf_raw(path, hdr)
    out = []
    off = 0
    for s in hdr.signals:
        if s.label == "EDF Annotations":
            blob = np.ascontiguousarray(raw[:, off:off + s.n_per_rec]).tobytes()
            for m in _TAL.finditer(blob.decode("latin-1")):
                onset, dur = float(m.group(1)), float(m.group(2) or 0.0)
                for txt in m.group(3).split("\x14"):
                    if txt:
                        out.append((onset, dur, txt))
        off += s.n_per_rec
    return sorted(out, key=lambda t: t[0])


# ================================================================================================
# shared helpers
# ================================================================================================
def pick_chunks(n: int, key: str, cap: int = MAX_CHUNKS) -> np.ndarray:
    """Indices of the chunks kept: all if n <= cap, else ``cap`` drawn without replacement with
    ``rng(key)``, returned in time order."""
    if n <= cap:
        return np.arange(n)
    return np.sort(rng(key).choice(n, size=cap, replace=False))


def _std_summary(recs: list[SeriesRec]) -> str:  # convenience for build logs
    s = np.array([np.nanstd(r.values) for r in recs])
    return f"std min/med/max {s.min():.4g}/{np.median(s):.4g}/{s.max():.4g}"


def _map(fn, items, workers: int):
    if workers <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


# ================================================================================================
# MIT-BIH Arrhythmia (WFDB, 360 Hz) -> MLII at 60 Hz, consecutive 300 s chunks
# ================================================================================================
MITBIH_LEAD = "MLII"
MITBIH_SAME_SUBJECT = {"201": "s201_202", "202": "s201_202"}  # 202 is from the same tape/patient as 201


def _mitbih_one(args) -> tuple[str, list[SeriesRec] | None]:
    import wfdb
    from scipy.signal import decimate

    raw_dir, rec = args
    h = wfdb.rdheader(str(Path(raw_dir) / rec))
    if MITBIH_LEAD not in h.sig_name:
        return rec, None
    ch = h.sig_name.index(MITBIH_LEAD)
    r = wfdb.rdrecord(str(Path(raw_dir) / rec), channels=[ch])
    assert r.fs == 360 and r.sig_name == [MITBIH_LEAD], (rec, r.fs, r.sig_name)
    x = decimate(r.p_signal[:, 0].astype(np.float64), 6, ftype="fir", zero_phase=True)  # as the pilot
    ent = MITBIH_SAME_SUBJECT.get(rec, rec)
    out = [SeriesRec(f"{rec}/c{k:03d}", ent, x[k * CHUNK:(k + 1) * CHUNK], MITBIH_LEAD, "",
                     {"record": rec, "chunk": k, "channel_index": ch})
           for k in range(len(x) // CHUNK)]
    return rec, out


def read_mitbih(raw_dir: Path, workers: int = 8, skipped: list | None = None, **kw) -> list[SeriesRec]:
    """All records with an MLII lead; records lacking MLII are skipped (appended to ``skipped``)."""
    raw_dir = Path(raw_dir)
    recs = sorted(p.stem for p in raw_dir.glob("*.hea"))
    out: list[SeriesRec] = []
    for rec, rs in _map(_mitbih_one, [(str(raw_dir), r) for r in recs], workers):
        if rs is None:
            if skipped is not None:
                skipped.append((rec, f"no {MITBIH_LEAD} lead"))
            continue
        out += rs
    return out


# ================================================================================================
# Sleep-EDF Expanded, Sleep Cassette: EEG Fpz-Cz 100 -> 60 Hz, 300 s chunks in the sleep period
# ================================================================================================
SLEEP_CH = "EEG Fpz-Cz"
SLEEP_STAGES = {f"Sleep stage {s}" for s in ("1", "2", "3", "4", "R")}
SLEEP_ODD = {"Movement time", "Sleep stage ?"}
SLEEP_WAKE = "Sleep stage W"
MAX_WAKE_S = 3600.0  # a wake run longer than this splits sleep bouts (main-night rule)


def main_sleep_bout(ann: list[tuple[float, float, str]], max_wake_s: float = MAX_WAKE_S
                    ) -> tuple[float, float] | None:
    """Longest sleep bout (onset, end) in seconds. Bouts run from a sleep-stage (1-4, R) epoch to the
    last one before a contiguous W run longer than ``max_wake_s``; ties -> earliest. None if no sleep."""
    st = sorted((o, o + d) for o, d, t in ann if t in SLEEP_STAGES)
    if not st:
        return None
    runs: list[list[float]] = []  # contiguous W runs
    for o, d, t in sorted(a for a in ann if a[2] == SLEEP_WAKE):
        if runs and o <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], o + d)
        else:
            runs.append([o, o + d])
    bouts = [[st[0][0], st[0][1]]]
    for o, e in st[1:]:
        g0, g1 = bouts[-1][1], o
        if any(min(b, g1) - max(a, g0) > max_wake_s for a, b in runs):
            bouts.append([o, e])
        else:
            bouts[-1][1] = max(bouts[-1][1], e)
    best = max(bouts, key=lambda b: (b[1] - b[0], -b[0]))
    return best[0], best[1]


def _sleep_one(args) -> tuple[str, list[SeriesRec] | str]:
    from scipy.signal import resample_poly

    psg, hyp = Path(args[0]), Path(args[1])
    rec = psg.name[:6]
    hdr = read_edf_header(psg)
    x, fs = read_edf_signal(psg, SLEEP_CH, hdr)
    if fs != 100:
        return rec, f"{SLEEP_CH} at {fs} Hz"
    x = resample_poly(x, 3, 5)
    hh = read_edf_header(hyp)
    shift = (hh.start - hdr.start).total_seconds()  # hypnogram onsets -> PSG time
    ann = [(o + shift, d, t) for o, d, t in read_edf_annotations(hyp, hh)]
    st = [(o, o + d) for o, d, t in ann if t in SLEEP_STAGES]
    bout = main_sleep_bout(ann)
    if bout is None:
        return rec, "no sleep-stage annotation"
    t0, t1 = bout
    f0, f1 = min(a for a, _ in st), max(b for _, b in st)  # literal first-to-last rule, for the log
    o = int(round(t0 * FS))
    end = min(int(round(t1 * FS)), len(x))
    n = max(0, (end - o) // CHUNK)
    keep = pick_chunks(n, f"sleep_edf|chunks|{rec}")
    odd = [(a, a + d) for a, d, t in ann if t in SLEEP_ODD]
    out = []
    for k in keep:
        a = o + k * CHUNK
        ca, cb = a / FS, (a + CHUNK) / FS
        n_odd = sum(1 for p, q in odd if p < cb and q > ca)
        start = (hdr.start + dt.timedelta(seconds=a / FS)).isoformat()
        out.append(SeriesRec(f"{rec}/c{k:03d}", f"s{rec[3:5]}", x[a:a + CHUNK], SLEEP_CH, start,
                             {"record": rec, "chunk": int(k), "n_chunks_sleep": n, "psg": psg.name,
                              "hypnogram": hyp.name, "sleep_onset_s": t0, "sleep_end_s": t1,
                              "first_to_last_s": (f0, f1), "first_to_last_differs": (f0, f1) != (t0, t1),
                              "odd_epochs": n_odd}))
    return rec, out


def read_sleep_edf(raw_dir: Path, hyp_dir: Path | None = None, workers: int = 8,
                   skipped: list | None = None, **kw) -> list[SeriesRec]:
    """Sleep-Cassette records only. ``hyp_dir`` defaults to the sibling ``sleep_edf_hypnograms``."""
    raw_dir = Path(raw_dir)
    hyp_dir = Path(hyp_dir) if hyp_dir else raw_dir.parent / "sleep_edf_hypnograms"
    hyps = {p.name[:6]: p for p in (hyp_dir / "sleep-cassette").glob("SC*-Hypnogram.edf")}
    jobs = []
    for psg in sorted((raw_dir / "sleep-cassette").glob("SC*-PSG.edf")):
        h = hyps.get(psg.name[:6])
        if h is None:
            if skipped is not None:
                skipped.append((psg.name[:6], "no hypnogram"))
            continue
        jobs.append((str(psg), str(h)))
    out: list[SeriesRec] = []
    for rec, rs in _map(_sleep_one, jobs, workers):
        if isinstance(rs, str):
            if skipped is not None:
                skipped.append((rec, rs))
            continue
        out += rs
    return out


# ================================================================================================
# PPG-DaLiA: wrist BVP 64 -> 60 Hz, 300 s chunks over the whole recording (nested zips, streamed)
# ================================================================================================
PPG_SUBJECTS = [f"S{k}" for k in range(1, 16)]


def _ppg_one(args) -> tuple[str, list[SeriesRec]]:
    from scipy.signal import resample_poly

    zpath, subj = args
    with zipfile.ZipFile(zpath) as z, z.open("data.zip") as inner, zipfile.ZipFile(inner) as zz, \
            zz.open(f"PPG_FieldStudy/{subj}/{subj}.pkl") as f:
        d = pickle.load(f, encoding="latin1")  # noqa: S301  (trusted source archive, sha256 in SOURCE.json)
    assert d["subject"] == subj, (d["subject"], subj)
    x = np.asarray(d["signal"]["wrist"]["BVP"], dtype=np.float64).reshape(-1)
    del d
    x = resample_poly(x, 15, 16)
    n = len(x) // CHUNK
    keep = pick_chunks(n, f"ppg_dalia|chunks|{subj}")
    return subj, [SeriesRec(f"{subj}/c{int(j):03d}", subj, x[j * CHUNK:(j + 1) * CHUNK], "BVP", "",
                            {"subject": subj, "chunk": int(j), "n_chunks": n}) for j in keep]


def read_ppg_dalia(raw_dir: Path, workers: int = 8, **kw) -> list[SeriesRec]:
    zpath = str(Path(raw_dir) / "ppg+dalia.zip")
    out: list[SeriesRec] = []
    for _, rs in _map(_ppg_one, [(zpath, s) for s in PPG_SUBJECTS], workers):
        out += rs
    return out


# ================================================================================================
# Tennessee Eastman (Rieth et al. 2017, Dataverse): fault-free runs, 52 variables each, 3 min step
# ================================================================================================
TEP_FILES = {"train": "TEP_FaultFree_Training.RData", "test": "TEP_FaultFree_Testing.RData"}
_R_DUMP = r"""
a <- commandArgs(trailingOnly = TRUE)
e <- new.env(); n <- load(a[1], envir = e); x <- get(n[1], envir = e)
m <- as.matrix(x); storage.mode(m) <- "double"
writeLines(c(as.character(nrow(m)), colnames(m)), a[3])
writeBin(as.vector(m), a[2], size = 8, endian = "little")
"""


def _rdata_table(path: Path, rscript: str, tmp: Path) -> tuple[list[str], np.ndarray]:
    """First object of an .RData file (a data.frame) as (column names, float64 array [rows, cols])."""
    (tmp / "dump.R").write_text(_R_DUMP)
    subprocess.run([rscript, str(tmp / "dump.R"), str(path), str(tmp / "m.bin"), str(tmp / "m.txt")],
                   check=True, capture_output=True)
    lines = (tmp / "m.txt").read_text().splitlines()
    nrow, cols = int(lines[0]), lines[1:]
    m = np.fromfile(tmp / "m.bin", dtype="<f8").reshape(len(cols), nrow).T  # R is column-major
    return cols, m


def read_tennessee_eastman(raw_dir: Path, rscript: str | None = None, tmp_dir: Path | None = None,
                           **kw) -> list[SeriesRec]:
    """One series per (run, variable). ``tmp_dir``: where the R dump goes (default: next to raw_dir)."""
    raw_dir = Path(raw_dir)
    rscript = rscript or shutil.which("Rscript")
    if not rscript:
        raise RuntimeError("Rscript not found; pass rscript=")
    tmp = Path(tempfile.mkdtemp(prefix=".tmp-tep-", dir=tmp_dir or raw_dir.parent))
    out: list[SeriesRec] = []
    try:
        for part, fname in TEP_FILES.items():
            cols, m = _rdata_table(raw_dir / fname, rscript, tmp)
            c = {k: i for i, k in enumerate(cols)}
            m = m[m[:, c["faultNumber"]] == 0]
            vars_ = [k for k in cols if k.startswith(("xmeas_", "xmv_"))]
            assert len(vars_) == 52, vars_
            runs = m[:, c["simulationRun"]].astype(int)
            for r in np.unique(runs):
                sub = m[runs == r]
                sub = sub[np.argsort(sub[:, c["sample"]], kind="stable")]
                ent = f"{part}_r{r:03d}"
                for v in vars_:
                    out.append(SeriesRec(f"{ent}/{v}", ent, sub[:, c[v]], v, "",
                                         {"file": fname, "run": int(r), "n_samples": len(sub)}))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out
