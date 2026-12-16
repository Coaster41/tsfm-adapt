"""Build the pilot datasets (D) under $TSFM_DATA (configs/cluster/<cluster>.env).

    nar_pos   positive control: seasonal nonlinear AR (tsfm_adapt.data.synthetic), seed 0;
              also writes the Monte-Carlo oracle's test metrics (noise floor) into the meta.
    dysts     OOD: chaotic ODE systems from `dysts`, each state component a univariate series.
    ecg       OOD real: MIT-BIH arrhythmia (PhysioNet), lead 0, 360 -> 60 Hz, 5-min series.

Usage: CUDA_VISIBLE_DEVICES="" python scripts/make_pilot_data.py [nar_pos dysts ecg] [--workers 16]
Data are not committed; this script plus its fixed seeds reproduce them.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tsfm_adapt.data.custom import DATA_ROOT, ArrayDataset, save_dataset
from tsfm_adapt.data.synthetic import NonlinearAR
from tsfm_adapt.data.windows import SplitSpec, eval_windows, train_pool_size
from tsfm_adapt.metrics import evaluate
from tsfm_adapt.settings import get_settings

LEVELS = [round(0.1 * i, 1) for i in range(1, 10)]
CONTEXT = 512

# ------------------------------------------------------------------ positive control

NAR = dict(k=24, hidden=32, gain=2.5, c=1.5, sigma=0.3, period=24, seed=0)
NAR_SERIES, NAR_LEN, NAR_H = 64, 4000, 48


def make_nar(workers: int) -> dict:
    gen = NonlinearAR(**NAR)
    series, params = gen.series(NAR_SERIES, NAR_LEN, seed=1)
    meta = {"freq": "H", "domain": "synthetic", "prediction_length": {"short": NAR_H}, "seasonality": 24,
            "flowstate_scale_factor": 1.0, "generator": {"NonlinearAR": NAR, "series_seed": 1,
                                                         "n_series": NAR_SERIES, "length": NAR_LEN}}
    save_dataset("nar_pos", series, meta)
    ds = ArrayDataset("custom:nar_pos", "short")
    spec = SplitSpec.for_dataset(ds, CONTEXT)
    test = eval_windows(ds.series, spec, "test", 1000, seed=0)
    ys, qs, hist = [], [], []
    for i in range(len(test)):
        s, e = int(test.series_idx[i]), int(test.ends[i])
        t0 = e - NAR_H
        q = gen.oracle_quantiles(params[s]["u"][:t0], t0, params[s], NAR_H, LEVELS, n_paths=2000, seed=i)
        ys.append(ds.series[s][t0:e]); qs.append(q); hist.append(test.history(i))
    oracle = evaluate(np.array(ys), np.array(qs), LEVELS, hist, ds.seasonality)
    meta["oracle_test"] = {k: float(v) for k, v in oracle.items()}
    meta["oracle_note"] = "Monte-Carlo (2000 paths) quantiles of the true process: the noise floor."
    save_dataset("nar_pos", series, meta)
    return meta


# ------------------------------------------------------------------ dysts

DYSTS_SYSTEMS = ["Lorenz", "Rossler", "Thomas", "Halvorsen", "Chen", "LorenzStenflo", "HindmarshRose", "SprottB"]
DYSTS_ICS, DYSTS_LEN, DYSTS_PPP, DYSTS_H = 4, 3000, 24, 48


def _dysts_traj(args):
    name, ic = args
    import dysts.flows as flows

    m = getattr(flows, name)()
    rng = np.random.default_rng(1000 + ic)
    # perturbed default initial condition, then a long transient is dropped
    m.ic = np.asarray(m.ic, float) * (1 + 0.1 * rng.normal(size=len(m.ic)))
    x = m.make_trajectory(DYSTS_LEN + 600, pts_per_period=DYSTS_PPP, resample=True, random_seed=ic)
    return name, ic, None if x is None else np.asarray(x)[600:]


def make_dysts(workers: int) -> dict:
    jobs = [(n, ic) for n in DYSTS_SYSTEMS for ic in range(DYSTS_ICS)]
    with ProcessPoolExecutor(workers) as ex:
        trajs = list(ex.map(_dysts_traj, jobs))
    series, info = [], []
    for name, ic, x in trajs:
        if x is None or not np.isfinite(x).all():
            info.append({"system": name, "ic": ic, "status": "failed"}); continue
        for d in range(x.shape[1]):
            s = x[:, d]
            if s.std() < 1e-6:
                continue
            series.append(s.astype(np.float32)); info.append({"system": name, "ic": ic, "dim": d})
    meta = {"freq": "H", "domain": "synthetic-chaotic", "prediction_length": {"short": DYSTS_H}, "seasonality": 1,
            "flowstate_scale_factor": 1.0, "generator": {"dysts_systems": DYSTS_SYSTEMS, "ics": DYSTS_ICS,
                                                         "length": DYSTS_LEN, "pts_per_period": DYSTS_PPP,
                                                         "transient_dropped": 600},
            "series_info": info}
    save_dataset("dysts", series, meta)
    return meta


# ------------------------------------------------------------------ ECG

ECG_RAW = get_settings().mitbih_raw
ECG_FS_IN, ECG_FS, ECG_SERIES_S, ECG_H = 360, 60, 300, 60


def _ecg_record(rec: str):
    import wfdb
    from scipy.signal import decimate

    r = wfdb.rdrecord(str(ECG_RAW / rec), channels=[0])
    x = decimate(r.p_signal[:, 0].astype(np.float64), ECG_FS_IN // ECG_FS, ftype="fir", zero_phase=True)
    n = ECG_SERIES_S * ECG_FS
    return rec, r.sig_name[0], [x[i * n:(i + 1) * n].astype(np.float32) for i in range(len(x) // n)]


def make_ecg(workers: int) -> dict:
    recs = sorted(p.stem for p in ECG_RAW.glob("*.hea"))
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_ecg_record, recs))
    series, info = [], []
    for rec, lead, chunks in out:
        for j, c in enumerate(chunks):
            series.append(c); info.append({"record": rec, "lead": lead, "chunk": j})
    meta = {"freq": "S", "domain": "healthcare", "prediction_length": {"short": ECG_H}, "seasonality": 1,
            "flowstate_scale_factor": 24 / ECG_FS,
            "source": "PhysioNet MIT-BIH Arrhythmia Database v1.0.0 (ODC-By 1.0), 48 records, channel 0",
            "preprocessing": f"FIR decimation {ECG_FS_IN}->{ECG_FS} Hz, split into {ECG_SERIES_S}s series",
            "series_info": info}
    save_dataset("ecg", series, meta)
    return meta


def summary(key: str) -> dict:
    ds = ArrayDataset(f"custom:{key}", "short")
    spec = SplitSpec.for_dataset(ds, CONTEXT)
    pool = int(train_pool_size(ds.series, spec).sum())
    return {"dataset": key, "n_series": len(ds.series), "lengths": [int(min(map(len, ds.series))), int(max(map(len, ds.series)))],
            "H": ds.prediction_length, "test_windows_per_series": ds.test_windows, "train_pool": pool}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["nar_pos", "dysts", "ecg"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    makers = {"nar_pos": make_nar, "dysts": make_dysts, "ecg": make_ecg}
    for w in args.which:
        t0 = time.time()
        makers[w](args.workers)
        print(json.dumps({**summary(w), "seconds": round(time.time() - t0, 1)}), flush=True)
    print("written to", DATA_ROOT)
