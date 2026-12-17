"""Reference corpus (§7.0): water-filling quotas, exclusions and deterministic sampling (CPU, toy)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from tsfm_adapt.contracts.seeding import rng
from tsfm_adapt.data.build import refcorpus as rc


def test_water_fill_equal_and_saturated():
    q = rc.water_fill({"a": 1000, "b": 1000, "c": 1000, "d": 1000}, 100, rng("t"))
    assert q == {"a": 25, "b": 25, "c": 25, "d": 25}
    # small families give everything, the rest is re-split (cascading)
    q = rc.water_fill({"a": 3, "b": 30, "c": 1000, "d": 1000}, 100, rng("t"))
    assert q["a"] == 3 and q["b"] == 30 and q["c"] + q["d"] == 67 and abs(q["c"] - q["d"]) == 1
    assert sum(q.values()) == 100
    # total larger than everything available
    q = rc.water_fill({"a": 3, "b": 4}, 100, rng("t"))
    assert q == {"a": 3, "b": 4}
    # empty family gets 0, remainders deterministic and never above availability
    n = {"a": 0, "b": 7, "c": 8, "d": 9, "e": 50}
    q1, q2 = rc.water_fill(n, 31, rng("t")), rc.water_fill(n, 31, rng("t"))
    assert q1 == q2 and q1["a"] == 0 and sum(q1.values()) == 31
    assert all(q1[f] <= n[f] for f in n)


def test_exclusions_and_families():
    for name in ["rmisc_SP500", "synth_v0", "chronos_tsmixup_10m", "gift_eval_train_split_ew0", "lcl",
                 "m4_daily", "solar", "electricity_15min", "monash_hospital", "wiki-rolling_nips",
                 "m5", "cdc_fluview_who_nrevss", "monash_kdd_cup_2018", "beijing_air_quality"]:
        assert rc.exclusion_reason(name), name
    for name in ["solar_power", "wind_power", "LOS_LOOP", "traffic_hourly", "weather", "exchange_rate",
                 "era5_1990", "smart", "kdd2022", "monash_traffic"]:
        assert rc.exclusion_reason(name) is None, name
    assert rc.family_of("era5_1990") == "era5" and rc.family_of("bdg-2_fox") == "bdg-2"
    assert rc.family_of("cmip6_1850") == "cmip6" and rc.family_of("weather") == "weather"


def _write_folder(root: Path, name: str, targets, two_d=False):
    d = root / name
    d.mkdir(parents=True)
    typ = pa.list_(pa.list_(pa.float32())) if two_d else pa.list_(pa.float32())
    t = pa.table({"item_id": [f"s{i}" for i in range(len(targets))],
                  "start": pa.array([np.datetime64("2020-01-01T00:00:00", "s")] * len(targets), pa.timestamp("s")),
                  "freq": ["H"] * len(targets), "target": pa.array(targets, typ)})
    with pa.OSFile(str(d / "data-00000-of-00001.arrow"), "wb") as f, pa.ipc.new_stream(f, t.schema) as w:
        w.write_table(t)


def _toy(root: Path):
    g = np.random.default_rng(0)
    _write_folder(root, "fam_a", [g.normal(size=100).tolist() for _ in range(40)])
    _write_folder(root, "fam_b", [[g.normal(size=80).tolist() for _ in range(3)] for _ in range(5)], two_d=True)
    short = [[np.nan] * 3 + g.normal(size=70).tolist() + [np.nan] * 2, [np.nan] * 100, g.normal(size=10).tolist()]
    _write_folder(root, "fam_c", short)
    _write_folder(root, "era5_2000", [g.normal(size=90).tolist() for _ in range(30)])
    _write_folder(root, "era5_2001", [g.normal(size=90).tolist() for _ in range(30)])
    _write_folder(root, "rmisc_skip", [g.normal(size=90).tolist()])


def _run(root: Path, exact_max_bytes: int):
    folders, excluded = rc.discover(root, None, None)
    assert "giftevalpretrain/rmisc_skip" in excluded
    fams = rc.build_families(folders, exact_max_bytes, log=lambda *_: None)
    rc.allocate(fams, 40)
    rc.sample(fams)
    rows, vals = rc.materialise(fams)
    return fams, rows, vals


def test_sampling_deterministic_toy(tmp_path):
    _toy(tmp_path)
    fams, rows, vals = _run(tmp_path, 10**12)
    by = {f.name: f for f in fams}
    assert set(by) == {"era5", "fam_a", "fam_b", "fam_c"}
    assert by["fam_b"].n_units == 15 and by["fam_c"].n_valid == 1
    assert by["fam_c"].n_allnan == 1 and by["fam_c"].n_short == 1
    assert by["fam_c"].quota == 1 and sum(f.quota for f in fams) == 40 == len(rows)
    # trimmed leading/trailing NaN, weights = quota / n_valid
    c = [r for r in rows if r["family"] == "fam_c"][0]
    assert c["length"] == 70 and np.isfinite(vals[c["offset"]: c["offset"] + 70]).all()
    assert all(abs(r["sampling_weight"] - by[r["family"]].quota / by[r["family"]].n_valid) < 1e-12 for r in rows)
    assert len({r["series_id"] for r in rows}) == len(rows)
    _, rows2, vals2 = _run(tmp_path, 10**12)
    assert [r["series_id"] for r in rows] == [r["series_id"] for r in rows2]
    assert np.array_equal(vals, vals2)
    # lazy path (no full scan) is deterministic too and respects quotas
    lazy_above = max(f.nbytes for f in fams if f.name != "era5")  # only era5 is lazy
    fams3, rows3, _ = _run(tmp_path, lazy_above)
    _, rows4, _ = _run(tmp_path, lazy_above)
    assert [f.exact for f in fams3] == [False, True, True, True]
    # a unit whose head window is a study series is never sampled (exact and lazy paths)
    for lazy_above in (10**12, lazy_above):
        folders, _ = rc.discover(tmp_path, None, None)
        fams5 = rc.build_families(folders, lazy_above, log=lambda *_: None)
        rc.allocate(fams5, 40)
        rc.sample(fams5)
        row5, _ = rc.materialise(fams5)
        st = rc.StudyHashes()
        for r in row5[:3]:
            f = next(x for x in folders if x.name == r["source"])
            st.add(f.read_unit(r["row"], r["variate"]), "study")
        st.freeze()
        fams6 = rc.build_families(folders, lazy_above, log=lambda *_: None, block=st)
        rc.allocate(fams6, 40)
        rc.sample(fams6, st)
        row6, _ = rc.materialise(fams6)
        assert not {r["series_id"] for r in row5[:3]} & {r["series_id"] for r in row6}
        assert sum(f.n_overlap for f in fams6) >= 1
    assert [r["series_id"] for r in rows3] == [r["series_id"] for r in rows4]
    assert all(len(f.sampled) == f.quota for f in fams3)


def test_head_hash_and_disjoint(tmp_path):
    import pandas as pd

    v = np.r_[np.nan, np.arange(300, dtype=np.float32)]
    assert rc.head_hash(v)[0] == rc.head_hash(v[1:])[0]
    assert rc.head_hash(np.zeros(300))[1] and not rc.head_hash(v)[1]

    def mk(d: Path, arrays):
        d.mkdir(parents=True)
        off = np.cumsum([0] + [len(a) for a in arrays])[:-1]
        np.save(d / "values.npy", np.concatenate(arrays).astype(np.float32))
        pd.DataFrame({"series_idx": range(len(arrays)), "series_id": [f"x{i}" for i in range(len(arrays))],
                      "offset": off, "length": [len(a) for a in arrays]}).to_parquet(d / "series.parquet")

    a, b = np.arange(300.0), np.arange(300.0) * 2
    mk(tmp_path / "ref", [a, np.zeros(300)])
    mk(tmp_path / "proc" / "ds1", [b, np.zeros(400)])
    r = rc.assert_disjoint(tmp_path / "ref", tmp_path / "proc", ["ds1", "ds2"])
    assert r["skipped"] == ["ds2"] and r["n_degenerate_window"] == 1 and not r["nonconstant"]
    mk(tmp_path / "proc" / "ds3", [a])
    with pytest.raises(AssertionError):
        rc.assert_disjoint(tmp_path / "ref", tmp_path / "proc", ["ds1", "ds3"])


def test_chronos_twin_merged_and_deduplicated(tmp_path):
    g = np.random.default_rng(1)
    base = [g.normal(size=120).astype(np.float32) for _ in range(10)]
    _write_folder(tmp_path / "gift", "tourism_x", [b[:80].tolist() for b in base])  # truncated GIFT copy
    _write_folder(tmp_path / "gift", "other", [g.normal(size=100).tolist() for _ in range(10)])
    # chronos copy: the 10 originals (full length) + 4 new series
    _write_folder(tmp_path / "real", "monash_tourism_x", [b.tolist() for b in base] +
                  [g.normal(size=100).tolist() for _ in range(4)])
    folders, _ = rc.discover(tmp_path / "gift", None, tmp_path / "real")
    tw = rc.find_twins(folders, 10**12, log=lambda *_: None)
    assert tw.family == {"monash_tourism_x": "tourism_x"}
    assert tw.dup["monash_tourism_x"].sum() == 10
    fams = rc.build_families(folders, 10**12, log=lambda *_: None, twins=tw)
    by = {f.name: f for f in fams}
    assert set(by) == {"other", "tourism_x"}
    assert by["tourism_x"].n_valid == 14 and by["tourism_x"].n_dup == 10
    rc.allocate(fams, 24)
    rc.sample(fams)
    rows, _ = rc.materialise(fams)
    ch = [r for r in rows if r["source"] == "monash_tourism_x"]
    assert len(ch) == 4 and all(r["row"] >= 10 for r in ch)
