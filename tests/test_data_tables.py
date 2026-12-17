"""CPU tests for the frozen-table builder (src/tsfm_adapt/data/build/tables.py) and the write/load round trip."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tsfm_adapt.data.build import tables
from tsfm_adapt.data.build.records import SeriesRec


def _recs(n_ent=30, per_ent=2, L=400, lead_nan=0, seed=0):
    g = np.random.default_rng(seed)
    out = []
    for e in range(n_ent):
        for v in range(per_ent):
            x = g.normal(size=L + e).astype(np.float32)
            x[:lead_nan] = np.nan
            out.append(SeriesRec(f"e{e:02d}/v{v}", f"e{e:02d}", x, variable=f"v{v}"))
    return out


def _fz(recs, H=10, role="development", single=False, d="toy"):
    prep = tables.prepare(recs, H)
    return prep, tables.compute(d, prep, H, role, single)


def test_splits_and_w():
    prep, fz = _fz(_recs())
    L = fz.series.length.to_numpy()
    assert fz.w == min(max(1, int(np.ceil(0.1 * L.min() / 10))), 20)
    assert (fz.splits.test_end - fz.splits.test_start == fz.w * 10).all()
    assert (fz.splits.test_start - fz.splits.val_start == fz.w * 10).all()
    assert fz.series.series_id.is_monotonic_increasing
    _, fz1 = _fz(_recs(), single=True)
    assert fz1.w == 1


def test_pool_windows_valid_and_ids():
    prep, fz = _fz(_recs(lead_nan=25))
    seg = fz.pool_segments
    assert (seg.first_id.to_numpy() == np.concatenate([[0], np.cumsum(seg.n)[:-1]])).all()
    vs = fz.splits.val_start.to_numpy()
    for r in seg.itertuples():
        t_last = r.t0 + r.n - 1
        assert t_last + 10 <= vs[r.series_idx]
        assert r.t0 >= 25 + 10  # >= min(C,H) observed context after the leading NaN
    assert fz.C == 512  # toy series are short


def test_unseen_removed_from_pool_val_and_eligibility():
    recs = [SeriesRec(f"s{i:03d}", f"e{i:03d}", np.random.default_rng(i).normal(size=1000).astype(np.float32))
            for i in range(40)]
    prep, fz = _fz(recs)
    # pool after removal 32 * (~780) < 32768 -> not eligible, nothing removed
    assert not fz.counts["unseen_eligible"] and not fz.entities.unseen.any()
    recs = [SeriesRec(f"s{i:03d}", f"e{i:03d}", np.random.default_rng(i).normal(size=3000).astype(np.float32))
            for i in range(40)]
    prep, fz = _fz(recs)
    assert fz.counts["unseen_eligible"] and fz.entities.unseen.sum() == 8
    un = set(fz.entities.entity_id[fz.entities.unseen])
    ent = fz.series.entity_id.to_numpy()
    assert not np.isin(ent[fz.pool_segments.series_idx], list(un)).any()
    assert not np.isin(ent[fz.val.series_idx], list(un)).any()
    assert set(fz.test.entity_id[fz.test.group == "unseen"]) == un
    # holdout: never an unseen split
    _, fh = _fz(recs, role="holdout")
    assert not fh.entities.unseen.any()


def test_draws_deterministic_distinct_and_budgets():
    prep, fz = _fz(_recs())
    _, fz2 = _fz(_recs())
    n_pool = fz.counts["n_pool_windows"]
    for k in range(5):
        assert np.array_equal(fz.draws[k], fz2.draws[k])
        assert len(fz.draws[k]) == min(32768, n_pool) and len(np.unique(fz.draws[k])) == len(fz.draws[k])
    assert len({fz.draws[k].tobytes() for k in range(5)}) == 5
    assert tables.budgets_run(100, "development") == [64, 512]
    assert tables.budgets_run(4000, "development") == [64, 512, 4096]
    assert tables.budgets_run(10**6, "development") == [64, 512, 4096, 32768]
    assert tables.budgets_run(100, "holdout") == [4096]


def test_testsub_cap_proportional(monkeypatch):
    monkeypatch.setattr(tables, "TESTSUB_CAP", 300)
    recs = [SeriesRec(f"s{i:03d}", f"e{i // 2:03d}", np.random.default_rng(i).normal(size=3000).astype(np.float32))
            for i in range(80)]
    prep, fz = _fz(recs)
    t = fz.test
    assert t.in_testsub.sum() <= 300 and t.in_testsub.sum() > 200
    # whole entities only
    per = t.groupby("entity_id").in_testsub.agg(["min", "max"])
    assert (per["min"] == per["max"]).all()
    # groups in proportion (within one entity's windows)
    share_u = (t.group == "unseen").mean()
    s = t[t.in_testsub]
    assert abs((s.group == "unseen").mean() - share_u) < 0.1


def test_halves_balanced_and_valsub():
    prep, fz = _fz(_recs(n_ent=30))
    h = fz.entities.half
    assert set(h) == {0, 1} and abs((h == 0).sum() - (h == 1).sum()) <= 3
    assert fz.val.in_valsub.sum() == min(512, len(fz.val))
    # single entity -> window parity
    recs = [SeriesRec(f"v{j}", "one", np.random.default_rng(j).normal(size=2000).astype(np.float32)) for j in range(3)]
    _, f1 = _fz(recs)
    assert f1.counts["halves"] == "window_parity" and set(f1.test.half) == {0, 1}


def test_prepare_trims_and_drops():
    x = np.arange(100, dtype=np.float32)
    recs = [SeriesRec("a", "a", np.concatenate([x, [np.nan] * 5])), SeriesRec("b", "b", np.full(50, np.nan)),
            SeriesRec("c", "c", x[:20]), SeriesRec("d", "d", x.copy())]
    p = tables.prepare(recs, 10)
    assert [r.series_id for r in p.recs] == ["a"] and len(p.recs[0].values) == 100
    assert p.dropped == {"all_nan": 1, "shorter_than_3H": 1, "duplicate_series": 1} and p.trimmed_trailing == 1


def test_write_and_load_roundtrip(tmp_path, monkeypatch):
    from tsfm_adapt.contracts.tables import DATASETS_COLUMNS, FrozenDataset
    from tsfm_adapt.data.build import write

    recs = [SeriesRec(f"s{i:03d}", f"e{i:03d}", np.random.default_rng(i).normal(size=3000).astype(np.float32))
            for i in range(40)]
    prep, fz = _fz(recs, d="toy")
    truth = {r.series_id: r.values.copy() for r in prep.recs}
    pman, fman, sealed = write.write_dataset(tmp_path, fz, prep.recs, "development", {}, "testhash")
    assert len(sealed) == fz.series.test_sealed.sum() == 8 * 1
    row = {c: 0 for c in DATASETS_COLUMNS}
    b_eff = {f"b_eff_{b}": min(b, fz.counts["n_pool_windows"]) for b in (64, 512, 4096, 32768)}
    row.update(dataset_id="toy", role="development", H=10, C=fz.C, budgets_run="64;512;4096;32768", **b_eff)
    csv = tmp_path / "datasets.csv"
    pd.DataFrame([row]).to_csv(csv, index=False)
    fd = FrozenDataset.open("toy", nas_root=tmp_path, datasets_csv=csv, verify=True)
    assert fd.n_pool == fz.counts["n_pool_windows"]
    ids = fd.train_ids(0, 512)
    s, t = fd.pool_windows(ids)
    for si, ti in zip(s[:20], t[:20]):
        sid = fd.series.series_id.iat[si]
        assert np.array_equal(fd.target(si, ti), truth[sid][ti: ti + 10])
    # sealed test regions are NaN, others intact
    for i, r in fd.series.iterrows():
        v = fd.series_values(i)
        ts = int(fd.splits.test_start.iat[i])
        assert np.isnan(v[ts:]).all() == bool(r.test_sealed)
        assert np.array_equal(v[:ts], truth[r.series_id][:ts], equal_nan=True)
