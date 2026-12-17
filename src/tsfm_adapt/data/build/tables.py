"""Frozen-table computation (spec §3, M3, M5; docs/CONTRACTS.md §2). Pure numpy/pandas, no I/O.

Rules implemented (deviations from the literal spec are marked [D] and listed in docs/DATA_REPORT.md):
- Series prep: trailing NaN trimmed [D]; all-NaN series, series shorter than 3·H and exact duplicates of an earlier
  non-constant series dropped [D]; series ordered
  by series_id (§1.2 "order by (series_id, target_start)"), series_idx = rank.
- w = min(max(1, ceil(0.1·min_len/H)), 20) over the kept series (M4: 1). test = last w·H, val = previous w·H,
  pool = before val, starting at the first observed value.
- Training window t (target values[t:t+H]): t+H <= val_start, >= min(C,H) observed points among the C before t,
  and >= 1 observed target point [D: all-NaN targets carry no loss and are excluded].
- C = 2048 if >= 4096 such windows (target in pool, >= 1 observed target) have >= 2048 observed context points,
  else 512; on the full pool before unseen removal.
- Validation / test windows: non-overlapping tiles of their regions; kept if >= 1 observed target and >= 1
  observed context point [D].
- Unseen (§3.6, development only [D]): >= 25 entities; ceil(0.2 n) entities by key {d}|unseen; eligible only if
  the pool after removal >= 32768, otherwise nothing is removed.
- Draws: default_rng(seed_from_key({d}|budget|{k})).choice(n_pool, min(32768, n_pool), replace=False), k = 0..4.
- valsub <= 512, sigval <= 4096 (keys {d}|valsub, {d}|sigval), unseen entities excluded.
- M3 test sample (key {d}|testsub), halves (key {d}|split), pool-length terciles.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tsfm_adapt.contracts.seeding import rng
from tsfm_adapt.contracts.tables import BUDGETS, DRAW_SEEDS, MAX_DRAW, SIGVAL_CAP, TESTSUB_CAP, VALSUB_CAP
from tsfm_adapt.data.build.records import SeriesRec

UNSEEN_MIN_ENTITIES = 25
UNSEEN_FRAC = 0.2
UNSEEN_MIN_POOL = 32768
C_LONG, C_SHORT, C_MIN_WINDOWS = 2048, 512, 4096
TEST_FRAC, MAX_W = 0.1, 20


@dataclass
class Prepared:
    recs: list[SeriesRec]
    dropped: dict = field(default_factory=dict)   # reason -> count
    trimmed_trailing: int = 0


def prepare(recs: list[SeriesRec], H: int) -> Prepared:
    ids = [r.series_id for r in recs]
    if len(set(ids)) != len(ids):
        dup = pd.Series(ids)[pd.Series(ids).duplicated()].unique()[:5]
        raise ValueError(f"duplicate series_id, e.g. {list(dup)}")
    out, dropped, trimmed = [], {"all_nan": 0, "shorter_than_3H": 0, "duplicate_series": 0}, 0
    seen: set[str] = set()
    for r in sorted(recs, key=lambda r: r.series_id):
        fin = np.isfinite(r.values)
        if not fin.any():
            dropped["all_nan"] += 1
            continue
        last = len(fin) - int(np.argmax(fin[::-1]))
        if last < len(r.values):
            trimmed += 1
            r.values = r.values[:last]
        if len(r.values) < 3 * H:
            dropped["shorter_than_3H"] += 1
            continue
        f = r.values[np.isfinite(r.values)]
        if f.max() > f.min():  # exact duplicate of an earlier non-constant series [D]
            h = hashlib.sha256(np.where(np.isfinite(r.values), r.values, np.float32(-3e38)).tobytes()).hexdigest()
            if h in seen:
                dropped["duplicate_series"] += 1
                continue
            seen.add(h)
        out.append(r)
    out.sort(key=lambda r: r.series_id)
    return Prepared(out, dropped, trimmed)


def windows_per_series(lengths: np.ndarray, H: int, single_window: bool) -> int:
    if single_window:
        return 1
    return min(max(1, math.ceil(TEST_FRAC * int(lengths.min()) / H)), MAX_W)


def _obs_count(fin: np.ndarray, C: int, ts: np.ndarray) -> np.ndarray:
    """Observed points among values[t-C:t] for each t in ts."""
    cs = np.concatenate([[0], np.cumsum(fin, dtype=np.int64)])
    return cs[ts] - cs[np.maximum(ts - C, 0)]


def _target_any(fin: np.ndarray, H: int, ts: np.ndarray) -> np.ndarray:
    cs = np.concatenate([[0], np.cumsum(fin, dtype=np.int64)])
    return (cs[ts + H] - cs[ts]) > 0


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of True runs."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(s.tolist(), (e - s).tolist()))


@dataclass
class Frozen:
    dataset_id: str
    H: int
    C: int
    w: int
    series: pd.DataFrame          # SERIES_COLUMNS (+ n_pool_full helper columns, dropped at write)
    splits: pd.DataFrame
    pool_segments: pd.DataFrame
    draws: dict[int, np.ndarray]
    val: pd.DataFrame
    test: pd.DataFrame
    entities: pd.DataFrame
    counts: dict
    keys: dict


def compute(dataset_id: str, prep: Prepared, H: int, role: str, single_window: bool = False) -> Frozen:
    recs = prep.recs
    n = len(recs)
    lengths = np.array([len(r.values) for r in recs], np.int64)
    w = windows_per_series(lengths, H, single_window)
    test_start = lengths - w * H
    val_start = test_start - w * H
    first_obs = np.array([int(np.argmax(np.isfinite(r.values))) for r in recs], np.int64)
    ent = np.array([r.entity_id for r in recs], dtype=object)

    # ---- C: windows with target in pool, >= 1 observed target, >= 2048 observed context
    n_long = 0
    fins = []
    for i, r in enumerate(recs):
        fin = np.isfinite(r.values)
        fins.append(fin)
        hi = val_start[i] - H  # last valid t
        if hi < 1:
            continue
        ts = np.arange(1, hi + 1)
        ok = _target_any(fin, H, ts) & (_obs_count(fin, C_LONG, ts) >= C_LONG)
        n_long += int(ok.sum())
    C = C_LONG if n_long >= C_MIN_WINDOWS else C_SHORT
    min_ctx = min(C, H)

    # ---- pool runs per series (full, before unseen removal)
    seg_rows, n_pool_series = [], np.zeros(n, np.int64)
    for i, fin in enumerate(fins):
        hi = val_start[i] - H
        if hi < 1:
            continue
        ts = np.arange(0, hi + 1)
        ok = _target_any(fin, H, ts) & (_obs_count(fin, C, ts) >= min_ctx)
        for s, k in _runs(ok):
            seg_rows.append((i, int(ts[s]), int(k)))
            n_pool_series[i] += k
    seg_full = pd.DataFrame(seg_rows, columns=["series_idx", "t0", "n"])

    # ---- entities
    ent_ids = sorted(set(ent))
    ent_pool = pd.Series(n_pool_series).groupby(ent).sum().reindex(ent_ids).fillna(0).astype(np.int64)
    ent_nser = pd.Series(1, index=range(n)).groupby(ent).sum().reindex(ent_ids).astype(np.int64)
    n_pool_full = int(n_pool_series.sum())

    # ---- unseen split (development only)
    unseen_set: set[str] = set()
    unseen_considered = role == "development" and len(ent_ids) >= UNSEEN_MIN_ENTITIES
    unseen_eligible = False
    if unseen_considered:
        k = math.ceil(UNSEEN_FRAC * len(ent_ids))
        order = rng(f"{dataset_id}|unseen").permutation(len(ent_ids))
        cand = {ent_ids[j] for j in order[:k]}
        remaining = n_pool_full - int(ent_pool[list(cand)].sum())
        if remaining >= UNSEEN_MIN_POOL:
            unseen_set, unseen_eligible = cand, True
    is_unseen_series = np.array([e in unseen_set for e in ent])

    seg = seg_full[~is_unseen_series[seg_full.series_idx.to_numpy()]].reset_index(drop=True) if len(seg_full) else seg_full
    seg = seg.sort_values(["series_idx", "t0"], kind="stable").reset_index(drop=True)
    seg["first_id"] = np.concatenate([[0], np.cumsum(seg.n.to_numpy())[:-1]]).astype(np.int64) if len(seg) else []
    seg = seg.astype({"series_idx": np.int32, "t0": np.int64, "n": np.int64, "first_id": np.int64})
    n_pool = int(seg.n.sum()) if len(seg) else 0

    # ---- draws
    draws = {}
    m = min(MAX_DRAW, n_pool)
    for k in DRAW_SEEDS:
        draws[k] = rng(f"{dataset_id}|budget|{k}").choice(n_pool, m, replace=False).astype(np.int64) if m else np.zeros(0, np.int64)

    # ---- validation and test windows
    def tiles(region_start: np.ndarray, include) -> pd.DataFrame:
        rows = []
        for i, fin in enumerate(fins):
            if not include[i]:
                continue
            ts = region_start[i] + H * np.arange(w)
            ok = _target_any(fin, H, ts) & (_obs_count(fin, C, ts) >= 1)
            for j, t in enumerate(ts):
                if ok[j]:
                    rows.append((i, int(t), j))
        return pd.DataFrame(rows, columns=["series_idx", "target_start", "k"])

    val = tiles(val_start, ~is_unseen_series)
    n_val = len(val)
    val["in_valsub"] = False
    val["in_sigval"] = False
    for col, cap, key in (("in_valsub", VALSUB_CAP, "valsub"), ("in_sigval", SIGVAL_CAP, "sigval")):
        if n_val <= cap:
            val[col] = True
        else:
            sel = rng(f"{dataset_id}|{key}").choice(n_val, cap, replace=False)
            val.loc[sel, col] = True
    n_val_all_possible = int((~is_unseen_series).sum()) * w

    test = tiles(test_start, np.ones(n, bool))
    test["entity_id"] = ent[test.series_idx.to_numpy()] if len(test) else []
    test["group"] = np.where(is_unseen_series[test.series_idx.to_numpy()], "unseen", "test") if len(test) else []

    # ---- M3 test-entity sample
    ent_tw = test.groupby("entity_id").size().reindex(ent_ids).fillna(0).astype(np.int64)
    in_testsub_ent = pd.Series(False, index=ent_ids)
    total_tw = int(ent_tw.sum())
    testsub_note = "all"
    if total_tw <= TESTSUB_CAP:
        in_testsub_ent[:] = True
    else:
        testsub_note = "sampled"
        order = rng(f"{dataset_id}|testsub").permutation(len(ent_ids))
        ordered = [ent_ids[j] for j in order]
        for grp_unseen in (True, False):
            members = [e for e in ordered if (e in unseen_set) == grp_unseen and ent_tw[e] > 0]
            g_tot = int(sum(ent_tw[e] for e in members))
            if g_tot == 0:
                continue
            quota = TESTSUB_CAP * g_tot // total_tw
            acc = 0
            for e in members:
                if acc + ent_tw[e] > quota:
                    break
                in_testsub_ent[e] = True
                acc += int(ent_tw[e])
            if acc == 0:
                testsub_note = "sampled; a group's first entity exceeds its quota (window subsample)"
    test["in_testsub"] = in_testsub_ent.reindex(test.entity_id).to_numpy() if len(test) else []
    if testsub_note.endswith("(window subsample)"):
        # a single entity larger than its group's quota: keep a seeded subset of its windows
        for grp_unseen in (True, False):
            g = test[(test.group == "unseen") == grp_unseen]
            if len(g) == 0 or g.in_testsub.any():
                continue
            quota = TESTSUB_CAP * int(len(g)) // total_tw
            first = [ent_ids[j] for j in rng(f"{dataset_id}|testsub").permutation(len(ent_ids))
                     if (ent_ids[j] in unseen_set) == grp_unseen and ent_tw[ent_ids[j]] > 0][0]
            idx = test.index[test.entity_id == first].to_numpy()
            keep = np.sort(rng(f"{dataset_id}|testsub|{first}").choice(len(idx), min(quota, len(idx)), replace=False))
            test.loc[idx[keep], "in_testsub"] = True
            in_testsub_ent[first] = True

    # ---- halves (§3.7) and pool-length terciles
    ranks = ent_pool.rank(method="first").to_numpy()
    terc = np.minimum((3 * (ranks - 1) // max(len(ent_ids), 1)).astype(np.int8), 2) if len(ent_ids) else np.zeros(0, np.int8)
    tercile = pd.Series(terc, index=ent_ids)
    half_ent = pd.Series(np.int8(-1), index=ent_ids)
    halves_rule = "entity"
    if len(ent_ids) >= 2:
        perm = rng(f"{dataset_id}|split").permutation(len(ent_ids))
        pos = {ent_ids[j]: r for r, j in enumerate(perm)}
        for tq in range(3):
            members = sorted([e for e in ent_ids if tercile[e] == tq], key=lambda e: pos[e])
            for r, e in enumerate(members):
                half_ent[e] = np.int8(r % 2)
        test["half"] = half_ent.reindex(test.entity_id).to_numpy().astype(np.int8)
    elif w >= 2:
        halves_rule = "window_parity"
        test["half"] = (test.k.to_numpy() % 2).astype(np.int8)
    else:
        halves_rule = "excluded_single_window"
        test["half"] = np.int8(-1)

    # ---- frames
    series = pd.DataFrame({
        "series_idx": np.arange(n, dtype=np.int32),
        "series_id": [r.series_id for r in recs],
        "entity_id": ent.astype(str),
        "variable": [r.variable for r in recs],
        "length": lengths,
        "start": [r.start for r in recs],
        "test_sealed": np.zeros(n, bool),
    })
    series["offset"] = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    splits = pd.DataFrame({"series_idx": np.arange(n, dtype=np.int32), "pool_start": first_obs,
                           "val_start": val_start, "test_start": test_start, "test_end": lengths})
    entities = pd.DataFrame({
        "entity_id": ent_ids,
        "n_series": ent_nser.to_numpy(),
        "n_pool_windows_full": ent_pool.to_numpy(),
        "unseen": [e in unseen_set for e in ent_ids],
        "in_testsub": in_testsub_ent.reindex(ent_ids).to_numpy().astype(bool),
        "half": half_ent.reindex(ent_ids).to_numpy().astype(np.int8),
        "pool_len_tercile": tercile.reindex(ent_ids).to_numpy().astype(np.int8),
        "n_test_windows": ent_tw.to_numpy(),
    })
    val = val.drop(columns="k").astype({"series_idx": np.int32, "target_start": np.int64})
    test = test.drop(columns="k")[["series_idx", "target_start", "entity_id", "group", "in_testsub", "half"]]
    test = test.astype({"series_idx": np.int32, "target_start": np.int64, "in_testsub": bool, "half": np.int8})

    b_eff = {b: min(b, n_pool) for b in BUDGETS}
    counts = {
        "n_series": n, "n_entities": len(ent_ids), "w": w, "C": C, "n_windows_ctx2048": n_long,
        "n_pool_windows_full": n_pool_full, "n_pool_windows": n_pool,
        "unseen_considered": unseen_considered, "unseen_eligible": unseen_eligible,
        "n_unseen_entities": len(unseen_set),
        "n_val_windows": n_val, "n_val_dropped": n_val_all_possible - n_val,
        "n_valsub": int(val.in_valsub.sum()), "n_sigval": int(val.in_sigval.sum()),
        "n_test_windows": len(test), "n_test_dropped": n * w - len(test),
        "n_test_windows_sampled": int(test.in_testsub.sum()),
        "n_test_unseen": int((test.group == "unseen").sum()),
        "n_test_unseen_sampled": int(((test.group == "unseen") & test.in_testsub).sum()),
        "n_entities_testsub": int(in_testsub_ent.sum()), "testsub": testsub_note, "halves": halves_rule,
        "b_eff": b_eff, "dropped": prep.dropped, "trimmed_trailing_nan": prep.trimmed_trailing,
    }
    keys = {"draw": [f"{dataset_id}|budget|{k}" for k in DRAW_SEEDS], "unseen": f"{dataset_id}|unseen",
            "valsub": f"{dataset_id}|valsub", "sigval": f"{dataset_id}|sigval",
            "testsub": f"{dataset_id}|testsub", "split": f"{dataset_id}|split"}
    return Frozen(dataset_id, H, C, w, series, splits, seg, draws, val, test, entities, counts, keys)


def budgets_run(n_pool: int, role: str) -> list[int]:
    """Duplicate-cap rule (§3.4): among levels with equal b_eff keep the lowest nominal; hold-out: 4096 (M5)."""
    if role == "holdout":
        return [4096]
    out, last = [], -1
    for b in BUDGETS:
        be = min(b, n_pool)
        if be > last:
            out.append(b)
            last = be
    return out
