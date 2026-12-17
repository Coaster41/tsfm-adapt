"""Data audit (spec §14.1, G9) on the built processed/frozen tables. No test metric is computed.

    PYTHONPATH=src python scripts/data/audit.py [ids...] [--workers 8]

Per dataset (-> data/audit.csv, one row each):
  nan_share, leading_nan_share       share of NaN / of leading NaN among all values (sealed test regions excluded)
  zero_weight_share_{pool,val,test}  windows with no observed context point or no observed target point
                                     (pool: the seed-0 draw; test: the M3 sample)
  zero_scale_mase                    sampled test windows whose MASE scale (NaN-aware seasonal-naive MAE of the
                                     full history before the window, m = mase_season, m = 1 if history < m + 1) is 0
  dup_test_{all,nonconst}            sampled test windows whose target exactly equals some pool-window target of
                                     a non-unseen series (all / excluding constant targets); sealed series skipped
  C_recomputed, n_pool_recomputed    independent recomputation from values.npy; *_match flags vs the frozen tables
  manifest checks (§13.1)            prefix nesting; max train target end <= val_start; no unseen entity in pool,
                                     draws or validation; draw hashes distinct across seeds 0-4
  amp_top5_share                     share of sum|y| (validation targets) held by the top 5% of series (WQL
                                     amplitude concentration; validation used instead of test)
  offset_ratio                       median over validation windows of mean|y_ctx| / std(y_ctx) (C context);
                                     flag if > 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from tsfm_adapt.contracts.tables import BUDGETS, DRAW_SEEDS, FrozenDataset
from tsfm_adapt.settings import REPO_ROOT

OFFSET_FLAG = 10.0


def _series_list(fd):
    v = np.asarray(fd.values)
    return [v[o: o + n] for o, n in zip(fd.series.offset.to_numpy(), fd.series.length.to_numpy())]


def _obs(fin, t, C):
    return int(fin[max(0, t - C): t].sum())


def _u64_hash_windows(x: np.ndarray, H: int, w64: np.ndarray) -> np.ndarray:
    """Hash every length-H window of x (float32) to uint64 (exact-bits, NaN canonicalised)."""
    x = np.where(np.isnan(x), np.float32(np.nan), x).astype(np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    sw = np.lib.stride_tricks.sliding_window_view(u, H)
    return (sw * w64).sum(axis=1)  # uint64 wraparound


def audit_one(d: str) -> dict:
    fd = FrozenDataset.open(d)
    H, C = fd.H, fd.C
    ser = fd.series
    sp = fd.splits
    S = _series_list(fd)
    fins = [np.isfinite(s) for s in S]
    sealed = ser.test_sealed.to_numpy()
    ent = fd.entities
    unseen_ents = set(ent.entity_id[ent.unseen])
    is_unseen = ser.entity_id.isin(unseen_ents).to_numpy()
    out = {"dataset_id": d, "H": H, "C": C}

    # ---- NaN audit (exclude sealed test regions)
    tot = nan = lead = 0
    for i, s in enumerate(S):
        end = int(sp.test_start.iat[i]) if sealed[i] else len(s)
        f = fins[i][:end]
        tot += end
        nan += int((~f).sum())
        lead += int(sp.pool_start.iat[i])
    out["nan_share"] = nan / tot
    out["leading_nan_share"] = lead / tot

    # ---- zero-weight windows
    def zw(s_idx, t_arr):
        z = 0
        for s, t in zip(s_idx, t_arr):
            f = fins[s]
            if _obs(f, t, C) == 0 or not f[t: t + H].any():
                z += 1
        return z / max(len(t_arr), 1)

    ids = fd.draw(0)[: min(4096, fd.n_pool)]
    ps, pt = fd.pool_windows(ids)
    out["zero_weight_share_pool"] = zw(ps, pt)
    vw = fd.val_windows("all")
    out["zero_weight_share_val"] = zw(vw.series_idx.to_numpy(), vw.target_start.to_numpy())
    tw = pd.concat([fd.test_windows("test"), fd.test_windows("unseen")]).sort_index()
    tw_open = tw[~sealed[tw.series_idx.to_numpy()]]
    out["zero_weight_share_test"] = zw(tw_open.series_idx.to_numpy(), tw_open.target_start.to_numpy())

    # ---- zero-scale MASE windows (history only)
    m0 = int(fd.row["mase_season"])
    zs = 0
    for s, t in zip(tw.series_idx.to_numpy(), tw.target_start.to_numpy()):
        h = S[s][:t]
        m = m0 if len(h) >= m0 + 1 else 1
        dd = np.abs(h[m:] - h[:-m])
        sc = np.nanmean(dd) if np.isfinite(dd).any() else np.nan
        if not (sc > 0):
            zs += 1
    out["zero_scale_mase"] = zs
    out["n_test_sampled"] = len(tw)

    # ---- exact train/test duplicate targets (sampled, non-sealed test windows vs pool windows of non-unseen series)
    w64 = np.random.default_rng(0).integers(1, 2**63, H, dtype=np.uint64) | np.uint64(1)
    pool_h = []
    seg = fd.pool_segments
    for s, g in seg.groupby("series_idx"):
        x = S[s]
        hs = _u64_hash_windows(x[: int(sp.val_start.iat[s])], H, w64)
        m = np.zeros(len(hs), bool)
        for t0, n in zip(g.t0.to_numpy(), g.n.to_numpy()):
            m[t0: t0 + n] = True
        pool_h.append(hs[m])
    pool_h = np.unique(np.concatenate(pool_h)) if pool_h else np.zeros(0, np.uint64)
    dup = dup_nc = 0
    for s, t in zip(tw_open.series_idx.to_numpy(), tw_open.target_start.to_numpy()):
        y = S[s][t: t + H]
        hh = _u64_hash_windows(y, H, w64)[0]
        if np.searchsorted(pool_h, hh) < len(pool_h) and pool_h[np.searchsorted(pool_h, hh)] == hh:
            dup += 1
            yf = y[np.isfinite(y)]
            if len(yf) and yf.max() != yf.min():
                dup_nc += 1
    out["dup_test_all"], out["dup_test_nonconst"], out["n_test_checked_dup"] = dup, dup_nc, len(tw_open)

    # ---- independent recomputation of C and the pool (from values.npy; sealed regions are after val_start)
    n_long = n_pool_full = 0
    for i, s in enumerate(S):
        f = fins[i].astype(np.int64)
        cs = np.concatenate([[0], np.cumsum(f)])
        vs = int(sp.val_start.iat[i])
        t = np.arange(0, max(vs - H + 1, 0))
        if len(t) == 0:
            continue
        tgt = (cs[t + H] - cs[t]) > 0
        o2048 = cs[t] - cs[np.maximum(t - 2048, 0)]
        oC = cs[t] - cs[np.maximum(t - C, 0)]
        n_long += int((tgt & (o2048 >= 2048)).sum())
        n_pool_full += int((tgt & (oC >= min(C, H))).sum())
    out["C_recomputed"] = 2048 if n_long >= 4096 else 512
    out["C_match"] = int(out["C_recomputed"] == C)
    out["n_pool_full_recomputed"] = n_pool_full
    out["pool_match"] = int(n_pool_full == int(fd.row["n_pool_windows_full"]))
    out["b_eff_match"] = int(all(min(b, fd.n_pool) == fd.b_eff(b) for b in BUDGETS))

    # ---- §13.1 manifest checks
    ok_nest = ok_end = ok_unseen = True
    hashes = []
    for k in DRAW_SEEDS:
        dr = fd.draw(k)
        hashes.append(hashlib.sha256(dr.tobytes()).hexdigest())
        prev = set()
        for b in fd.budgets:
            cur = set(fd.train_ids(k, b).tolist())
            ok_nest &= prev <= cur
            prev = cur
        s_, t_ = fd.pool_windows(dr)
        ok_end &= bool(((t_ + H) <= sp.val_start.to_numpy()[s_]).all())
        ok_unseen &= not is_unseen[s_].any()
    ok_unseen &= not is_unseen[seg.series_idx.to_numpy()].any() if len(seg) else True
    ok_unseen &= not is_unseen[vw.series_idx.to_numpy()].any()
    out["chk_prefix_nesting"], out["chk_train_before_val"], out["chk_no_unseen_in_train_val"] = int(ok_nest), int(ok_end), int(ok_unseen)
    out["chk_draws_distinct"] = int(len(set(hashes)) == len(hashes))
    out["test_hash"] = hashlib.sha256(pd.util.hash_pandas_object(tw[["series_idx", "target_start"]], index=False).values.tobytes()).hexdigest()[:16]

    # ---- amplitude concentration and offset ratio (validation windows)
    amp = np.zeros(len(S))
    ratios = []
    for s, t in zip(vw.series_idx.to_numpy(), vw.target_start.to_numpy()):
        y = S[s][t: t + H]
        amp[s] += np.nansum(np.abs(y))
        c = S[s][max(0, t - C): t]
        c = c[np.isfinite(c)]
        if len(c) >= 2:
            sd = c.std()
            ratios.append(np.inf if sd == 0 else np.abs(c).mean() / sd)
    a = np.sort(amp)[::-1]
    k = max(1, int(np.ceil(0.05 * (amp > 0).sum())))
    out["amp_top5_share"] = float(a[:k].sum() / a.sum()) if a.sum() > 0 else np.nan
    r = np.asarray(ratios)
    out["offset_ratio"] = float(np.median(r)) if len(r) else np.nan
    out["offset_ratio_p90"] = float(np.quantile(r[np.isfinite(r)], 0.9)) if np.isfinite(r).any() else np.nan
    out["const_ctx_share"] = float(np.isinf(r).mean()) if len(r) else np.nan
    out["flag_offset"] = int(out["offset_ratio"] > OFFSET_FLAG)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from tsfm_adapt.contracts.tables import read_datasets_csv

    df = read_datasets_csv(REPO_ROOT / "data" / "datasets.csv")
    ids = a.ids or df.dataset_id.tolist()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(audit_one, ids))
    out = pd.DataFrame(res)
    path = REPO_ROOT / "data" / "audit.csv"
    if a.ids and path.exists():
        old = pd.read_csv(path)
        out = pd.concat([old[~old.dataset_id.isin(ids)], out]).sort_values("dataset_id")
    out.to_csv(path, index=False, float_format="%.6g")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.drop(columns=["test_hash"]).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
