import numpy as np
import pytest

from tsfm_adapt.data.gift import GiftDataset
from tsfm_adapt.data.windows import SplitSpec, eval_windows, sample_train_windows, train_pool_size
from tsfm_adapt.metrics import evaluate, pce, wql


def _toy(lengths=(100, 60)):
    return [np.arange(n, dtype=np.float32) for n in lengths]


def test_pool_size_and_budget():
    spec = SplitSpec(context_length=16, prediction_length=4, test_windows=2, val_windows=1, min_context=4)
    series = _toy()
    # val_start = n - 12; windows end in [8, val_start] -> n - 12 - 8 + 1
    assert list(train_pool_size(series, spec)) == [81, 41]
    w = sample_train_windows(series, spec, budget=50, seed=0)
    assert len(w) == 50 and w.budget_requested == 50
    assert len(sample_train_windows(series, spec, budget=10_000, seed=0)) == 122


def test_windows_respect_split_and_padding():
    spec = SplitSpec(context_length=16, prediction_length=4, test_windows=2, val_windows=1, min_context=4)
    series = _toy()
    w = sample_train_windows(series, spec, budget=None, seed=0)
    for i in range(len(w)):
        ctx, tgt = w.get(i)
        s = w.series_idx[i]
        val_start, _ = spec.boundaries(len(series[s]))
        assert ctx.shape == (16,) and tgt.shape == (4,)
        assert tgt[-1] < val_start
        assert np.isnan(ctx).sum() <= 16 - 4
        obs = ctx[~np.isnan(ctx)]
        assert obs[-1] + 1 == tgt[0]


def test_val_precedes_test():
    spec = SplitSpec(context_length=16, prediction_length=4, test_windows=2, val_windows=3, min_context=4)
    series = _toy()
    val, test = eval_windows(series, spec, "val"), eval_windows(series, spec, "test")
    assert len(val) == 6 and len(test) == 4
    for s in range(2):
        v = val.ends[val.series_idx == s]
        t = test.ends[test.series_idx == s]
        assert v.max() <= t.min() - spec.prediction_length
        assert t.max() == len(series[s])


def test_metrics_perfect_and_calibrated():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(2000, 1))
    levels = np.round(np.arange(0.1, 1.0, 0.1), 2)
    from scipy.stats import norm
    q = np.broadcast_to(norm.ppf(levels), (2000, 1, 9))
    assert pce(y, q, levels) < 0.03
    perfect = np.repeat(y[..., None], 9, axis=-1)
    assert wql(y, perfect, levels) == pytest.approx(0.0)
    m = evaluate(y, perfect, levels, [np.arange(10.0)] * 2000, season=1)
    assert m["mase"] == pytest.approx(0.0)


def test_gift_hospital_known_counts():
    ds = GiftDataset("hospital")
    assert ds.prediction_length == 12 and ds.test_windows == 1 and len(ds.series) == 767
    spec = SplitSpec.for_dataset(ds, context_length=64)
    # each series has 84 points: val_start = 60, ends in [24, 60] -> 37 windows
    assert int(train_pool_size(ds.series, spec).sum()) == 767 * 37
    assert len(sample_train_windows(ds.series, spec, 1000, seed=1)) == 1000


def test_nested_budgets_are_nested_and_seed_independent():
    from tsfm_adapt.data.windows import PoolTooSmall, nested_train_windows

    ds = GiftDataset("m4_hourly")
    spec = SplitSpec.for_dataset(ds, 512)
    w = {b: nested_train_windows(ds.series, spec, b, data_seed=0) for b in (64, 512, 4096)}
    keys = {b: set(zip(x.series_idx.tolist(), x.ends.tolist())) for b, x in w.items()}
    assert keys[64] <= keys[512] <= keys[4096]
    assert [len(k) for k in keys.values()] == [64, 512, 4096]
    again = nested_train_windows(ds.series, spec, 512, data_seed=0)
    assert set(zip(again.series_idx.tolist(), again.ends.tolist())) == keys[512]
    other = nested_train_windows(ds.series, spec, 512, data_seed=1)
    assert set(zip(other.series_idx.tolist(), other.ends.tolist())) != keys[512]
    with pytest.raises(PoolTooSmall):
        nested_train_windows(ds.series, spec, 64, min_pool=10**9)


def test_leading_nan_excluded_from_pool():
    import numpy as np
    from tsfm_adapt.data.windows import nested_train_windows
    spec = SplitSpec(context_length=16, prediction_length=4, test_windows=1, val_windows=1, min_context=4)
    clean = np.arange(100, dtype=np.float32)
    padded = np.concatenate([np.full(50, np.nan, np.float32), np.arange(50, dtype=np.float32)])
    assert list(train_pool_size([clean, padded], spec)) == [85, 35]
    w = nested_train_windows([clean, padded], spec, 64, min_pool=0)
    for i in range(len(w)):
        ctx, y = w.get(i)
        assert np.isfinite(ctx).sum() >= spec.min_context and np.isfinite(y).all()
