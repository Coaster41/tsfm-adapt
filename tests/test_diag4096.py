"""diag4096 loop: equals the frozen pilot loop with the pilot sampler, and a cap snapshot equals a
run with that cap (CPU, smallest real model)."""

import numpy as np
import pytest
import torch

from tsfm_adapt.data.gift import GiftDataset
from tsfm_adapt.data.windows import SplitSpec, eval_windows, sample_train_windows
from tsfm_adapt.finetune.loop import FTConfig, finetune
from tsfm_adapt.models import load_adapter
from tsfm_adapt.protocol.diag4096 import DiagConfig, finetune_diag, v5_seed


@pytest.fixture(scope="module")
def data():
    ds = GiftDataset("m4_hourly")
    spec = SplitSpec.for_dataset(ds, 256)
    return (sample_train_windows(ds.series, spec, 64, seed=0),
            eval_windows(ds.series, spec, "val", 32, seed=0))


KW = dict(batch_size=8, eval_every=10, patience=3, bf16=False, num_workers=0, eval_batch_size=32)


def _params(a):
    return {n: p.detach().clone() for n, p in a.module.named_parameters()}


def test_v5_seed():
    import hashlib
    assert v5_seed("ecg|budget|0") == int(hashlib.sha256(b"ecg|budget|0").hexdigest()[:16], 16)


def test_pilot_sampler_reproduces_frozen_loop(data):
    train, val = data
    a1 = load_adapter("moirai2-11m")
    r1 = finetune(a1, train, val, FTConfig(method="lora", lr=1e-3, max_steps=60, **KW))
    a2 = load_adapter("moirai2-11m")
    r2, _, _ = finetune_diag(a2, train, val, DiagConfig(method="lora", lr=1e-3, max_steps=60, caps=(), sampler="pilot", **KW))
    assert [h["val"] for h in r1.history] == [h["val"] for h in r2.history]
    assert (r1.steps, r1.best_step, r1.early_stopped, r1.diverged) == (r2.steps, r2.best_step, r2.early_stopped, r2.diverged)
    p1, p2 = _params(a1), _params(a2)
    assert all(torch.equal(p1[n], p2[n]) for n in p1)


def test_cap_snapshot_equals_capped_run(data):
    train, val = data
    seed = v5_seed("moirai2-11m|test|lora|64|2|0|train")
    a = load_adapter("moirai2-11m")
    full, snaps, stream = finetune_diag(a, train, val, DiagConfig(method="lora", lr=3e-3, max_steps=60, caps=(20, 40),
                                                                  sampler_seed=seed, patience=100, **{k: v for k, v in KW.items() if k != "patience"}))
    assert stream.shape == (full.steps, 8) and stream.max() < len(train)
    for cap in (20, 40):
        b = load_adapter("moirai2-11m")
        r, _, s = finetune_diag(b, train, val, DiagConfig(method="lora", lr=3e-3, max_steps=cap, caps=(), sampler_seed=seed,
                                                          patience=100, **{k: v for k, v in KW.items() if k != "patience"}))
        sn = snaps[cap]
        assert (sn.best_step, sn.best_val, sn.steps) == (r.best_step, r.best_val_loss, r.steps)
        assert np.array_equal(s, stream[:cap])
        pb = dict(b.module.named_parameters())
        assert all(torch.equal(sn.state[n], pb[n].detach()) for n in sn.state)


def test_cap_after_early_stop_is_final(data):
    train, val = data
    a = load_adapter("moirai2-11m")
    r, snaps, _ = finetune_diag(a, train, val, DiagConfig(method="head", lr=1e-9, max_steps=200, caps=(100, 150), **KW))
    assert r.early_stopped and r.steps < 100
    for c in (100, 150):
        assert (snaps[c].best_step, snaps[c].best_val, snaps[c].steps) == (r.best_step, r.best_val_loss, r.steps)
