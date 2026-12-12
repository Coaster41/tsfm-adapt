"""CPU checks of method param selection and the FT loop on the smallest real model."""

import pytest
import torch

from tsfm_adapt.data.gift import GiftDataset
from tsfm_adapt.data.windows import SplitSpec, eval_windows, sample_train_windows
from tsfm_adapt.finetune.loop import FTConfig, finetune, scaled_pinball
from tsfm_adapt.finetune.methods import apply_method
from tsfm_adapt.models import load_adapter


@pytest.fixture(scope="module")
def data():
    ds = GiftDataset("m4_hourly")
    spec = SplitSpec.for_dataset(ds, 256)
    return (sample_train_windows(ds.series, spec, 64, seed=0),
            eval_windows(ds.series, spec, "val", 32, seed=0))


@pytest.mark.parametrize("method", ["head", "lora", "full"])
def test_method_grads(method, data):
    a = load_adapter("moirai2-11m")
    pc = apply_method(a, method)
    assert pc.total == a.num_params() - sum(
        p.numel() for n, p in a.module.named_parameters() if "lora_" in n)
    expected = {"head": lambda n: n.startswith("out_proj."),
                "lora": lambda n: "lora_" in n,
                "full": lambda n: True}[method]
    for n, p in a.module.named_parameters():
        assert p.requires_grad == expected(n), n
    train, _ = data
    ctx, y = map(torch.stack, zip(*[map(torch.from_numpy, train.get(i)) for i in range(4)]))
    levels = torch.tensor(a.quantile_levels)
    scaled_pinball(a.forward(ctx, train.prediction_length), y, ctx, levels).backward()
    grads = {n: p.grad for n, p in a.module.named_parameters()}
    assert all(g is None for n, g in grads.items() if not expected(n))
    assert any(g is not None and g.abs().sum() > 0 for n, g in grads.items() if expected(n))


def test_loop_improves_val_and_restores_best(data):
    train, val = data
    a = load_adapter("moirai2-11m")
    cfg = FTConfig(method="head", lr=1e-3, max_steps=20, batch_size=16, eval_every=10,
                   patience=2, bf16=False, num_workers=0, eval_batch_size=32)
    r = finetune(a, train, val, cfg)
    assert r.steps == 20 and r.n_evals == 3
    assert r.best_val_loss <= r.zs_val_loss
    assert r.compute_s > 0 and r.params.trainable == 591_360


def test_micro_batches_match_full_batch(data):
    from types import SimpleNamespace

    from tsfm_adapt.finetune.loop import Chunker, _train_step
    from tsfm_adapt.models.baselines import NBeatsAdapter

    train, _ = data
    ctx, y = map(torch.stack, zip(*[map(torch.from_numpy, train.get(i)) for i in range(8)]))
    grads = []
    for size in (8, 2):
        torch.manual_seed(0)
        a = NBeatsAdapter(256, train.prediction_length)
        params = list(a.module.parameters())
        opt = torch.optim.SGD(params, lr=0.0)
        cfg = SimpleNamespace(bf16=False, grad_clip=1e9)
        _train_step(a, opt, params, ctx, y, torch.tensor(a.quantile_levels),
                    train.prediction_length, cfg, Chunker(size))
        grads.append(torch.cat([p.grad.flatten() for p in params if p.grad is not None]))
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-6)
