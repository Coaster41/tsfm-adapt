"""Teacher forcing reproduces the inference rollout when fed the rollout's own feedback.

For each model whose inference path feeds predictions back, ``forward_train`` (or its
internal TF decode) given the values the rollout fed back must equal ``forward``: this
checks that TF reads the same anchors/blocks the rollout does. Block 0 must always equal
the single ZS pass.
"""

import pytest
import torch

from tsfm_adapt.models import load_adapter

torch.manual_seed(0)
CTX = (torch.randn(3, 700).cumsum(-1) + 40.0)
CTX[1, :120] = float("nan")


def _close(a, b, tol=1e-4):
    scale = b.abs().max().clamp(min=1.0)
    return float((a - b).abs().max() / scale) < tol


@torch.no_grad()
def test_timesfm25_tf_equals_ar_with_own_feedback():
    a = load_adapter("timesfm25-200m")
    a.module.eval()
    import math
    from timesfm.torch.util import revin

    mod, h = a.module, 300
    out_len = math.ceil(h / mod.o) * mod.o
    x = torch.nn.functional.pad(CTX, ((-CTX.shape[-1]) % mod.p, 0), value=math.nan)
    from tsfm_adapt.models.timesfm import _interpolate

    x, masked = _interpolate(x)
    mu, sigma = x.mean(-1, keepdim=True), x.std(-1, keepdim=True)
    x = revin(x, mu, sigma)
    xx, mm = torch.cat([x, -x]), torch.cat([masked, masked])
    full, spread = a._decode(xx, mm, out_len)
    fb = full[:, : out_len - mod.o, mod.aridx]
    full_tf, spread_tf = a._decode(xx, mm, out_len, (fb, torch.zeros_like(fb, dtype=torch.bool)))
    assert _close(full_tf, full) and _close(spread_tf, spread)
    # block 0 of the public TF path equals the ZS forward for any target
    y = torch.randn(3, h) * 5 + 40
    assert _close(a.forward_train(CTX, y, h)[:, :128], a.forward(CTX, h)[:, :128])


@torch.no_grad()
def test_tirex2_tf_equals_ar_with_own_feedback():
    a = load_adapter("tirex2-83m")
    a.module.eval()
    h = 500
    zs = a.forward(CTX, h)
    tf = a.forward_train(CTX, zs[..., 4], h)
    assert _close(tf, zs)


@torch.no_grad()
def test_kairos_tf_equals_ar_with_own_feedback():
    a = load_adapter("kairos-23m")
    a.module.eval()
    h = 300
    x = a._pad_or_truncate(CTX)
    ar = a._branch(x, h, None)
    tf = a._branch(x, h, ar[..., 4])
    assert _close(tf, ar)
    y = torch.randn(3, h) * 5 + 40
    assert _close(a.forward_train(CTX, y, h)[:, :128], a.forward(CTX, h)[:, :128])


@torch.no_grad()
def test_moirai2_tf_block0_is_zs_and_shapes():
    a = load_adapter("moirai2-11m")
    a.module.eval()
    h = 200
    y = torch.randn(3, h) * 5 + 40
    tf, zs = a.forward_train(CTX, y, h), a.forward(CTX, h)
    assert tf.shape == zs.shape == (3, h, 9)
    assert _close(tf[:, :64], zs[:, :64])
    assert not _close(tf[:, 64:], zs[:, 64:])  # later blocks see the truth, not the tracks
    assert _close(a.forward_train(CTX, y, 48), a.forward(CTX, 48))


@torch.no_grad()
def test_toto2_tf_close_to_ar_with_own_feedback():
    """Fully observed contexts only: for rows with leading unobserved patches the library's
    cached second block reuses the context's leading group ids (-1), so its rollout differs
    from an uncached pass on the extended context (3.6% in this test; H > 768 only)."""
    a = load_adapter("toto2-4m")
    a.module.eval()
    h, ctx = 900, CTX[[0, 2]]
    zs = a.forward(ctx, h)
    tf = a.forward_train(ctx, zs[..., 4], h)
    assert _close(tf[:, :768], zs[:, :768])
    assert _close(tf, zs, tol=1e-3)


@pytest.mark.parametrize("name", ["chronos2-28m", "timestral-5m", "flowstate-r1.1"])
@torch.no_grad()
def test_single_pass_models_train_on_zs_path(name):
    a = load_adapter(name)
    a.module.eval()
    y = torch.randn(3, 300)
    assert torch.equal(a.forward_train(CTX, y, 300), a.forward(CTX, 300))


@torch.no_grad()
def test_flowstate_rows_with_one_observed_step():
    """Denali gate 214270_8: a validation row with one observed step crashed the S5 layer (kernel[:, -2])."""
    a = load_adapter("flowstate-r1.1")
    a.set_task(scale_factor=0.5)
    x = torch.rand(4, 64) + 1
    x[1, :63] = float("nan")          # one observed step
    x[2] = float("nan")               # all-NaN row: zeros path, unchanged
    q = a.forward(x, 8)
    assert q.shape == (4, 8, 9) and torch.isfinite(q).all()
    keep = torch.tensor([0, 2, 3])    # other rows unchanged vs. a forward without the short row
    assert torch.equal(a.forward(x[keep], 8), q[keep])
    assert a.forward(torch.rand(2, 1) + 1, 8).shape == (2, 8, 9)  # whole context of one step
