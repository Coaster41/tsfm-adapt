"""Gate C4: zero-shot parity of every adapter's ``forward`` with the library's own predict path.

For each model, the adapter's ``forward`` (our differentiable re-implementation, called in
eval mode under ``torch.no_grad``) is compared with the library entry point named in the
adapter's module docstring, on the same contexts in fp32 on CPU:

* moirai2-11m / moiraix-dec: ``Moirai2Forecast.predict`` / ``MoiraiXForecast.predict``
  (``context_length=4000``, default options), wrapping the adapter's module.
* chronos2-*: ``Chronos2Pipeline.predict_quantiles(cross_learning=False)``;
  chronos3-*: ``Chronos3Pipeline.predict_quantiles(cross_learning=False)`` (all other
  options at their defaults), both wrapping the adapter's inner model.
* timesfm25-200m: ``TimesFM_2p5_200M_torch.forecast`` after ``compile`` with the README
  ``ForecastConfig`` (normalize_inputs, use_continuous_quantile_head,
  force_flip_invariance, infer_is_positive, fix_quantile_crossing), max_context = input
  length (multiple of 32), max_horizon = horizon rounded up to 128; wrapping the module.
* timesfm3-331m: ``TimesFM3Evaluator.predict_batch`` (benchmark defaults), freshly loaded.
* toto2-*: the GluonTS predictor (``Toto2GluonTSModel.create_predictor``) with
  ``Toto2GluonTSModelConfig`` defaults and ``decode_block_size=768``, on a freshly loaded
  ``Toto2Model`` (library KV cache); ``context_length`` is set so the instance splitter's
  past length equals the input length.
* tirex2-83m: ``TiRex2.predict`` (checkpoint TTA defaults) on the adapter's module. The
  library truncates horizons > 320, so only the first 320 steps are compared there.
* timestral-*: ``TimestralForecaster(model).forecast`` (defaults) on the adapter's module.
* flowstate-r1.1: ``FlowState_Gift_Wrapper.predict`` (granite-tsfm notebook wrapper,
  f='H') on the adapter's module (``config.min_context = 0`` as in the notebook).
* kairos-*: ``model(past_target=pad_or_truncate(x, 2048, nan), prediction_length=H,
  generation=True, infer_is_positive=True, force_flip_invariance=True)`` on a freshly
  loaded model with ``Gate.update_bias_rate = 0`` (as the adapter); additionally one call
  on a fresh load with the library's default rate (informational rows).

Inputs: 8 rows = 3 m4_hourly + 2 electricity/H test windows (context 512), 2 rows with the
first 100 steps set to NaN (left padding) and 1 row with interior NaNs.

Writes results/gates/c4_parity.json and results/gates/c4_parity.md. With ``--models`` only
those entries are recomputed; other entries already in the JSON are kept.

    HF_HOME=/scratch/ctadler/.cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 \
        /scratch/ctadler/venvs/tsfm-adapt/bin/python scripts/check_zs_parity.py [--models a,b]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch

from tsfm_adapt.models import adapter_class, load_adapter

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "gates"
TOL = 1e-4

ALL_MODELS = [
    "moirai2-11m", "moiraix-dec",
    "chronos2-28m", "chronos2-120m", "chronos3-25m", "chronos3-46m", "chronos3-156m",
    "timesfm25-200m", "timesfm3-331m",
    "toto2-4m", "toto2-22m", "toto2-313m",
    "tirex2-83m",
    "timestral-5m", "timestral-28m", "timestral-123m", "timestral-209m",
    "flowstate-r1.1",
    "kairos-10m", "kairos-23m", "kairos-50m",
]
HORIZONS = [48, 480]
EXTRA_HORIZONS = {"toto2-4m": [900]}
FREQ = "H"


# --------------------------------------------------------------------------- inputs
def build_inputs() -> tuple[np.ndarray, list[str]]:
    from tsfm_adapt.data.gift import GiftDataset
    from tsfm_adapt.data.windows import SplitSpec, eval_windows

    ctx = {}
    for name in ("m4_hourly", "electricity/H"):
        ds = GiftDataset(name, "short")
        spec = SplitSpec.for_dataset(ds, context_length=512)
        w = eval_windows(ds.series, spec, "test", max_windows=8, seed=0)
        ctx[name] = [np.asarray(w.get(i)[0], dtype=np.float32) for i in range(len(w))]
    m4, el = ctx["m4_hourly"], ctx["electricity/H"]
    rows = [m4[0], m4[1], m4[4], el[0], el[1]]
    labels = ["m4_hourly[0]", "m4_hourly[1]", "m4_hourly[4]", "electricity[0]", "electricity[1]"]
    for src, lab in ((m4[5], "m4_hourly[5]"), (el[2], "electricity[2]")):
        x = src.copy()
        x[:100] = np.nan
        rows.append(x)
        labels.append(f"{lab} +100 leading NaN")
    x = el[3].copy()
    x[[200, 201, 202, 350, 440, 441, 500]] = np.nan
    rows.append(x)
    labels.append("electricity[3] +7 interior NaN")
    return np.stack(rows).astype(np.float32), labels


# --------------------------------------------------------------------------- references
def ref_moirai(a, name, X, H):
    if name == "moirai2-11m":
        from uni2ts.model.moirai2 import Moirai2Forecast as F
    else:
        from uni2ts.model.moiraix import MoiraiXForecast as F
    fc = F(prediction_length=H, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
           context_length=4000, module=a.module)
    out = fc.predict([x.copy() for x in X])  # [B, Q, H] (+ trailing target dim)
    out = np.asarray(out)
    if out.ndim == 4:
        out = out[..., 0]
    levels = list(a.module.quantile_levels)
    idx = [levels.index(q) for q in a.quantile_levels]
    return out[:, idx, :].transpose(0, 2, 1), ""


def ref_moirai_stripped(a, name, X, H):
    """Informational: the library on each row with its leading NaNs removed (a genuinely short series)."""
    stripped = [x[int(np.argmax(~np.isnan(x))):] for x in X]
    q = np.concatenate([ref_moirai(a, name, s[None], H)[0] for s in stripped])
    return q, "library on rows with leading NaNs stripped (short-series semantics)"


def ref_chronos(a, name, X, H):
    if name.startswith("chronos3"):
        from chronos.chronos3.pipeline import Chronos3Pipeline as P
    else:
        from chronos import Chronos2Pipeline as P
    pipe = P(a.module)
    q, _ = pipe.predict_quantiles([torch.from_numpy(x) for x in X], prediction_length=H,
                                  quantile_levels=a.quantile_levels, cross_learning=False)
    return torch.stack([t[0] for t in q]).numpy(), ""


def ref_timesfm25(a, name, X, H):
    from timesfm import ForecastConfig
    from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch

    m = a.module
    tf = TimesFM_2p5_200M_torch(torch_compile=False)
    tf.model = m
    tf.compile(ForecastConfig(
        max_context=math.ceil(X.shape[1] / m.p) * m.p, max_horizon=math.ceil(H / m.o) * m.o,
        normalize_inputs=True, use_continuous_quantile_head=True, force_flip_invariance=True,
        infer_is_positive=True, fix_quantile_crossing=True, per_core_batch_size=len(X),
    ))
    _, q = tf.forecast(H, [x.copy() for x in X])
    return q[..., 1:], ""  # drop the mean channel


_TFM3 = {}


def ref_timesfm3(a, name, X, H):
    from timesfm3.torch.evaluator import TimesFM3Evaluator

    if "ev" not in _TFM3:
        _TFM3["ev"] = TimesFM3Evaluator.from_pretrained(a.hf_id, device="cpu")
    ev = _TFM3["ev"]
    ev.model.float().eval()
    outs = list(ev.predict_batch([x.copy() for x in X], H))
    q = np.stack([np.asarray(o.quantiles).reshape(H, -1) for o in outs])
    return q, "fresh TimesFM3Evaluator"


_TOTO = {}


def ref_toto(a, name, X, H):
    import pandas as pd
    from gluonts.dataset.common import ListDataset
    from toto2 import Toto2GluonTSModelConfig, Toto2Model
    from toto2.model import Toto2GluonTSModel

    if name not in _TOTO:
        _TOTO.clear()
        _TOTO[name] = Toto2Model.from_pretrained(a.hf_id).float().eval()
    model = _TOTO[name]
    P = model.config.patch_size
    assert X.shape[1] % P == 0
    ctx_len = X.shape[1] + (math.ceil(H / P) - 1) * P  # -> instance splitter past_length = X.shape[1]
    cfg = Toto2GluonTSModelConfig(prediction_length=H, context_length=ctx_len, target_dim=1,
                                  decode_block_size=768)
    predictor = Toto2GluonTSModel(model, cfg).create_predictor(batch_size=len(X), device="cpu")
    data = ListDataset([{"start": pd.Period("2020-01-01 00:00", freq="h"), "target": x.copy()} for x in X], freq="h")
    fcs = list(predictor.predict(data))
    q = np.stack([np.stack([f.quantile(lv) for lv in a.quantile_levels], -1) for f in fcs])
    return q, "fresh Toto2Model, gluonts predictor, decode_block_size=768"


def ref_tirex(a, name, X, H):
    from tirex2 import TimeseriesType

    ts = [TimeseriesType(target=torch.from_numpy(x)[None], past_covariates=None, future_covariates=None) for x in X]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = a.module.predict(ts, H)  # list of [1, Q, min(H, 320)]
    q = torch.stack([o[0] for o in out]).transpose(1, 2).numpy()
    note = ""
    if q.shape[1] < H:
        note = f"library truncates H={H} to {q.shape[1]}; compared first {q.shape[1]} steps only"
    return q, note


def ref_timestral(a, name, X, H):
    from timestral.forecaster import TimestralForecaster

    fc = TimestralForecaster(a.module)
    q = fc.forecast(torch.from_numpy(X), H).quantiles  # [B, 1, H, Q]
    levels = [round(float(v), 4) for v in fc.quantile_levels]
    idx = [levels.index(round(q_, 4)) for q_ in a.quantile_levels]
    return torch.as_tensor(q)[:, 0][..., idx].numpy(), ""


def ref_flowstate(a, name, X, H):
    from notebooks.hfdemo.flowstate.gift_wrapper import FlowState_Gift_Wrapper

    w = FlowState_Gift_Wrapper(a.module, H, batch_size=16, n_ch=1, f=FREQ, device="cpu", domain=None)
    fcs = w.predict([{"target": x.copy()} for x in X])
    q = np.stack([f.seq[:, 0, :] for f in fcs])
    return q, "notebook gift_wrapper, f='H'"


def _kairos_fresh(cls, zero_rate: bool):
    """Load as ``KairosAdapter._load`` does (via ``_kairos_classes``); optionally keep the default rate."""
    import os

    from safetensors.torch import load_file

    from tsfm_adapt.models import kairos as K
    from tsfm.model.kairos.moe import Gate

    KairosConfig, KairosModel = K._kairos_classes()
    path = K._snapshot(cls.hf_id)
    cfg = KairosConfig.from_pretrained(path)
    cfg._attn_implementation = "eager"
    model = KairosModel(cfg)
    res = model.load_state_dict(load_file(os.path.join(path, "model.safetensors")), strict=False)
    assert set(res.missing_keys) <= {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}
    assert not res.unexpected_keys
    rates = set()
    for mod in model.modules():
        if isinstance(mod, Gate):
            rates.add(mod.update_bias_rate)
            if zero_rate:
                mod.update_bias_rate = 0.0
    model.encoder.config.use_cache = False
    model.decoder.config.use_cache = False
    return model.float().eval(), rates


def _kairos_call(model, X, H):
    from tsfm_adapt.models.kairos import KAIROS_CONTEXT

    def pad_or_truncate(seq, max_length=KAIROS_CONTEXT, pad_value=np.nan):  # gift-eval notebook
        seq = np.array(seq)
        if len(seq) < max_length:
            return np.pad(seq, (max_length - len(seq), 0), "constant", constant_values=pad_value)
        return seq[-max_length:]

    ctx = torch.stack([torch.tensor(pad_or_truncate(x)) for x in X])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = model(past_target=ctx, prediction_length=H, generation=True,
                    infer_is_positive=True, force_flip_invariance=True)["prediction_outputs"]
    return out.transpose(1, 2).numpy()  # [B, Q, H] -> [B, H, Q]


def ref_kairos(a, name, X, H):
    model, rates = _kairos_fresh(type(a), zero_rate=True)
    q = _kairos_call(model, X, H)
    del model
    return q, f"fresh load, update_bias_rate 0 (default {sorted(rates)})"


def ref_kairos_default_rate(a, name, X, H):
    model, rates = _kairos_fresh(type(a), zero_rate=False)
    q = _kairos_call(model, X, H)
    del model
    return q, f"fresh load, library default update_bias_rate={sorted(rates)}, first call"


def reference_fn(name):
    for prefix, fn in (("moirai", ref_moirai), ("chronos", ref_chronos), ("timesfm25", ref_timesfm25),
                       ("timesfm3", ref_timesfm3), ("toto2", ref_toto), ("tirex2", ref_tirex),
                       ("timestral", ref_timestral), ("flowstate", ref_flowstate), ("kairos", ref_kairos)):
        if name.startswith(prefix):
            return fn
    raise KeyError(name)


# --------------------------------------------------------------------------- comparison
def compare(ours: np.ndarray, ref: np.ndarray, labels: list[str]) -> dict:
    T = min(ours.shape[1], ref.shape[1])
    ours, ref = ours[:, :T].astype(np.float64), ref[:, :T].astype(np.float64)
    assert ours.shape == ref.shape, (ours.shape, ref.shape)
    nan_mismatch = int((np.isnan(ours) != np.isnan(ref)).sum())
    d = np.abs(ours - ref)
    d = np.where(np.isnan(ours) & np.isnan(ref), 0.0, d)
    d = np.where(np.isnan(d), np.inf, d)
    scale = float(np.nanmax(np.abs(ref)))
    rows = []
    for i, lab in enumerate(labels):
        rs = float(np.nanmax(np.abs(ref[i]))) if np.isfinite(ref[i]).any() else 0.0
        rd = float(d[i].max())
        j, k = np.unravel_index(int(np.argmax(d[i])), d[i].shape)
        rows.append(dict(row=i, label=lab, max_abs_diff=rd, scale=rs,
                         rel=rd / rs if rs > 0 else (0.0 if rd == 0 else math.inf),
                         worst_step=int(j), worst_q=int(k),
                         n_steps_over_tol=int((d[i].max(-1) > TOL * max(rs, 1e-12)).sum())))
    i, j, k = np.unravel_index(int(np.argmax(d)), d.shape)
    mad = float(d.max())
    return dict(compared_steps=T, max_abs_diff=mad, max_abs_value=scale,
                max_rel_diff=mad / scale if scale > 0 else math.inf,
                worst_row_rel=max(r["rel"] for r in rows),
                worst=dict(row=int(i), step=int(j), q=int(k), ours=float(ours[i, j, k]), ref=float(ref[i, j, k])),
                nan_mismatch=nan_mismatch, rows=rows)


def verdict(res: dict, note: str) -> str:
    ok = res["nan_mismatch"] == 0 and res["worst_row_rel"] <= TOL
    v = "PASS" if ok else "MISMATCH"
    if res.get("informational"):
        v = "info"
    return v + (f" ({note})" if note else "")


def run_model(name: str, X: np.ndarray, labels: list[str]) -> list[dict]:
    t0 = time.time()
    torch.manual_seed(0)
    a = load_adapter(name)
    a.set_task(freq=FREQ, domain=None)
    a.module.float().eval()
    fn = reference_fn(name)
    entries = []
    for H in HORIZONS + EXTRA_HORIZONS.get(name, []):
        t1 = time.time()
        with torch.no_grad():
            ours = a.forward(torch.from_numpy(X), H).float().numpy()
            t_ours = time.time() - t1
            ref, note = fn(a, name, X, H)
        assert ours.shape[0] == len(X) and ours.shape[1] == H and ours.shape[2] == len(a.quantile_levels), ours.shape
        res = compare(ours, np.asarray(ref), labels)
        res.update(model=name, horizon=H, n_series=len(X), note=note,
                   t_adapter_s=round(t_ours, 2), t_total_s=round(time.time() - t1, 2))
        res["verdict"] = verdict(res, note if res["compared_steps"] < H else "")
        entries.append(res)
        print(f"  {name} H={H}: max_abs={res['max_abs_diff']:.3g} scale={res['max_abs_value']:.3g} "
              f"rel={res['max_rel_diff']:.3g} worst_row_rel={res['worst_row_rel']:.3g} -> {res['verdict']} "
              f"[{res['t_total_s']}s]", flush=True)
        if name.startswith("moirai"):
            # Primary reference for Moirai = GIFT-Eval semantics: the library is handed the
            # short series itself (leading NaN padding stripped). The NaN-padded call above
            # is kept as information only (the library then attends to unobserved zeros).
            with torch.no_grad():
                ref2, note2 = ref_moirai_stripped(a, name, X, H)
            r2 = compare(ours, ref2, labels)
            r2.update(model=name, horizon=H, n_series=len(X), note=note2)
            r2["verdict"] = verdict(r2, "")
            entries[-1].update(model=f"{name} vs NaN-padded call", informational=True,
                               verdict="info (library given the NaN-padded window)")
            entries.append(r2)
            print(f"  {name} H={H} vs stripped: worst_row_rel={r2['worst_row_rel']:.3g}", flush=True)
        if name.startswith("kairos"):
            t1 = time.time()
            with torch.no_grad():
                ref2, note2 = ref_kairos_default_rate(a, name, X, H)
            r2 = compare(ours, ref2, labels)
            r2.update(model=f"{name} vs default bias rate", horizon=H, n_series=len(X), note=note2,
                      informational=True, t_total_s=round(time.time() - t1, 2))
            r2["verdict"] = "info (library default update_bias_rate, one call on a fresh load)"
            entries.append(r2)
            print(f"  {name} H={H} vs default rate: max_abs={r2['max_abs_diff']:.3g} "
                  f"rel={r2['max_rel_diff']:.3g} worst_row_rel={r2['worst_row_rel']:.3g}", flush=True)
    for e in entries:
        e["t_model_s"] = round(time.time() - t0, 1)
    del a
    _TFM3.clear()
    _TOTO.clear()
    gc.collect()
    return entries


def fmt(x: float) -> str:
    return "inf" if not math.isfinite(x) else f"{x:.3g}"


def write_md(entries: list[dict], labels: list[str], path: Path, runtime: float | None) -> None:
    lines = [
        "# Gate C4: zero-shot parity, adapter `forward` vs library predict path",
        "",
        "CPU, fp32, eval, no_grad. Inputs: 8 contexts of length 512 (rows below). "
        "max_rel_diff = max_abs_diff / max_abs_value over the whole [8, H, Q] output; "
        "worst_row_rel = max over rows of (row max_abs_diff / row max |ref|), which is what the "
        f"verdict uses (PASS if <= {TOL:g} and no NaN mismatch). Generated by `scripts/check_zs_parity.py`.",
        "",
        "Rows: " + "; ".join(f"{i}: {lab}" for i, lab in enumerate(labels)),
        "",
        "| model | horizon | n_series | max_abs_diff | max_abs_value (scale) | max_rel_diff | worst_row_rel | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        if "error" in e:
            lines.append(f"| {e['model']} | {e.get('horizon', '')} | | | | | | ERROR: {e['error']} |")
            continue
        lines.append(
            f"| {e['model']} | {e['horizon']} | {e['n_series']} | {fmt(e['max_abs_diff'])} | "
            f"{fmt(e['max_abs_value'])} | {fmt(e['max_rel_diff'])} | {fmt(e['worst_row_rel'])} | {e['verdict']} |"
        )
    bad = [e for e in entries if "error" not in e and e["verdict"].startswith("MISMATCH")]
    if bad:
        lines += ["", "## Mismatch details (rows over tolerance)", ""]
        for e in bad:
            lines.append(f"**{e['model']} H={e['horizon']}** (worst at row {e['worst']['row']}, step "
                         f"{e['worst']['step']}, quantile idx {e['worst']['q']}: ours {e['worst']['ours']:.6g} "
                         f"vs ref {e['worst']['ref']:.6g})")
            for r in e["rows"]:
                if r["rel"] > TOL:
                    lines.append(f"- row {r['row']} ({r['label']}): max_abs {fmt(r['max_abs_diff'])}, scale "
                                 f"{fmt(r['scale'])}, rel {fmt(r['rel'])}, first-over-tol steps: "
                                 f"{r['n_steps_over_tol']}, worst step {r['worst_step']} q{r['worst_q']}")
            lines.append("")
    if runtime is not None:
        lines += ["", f"Last run wall time: {runtime:.0f} s."]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", default=",".join(ALL_MODELS), help="comma-separated registry names")
    p.add_argument("--fresh", action="store_true", help="drop entries of models not run from the JSON")
    args = p.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        adapter_class(m)  # validate names early

    torch.set_grad_enabled(True)
    X, labels = build_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jpath, mpath = OUT_DIR / "c4_parity.json", OUT_DIR / "c4_parity.md"
    old = {}
    if jpath.exists() and not args.fresh:
        for e in json.loads(jpath.read_text()).get("entries", []):
            old.setdefault(e["model"].split(" vs ")[0], []).append(e)

    t0 = time.time()
    for name in models:
        print(f"[{name}]", flush=True)
        try:
            old[name] = run_model(name, X, labels)
        except Exception as exc:  # keep going; record the failure
            traceback.print_exc()
            old[name] = [dict(model=name, error=f"{type(exc).__name__}: {exc}"[:300])]
            gc.collect()
    runtime = time.time() - t0

    order = {m: i for i, m in enumerate(ALL_MODELS)}
    entries = [e for m in sorted(old, key=lambda m: order.get(m, 999)) for e in old[m]]
    jpath.write_text(json.dumps(dict(tolerance=TOL, rows=labels, models_run=models,
                                     runtime_s=round(runtime, 1), entries=entries), indent=1))
    write_md(entries, labels, mpath, runtime)
    print(f"wrote {jpath} and {mpath} ({runtime:.0f} s)")


if __name__ == "__main__":
    sys.exit(main())
