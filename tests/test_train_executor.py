"""CPU tests for the v6.2 train path: protocol (F1), seeding (F2), failure rules (F3), cell executor and
run outputs (F4-F6), heartbeats. A tiny linear adapter on a toy frozen dataset stands in for a TSFM."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tsfm_adapt.contracts import outputs as out
from tsfm_adapt.contracts import runspec as rs
from tsfm_adapt.contracts import seeding as sk
from tsfm_adapt.contracts import status as st
from tsfm_adapt.contracts import tables as tb
from tsfm_adapt.finetune import protocol as P
from tsfm_adapt.finetune import selection as S
from tsfm_adapt.contracts import sidecar as sc
from tsfm_adapt.finetune.frozen_windows import KeyedSampler, WindowSource
from tsfm_adapt.finetune.heartbeat import Heartbeat
from tsfm_adapt.models.base import ForecastAdapter

H, C = 4, 8
DECILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


# ------------------------------------------------------------------------------------------ fixtures
class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(C, 16)
        self.head = nn.Linear(16, H * 9)
        self.register_buffer("scale_buf", torch.ones(1))


class ToyAdapter(ForecastAdapter):
    name = "toy-1m"
    hf_id = "toy/toy"
    quantile_levels = DECILES
    patch_size = 1
    head_definition = "head"
    nan_in_bf16 = False     # non-finite training loss under bf16 autocast (fp32 fallback test)
    nan_always = False      # non-finite always (fallback recurs -> diverged)
    drift_val = False       # validation loss explodes after step 0 (1.5x rule test)

    def _load(self):
        torch.manual_seed(1234)  # "pretrained" weights: fixed
        self._evals = 0
        return _Net()

    def forward(self, context, horizon):
        x = torch.nan_to_num(context, 0.0)
        s = x.abs().mean(1, keepdim=True).clamp(min=1e-3)
        h = torch.relu(self.module.body(x / s))
        q = self.module.head(h).view(-1, H, 9) * s.unsqueeze(-1) + (x[:, -1:] ).unsqueeze(-1)
        if self.drift_val and not self.module.training:
            self._evals += 1
            if self._evals > 1:
                q = q + 1e4
        return q[:, :horizon]

    def forward_train(self, context, target, horizon):
        q = self.forward(context, horizon)
        bf16 = torch.is_autocast_enabled(context.device.type)
        if self.nan_always or (self.nan_in_bf16 and bf16):
            q = q * float("nan")
        return q

    @property
    def head_prefixes(self):
        return ["head."]

    @property
    def lora_targets(self):
        return r"^body$"


def make_frozen(root, role="development", budgets="64;512"):
    """Toy dataset in the frozen-table format: 4 series / 4 entities, unseen entity e3."""
    pdir, fdir = tb.processed_dir(root, "toy"), tb.frozen_dir(root, "toy")
    (fdir / "draws").mkdir(parents=True)
    pdir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    series = [np.abs(10 + np.cumsum(rng.normal(size=60))).astype(np.float32) for _ in range(4)]
    off = np.r_[0, np.cumsum([len(s) for s in series])[:-1]]
    np.save(pdir / "values.npy", np.concatenate(series))
    pd.DataFrame({"series_idx": range(4), "series_id": list("abcd"), "entity_id": ["e0", "e1", "e2", "e3"],
                  "variable": [""] * 4, "offset": off, "length": [60] * 4, "start": [""] * 4,
                  "test_sealed": [False] * 4}).to_parquet(pdir / "series.parquet")
    tb.write_manifest(pdir, "toy", "code", {}, {})
    pd.DataFrame({"series_idx": range(4), "pool_start": 0, "val_start": 44, "test_start": 52, "test_end": 60}
                 ).to_parquet(fdir / "splits.parquet")
    seg = pd.DataFrame({"series_idx": [0, 1, 2], "t0": [4, 4, 4], "n": [37, 37, 37]})  # e3 unseen: no pool
    seg["first_id"] = np.r_[0, np.cumsum(seg.n)[:-1]]
    seg.to_parquet(fdir / "pool_segments.parquet")
    pd.DataFrame({"series_idx": [0, 0, 1, 1, 2, 2], "target_start": [44, 48] * 3,
                  "in_valsub": [True] * 6, "in_sigval": [True] * 6}).to_parquet(fdir / "val_windows.parquet")
    pd.DataFrame({"series_idx": [0, 0, 1, 1, 2, 2, 3, 3], "target_start": [52, 56] * 4,
                  "entity_id": ["e0", "e0", "e1", "e1", "e2", "e2", "e3", "e3"],
                  "group": ["test"] * 6 + ["unseen"] * 2, "in_testsub": [True] * 8,
                  "half": np.zeros(8, np.int8)}).to_parquet(fdir / "test_windows.parquet")
    pd.DataFrame({"entity_id": ["e0", "e1", "e2", "e3"], "n_series": 1, "n_pool_windows_full": 37,
                  "unseen": [False, False, False, True], "in_testsub": True, "half": np.zeros(4, np.int8),
                  "pool_len_tercile": np.zeros(4, np.int8)}).to_parquet(fdir / "entities.parquet")
    for s in tb.DRAW_SEEDS:
        np.save(fdir / "draws" / f"seed{s}.npy", sk.rng(sk.key_budget_draw("toy", s)).choice(111, 111, replace=False))
    tb.write_manifest(fdir, "toy", "code", {}, {"n_pool": 111})
    row = {c: 0 for c in tb.DATASETS_COLUMNS} | {
        "dataset_id": "toy", "display_name": "Toy", "domain": "synthetic", "role": role, "pilot_status": "not_seen",
        "raw_source": "toy", "source_config": "", "freq": "H", "H": H, "C": C, "entity_definition": "series",
        "budgets_run": budgets, "b_eff_64": 64, "b_eff_512": 111, "b_eff_4096": 111, "b_eff_32768": 111,
        "licence": "", "processed_sha256": "", "frozen_sha256": ""}
    pd.DataFrame([row]).to_csv(root / "datasets.csv", index=False)
    return root / "datasets.csv"


@pytest.fixture
def env(tmp_path, monkeypatch):
    import tsfm_adapt.finetune.run as run_mod
    import tsfm_adapt.models as models

    csv = make_frozen(tmp_path / "nas")
    run_mod._DATASET_CACHE.clear()
    monkeypatch.setattr(models, "adapter_class", lambda name: ToyAdapter)
    monkeypatch.setattr(models, "load_adapter", lambda name, device="cpu", **kw: ToyAdapter(device))
    monkeypatch.setattr(P, "lr_centre", lambda model, method: 1e-3)
    ToyAdapter.nan_in_bf16 = ToyAdapter.nan_always = ToyAdapter.drift_val = False
    ctx = run_mod.ExecContext(results_root=tmp_path / "results", device="cpu", status_root=tmp_path / "status",
                              nas_root=tmp_path / "nas", datasets_csv=csv, cluster="test", code_hash="g" * 40,
                              local_root=tmp_path / "local",
                              schedule_override={"step_cap": 30, "patience": 2, "eval_every": 10})
    return ctx


# ------------------------------------------------------------------------------------------ F1 / F2
def test_schedule_matches_protocol_rows():
    s64 = P.Schedule.for_budget(64)
    assert s64.step_cap == 2000 and s64.patience == 6
    assert s64.eval_steps()[:8] == [0, 2, 5, 10, 15, 20, 25, 50]
    assert not s64.counts_for_patience(5) and s64.counts_for_patience(25)
    assert P.Schedule.for_budget(512).eval_steps()[:6] == [0, 5, 10, 15, 20, 25]
    s4k = P.Schedule.for_budget(4096)
    assert s4k.eval_steps()[:3] == [0, 25, 50] and s4k.eval_steps()[-1] == 2000
    assert P.Schedule.for_budget(32768).step_cap == 5000
    assert P.Schedule.for_budget(32768) is not None and rs.PROTOCOL_ROWS[4096]["lr_mults"] == ("m0.25", "m1", "m4")


def test_lr_and_precision_rules():
    assert P.lr_for("chronos2-28m", "lora", "m4") == pytest.approx(4 * P.lr_centre("chronos2-28m", "lora"))
    assert all(P.lr_centre("chronos2-synth", m) > 0 for m in ("head", "lora", "full"))  # protocol_lr_extra.yaml
    assert P.cell_precision("flowstate-r1.1", "lora") == "fp32"
    assert P.cell_precision("kairos-23m", "full") == "fp32" and P.cell_precision("kairos-23m", "lora") == "bf16"
    assert P.micro_batch("chronos2-28m", "full", 2048) == 32  # M10: 32 everywhere
    assert P.eval_batch("chronos2-28m", 2048) == 256 and P.eval_batch("flowstate-r1.1", 512) == 32  # probe (fp32 value)
    assert P.eval_batch("kairos-23m", 2048) == 1024  # Denali gates probe (apply-eval, 12-18)


def test_sampler_keyed_and_with_replacement(tmp_path):
    ids = np.arange(100, 164)
    k = sk.key_train("m", "d", "full", 64, "m1", 0)
    a, b = KeyedSampler(ids, k), KeyedSampler(ids, k)
    sa = np.stack([a.next() for _ in range(50)])
    sb = np.stack([b.next() for _ in range(50)])
    assert np.array_equal(sa, sb) and np.isin(sa, ids).all()
    assert (np.array([len(set(r)) for r in sa]) < 32).any()  # with replacement
    c = KeyedSampler(ids, sk.key_train("m", "d", "full", 64, "m1", 1))
    assert not np.array_equal(sa[:5], np.stack([c.next() for _ in range(5)]))  # seed changes the stream
    assert np.array_equal(a.sampled_idx(), sa)


def test_window_source_matches_loader(env):
    fd = tb.FrozenDataset.open("toy", nas_root=env.nas_root, datasets_csv=env.datasets_csv)
    src = WindowSource(fd, C)
    s, t = fd.pool_windows(np.array([0, 5, 40, 110]))
    ctx, y = src.batch(s, t)
    for i in range(4):
        np.testing.assert_array_equal(ctx[i], fd.context(s[i], t[i]))
        np.testing.assert_array_equal(y[i], fd.target(s[i], t[i]))
    ids = fd.zs_l1_ids()
    assert (np.diff(ids) > 0).all() and len(ids) == 111  # largest run budget 512 -> b_eff 111 = whole pool


# ------------------------------------------------------------------------------------------ selection
def test_select_lr_and_ties():
    rows = [{"lr_mult": "m0.25", "diverged": False, "ft_effect_val_loss": 1.0},
            {"lr_mult": "m1", "diverged": False, "ft_effect_val_loss": 1.0},
            {"lr_mult": "m4", "diverged": True, "ft_effect_val_loss": 0.1}]
    assert S.select_lr(rows) == "m0.25"
    assert S.select_lr([dict(r, diverged=True) for r in rows]) is None
    assert S.select_method({"full": {"lr_mult": "m1", "seed_val_losses": [1.0, 1.0]},
                            "head": {"lr_mult": "m1", "seed_val_losses": [1.0, 1.0]}}) == "head"
    ok, bad = {"diverged": False, "ft_effect_val_loss": 1.0}, {"diverged": True, "ft_effect_val_loss": math.nan}
    assert S.replacements_needed([ok, ok]) == 0
    assert S.replacements_needed([ok, bad]) == 1 and S.replacements_needed([bad, bad]) == 2
    assert S.replacements_needed([bad, bad, bad, bad]) == 0  # both replacements used
    assert S.failed_pairs([{"model": "m", "method": "full", "dataset": d, "all_lrs_diverged": d in "ab"}
                           for d in "abcd"]) == {("m", "full")}


def test_selection_sees_validation_only():
    rec = {"spec": {"lr_mult": "m1"}, "status": "ok", "ft_effect_val_loss": 0.5, "anything_else": 1}
    assert set(S.val_row(rec)) == set(S.VAL_FIELDS)


# ------------------------------------------------------------------------------------------ executor
def test_cell_end_to_end(env):
    from tsfm_adapt.finetune.cell import execute_cell

    cell = rs.CellSpec("toy-1m", "toy", "lora", 64)
    res = execute_cell(cell, env)
    assert res.status == "complete", res
    assert res.selected_lr in rs.PROTOCOL_ROWS[64]["lr_mults"]
    assert len(res.runs) == 2 + 4 + 2 and set(res.runs.values()) == {"done"}
    rid = cell.sweep_runs()[0].run_id
    d = out.run_dir(env.results_root, cell.sweep_runs()[0])
    rec = json.loads((d / "record.json").read_text())
    out.check_record(rec)
    assert rec["status"] == "ok" and rec["steps_run"] <= 30 and rec["ft_effect_step"] > 0
    assert [h[0] for h in rec["val_history"]][:4] == [0, 2, 5, 10]  # early evals at 64
    z, s_w = out.load_forecast_scaled(d / "forecasts" / "test__ft_effect.npy")  # M10: q / s_w + s_w
    assert z.dtype == np.float16 and z.shape == (6, 9, H) and s_w.dtype == np.float32 and s_w.shape == (6,)
    assert float(np.abs(z).max()) <= 1.0
    sealed = env.results_root / "sealed" / "unseen_dev" / "forecasts" / "toy-1m" / "toy" / rid / "unseen__ft_effect.npy"
    assert out.load_forecast(sealed).shape == (2, 9, H) and out.scale_path(sealed).exists()
    idx = np.load(d / "sampled_idx.npy")
    assert idx.dtype == np.int32 and idx.shape == (rec["steps_run"], 32)
    assert not list(env.results_root.joinpath("runs").rglob("*.safetensors"))  # M10: never in run dirs
    done = out.read_done(d)
    assert str(sealed) in done["sealed_outputs"] and str(out.scale_path(sealed)) in done["sealed_outputs"]
    assert {"forecasts/test__ft_effect.npy", "forecasts/test__ft_effect.scale.npy"} <= set(done["outputs"])
    # adapters: selected LR seed 0 and seeds 1-2 on the NAS area, nothing else; staging emptied
    pub = {m["run_id"] for m in sc.index(env.results_root, "adapters")}
    want = {r.run_id for r in [*cell.sweep_runs(), *cell.seed_runs(res.selected_lr)] if r.lr_mult == res.selected_lr}
    assert pub == want and len(pub) == 3 and not list(env.local_root.rglob("*.safetensors"))
    assert not (env.results_root / "deltaw").exists()  # no head-only / LoRA ΔW
    # ZS and L1 ZS
    zd = out.run_dir(env.results_root, rs.zs_run("toy-1m", "toy"))
    assert np.load(zd / "forecasts" / "test__zs.npy").shape == (6, 9, H)
    l1 = out.run_dir(env.results_root, rs.zs_run("toy-1m", "toy", role="zs_l1"))
    assert np.load(l1 / "forecasts" / "draws__zs.npy").shape == (111, 9, H)
    # attempts claimed, then a rerun skips everything
    assert (env.status_root / "attempts" / rid / "attempt-1.json").exists()
    res2 = execute_cell(cell, env)
    assert set(res2.runs.values()) == {"skipped_done"} and res2.selected_lr == res.selected_lr


def test_runs_are_deterministic(env, tmp_path):
    from tsfm_adapt.finetune.run import ExecContext, execute_run

    spec = rs.CellSpec("toy-1m", "toy", "full", 64).sweep_runs()[2]
    execute_run(spec, env)
    env2 = ExecContext(**{**env.__dict__, "results_root": tmp_path / "r2"})
    execute_run(spec, env2)
    a, b = out.read_done(out.run_dir(env.results_root, spec)), out.read_done(out.run_dir(env2.results_root, spec))
    a["outputs"].pop("record.json"), b["outputs"].pop("record.json")
    assert a["outputs"] == b["outputs"]
    s1 = rs.CellSpec("toy-1m", "toy", "full", 64).seed_runs("m1")[0]
    execute_run(s1, env)
    r0 = json.loads((out.run_dir(env.results_root, spec) / "record.json").read_text())
    r1 = json.loads((out.run_dir(env.results_root, s1) / "record.json").read_text())
    assert r0["train_ids_sha256"] != r1["train_ids_sha256"] and r0["sampled_idx_sha256"] != r1["sampled_idx_sha256"]


def test_fp32_fallback_at_seed0_stops_cell(env):
    from tsfm_adapt.finetune.cell import execute_cell

    ToyAdapter.nan_in_bf16 = True
    cell = rs.CellSpec("toy-1m", "toy", "full", 64)
    res = execute_cell(cell, env)
    assert res.status == "fp32_fallback"
    assert [c["precision"] for c in res.fp32_followup] == ["fp32", "fp32"]
    assert {c["budget"] for c in res.fp32_followup} == {64, 512}
    rec = json.loads((out.run_dir(env.results_root, cell.sweep_runs()[0]) / "record.json").read_text())
    assert rec["fp32_fallback"] and rec["precision"] == "fp32" and rec["status"] == "ok"
    assert res.runs[cell.sweep_runs()[0].run_id] == "fp32_fallback"
    # M10: the triple is marked superseded; bf16 training runs of it are superseded, ZS never
    triples = sc.fp32_triples(env.results_root)
    assert triples == {("toy-1m", "toy", "full")}
    m = json.loads(sc.superseded_path(env.results_root, "toy-1m", "toy", "full").read_text())
    assert m["trigger_run_id"] == cell.sweep_runs()[0].run_id and m["budgets_affected"] == [64, 512]
    assert sc.is_superseded(cell.sweep_runs()[1], triples) and not sc.is_superseded(rs.zs_run("toy-1m", "toy"), triples)
    assert not list(env.local_root.rglob("*.safetensors")) and not (env.results_root / "adapters").exists()
    # the fp32 cell completes (fp32 runs never see the bf16 NaN)
    res32 = execute_cell(cell.as_fp32(), env)
    assert res32.status == "complete"


def test_nonfinite_recurs_is_diverged_and_all_diverged(env):
    from tsfm_adapt.finetune.cell import execute_cell

    ToyAdapter.nan_always = True
    res = execute_cell(rs.CellSpec("toy-1m", "toy", "head", 64, "fp32"), env)
    assert res.status == "all_diverged"
    rec = json.loads((out.run_dir(env.results_root, rs.CellSpec("toy-1m", "toy", "head", 64, "fp32").sweep_runs()[0])
                      / "record.json").read_text())
    assert rec["status"] == "diverged" and "non-finite" in rec["divergence_reason"]


def test_val_rule_1p5x(env):
    from tsfm_adapt.finetune.run import execute_run

    ToyAdapter.drift_val = True
    env.schedule_override = {"step_cap": 200, "patience": 50, "eval_every": 10}
    spec = rs.CellSpec("toy-1m", "toy", "head", 512).sweep_runs()[0]
    o = execute_run(spec, env)
    assert o.outcome == "diverged" and "1.5" in o.record["divergence_reason"]
    assert o.record["steps_run"] == 15  # evals at 5, 10, 15 are the 3 consecutive ones


def test_replacement_seeds(env, monkeypatch):
    import tsfm_adapt.finetune.cell as cell_mod

    real = cell_mod.execute_run

    def fake(spec, ctx):
        o = real(spec, ctx)
        if spec.role == "seed" and spec.seed == 2:
            o.record = dict(o.record, status="diverged")
        return o

    monkeypatch.setattr(cell_mod, "execute_run", fake)
    res = cell_mod.execute_cell(rs.CellSpec("toy-1m", "toy", "lora", 64), env)
    assert res.status == "complete" and res.replacements == 1
    assert any(r.endswith("__s3__bf16") for r in res.runs)


def test_forced_fp32_pair_runs_as_fp32(env, monkeypatch):
    from tsfm_adapt.finetune.cell import execute_cell

    monkeypatch.setattr(P, "FP32_METHODS", {("toy-1m", "full")})
    res = execute_cell(rs.CellSpec("toy-1m", "toy", "full", 64), env)
    assert res.cell_id.endswith("__fp32") and all(r.endswith("__fp32") for r in res.runs if "__zs_l1__" not in r)


def test_delta_w_and_buffers(env, monkeypatch):
    from safetensors.torch import load_file

    from tsfm_adapt.finetune.cell import execute_cell

    monkeypatch.setattr(sc, "PART2_MODELS", ("toy-1m",))
    monkeypatch.setattr(sc, "DELTAW_BUDGETS", (64,))
    cell = rs.CellSpec("toy-1m", "toy", "full", 64)
    res = execute_cell(cell, env)
    assert res.status == "complete"
    pub = {m["run_id"]: m for m in sc.index(env.results_root, "deltaw")}
    assert set(pub) == {r.run_id for r in [*cell.sweep_runs(), *cell.seed_runs(res.selected_lr)]
                        if r.lr_mult == res.selected_lr}
    spec = next(r for r in cell.sweep_runs() if r.lr_mult == res.selected_lr)
    f = sc.area_dir(env.results_root, "deltaw", spec) / "delta_w.safetensors"
    assert sc.safetensors_dtypes(f) == {"F32"}
    dw = load_file(str(f))
    assert set(dw) == {"body.weight", "body.bias", "head.weight", "head.bias"}
    assert any(float(v.abs().max()) > 0 for v in dw.values())
    rec = json.loads((out.run_dir(env.results_root, spec) / "record.json").read_text())
    assert rec["buffers_equal_base"] is True and rec["sidecar_staged"] == ["deltaw"]
    assert not (env.results_root / "adapters").exists()  # full FT: no adapter file
    assert not list(env.local_root.rglob("*.safetensors"))


def test_lost_staging_reruns_and_publishes(env, monkeypatch):
    """Selected seed-0 file missing at publish (task moved node): deterministic rerun, checked against DONE."""
    import tsfm_adapt.finetune.run as run_mod

    spec = rs.CellSpec("toy-1m", "toy", "lora", 64).sweep_runs()[1]
    o = run_mod.execute_run(spec, env)
    assert o.outcome == "done" and sc.staged_file(env.local_root, "adapters", spec).exists()
    keep = sc.staged_file(env.local_root, "adapters", spec).read_bytes()
    sc.discard_staged(env.local_root, spec)
    r = run_mod.publish_sidecars(spec, env, spec.lr_mult)
    assert r == {"adapters": "published"}
    assert (sc.area_dir(env.results_root, "adapters", spec) / "adapter.safetensors").read_bytes() == keep
    assert not (env.local_root / "rerun").exists() or not list((env.local_root / "rerun").iterdir())
    assert run_mod.publish_sidecars(spec, env, spec.lr_mult) == {"adapters": "already_published"}
    with pytest.raises(ValueError):  # an unselected LR is never published
        sc.publish_sidecar(env.local_root, env.results_root, "adapters", spec, "development", "m4",
                           out.read_done(out.run_dir(env.results_root, spec)), "test", "j", 1)


def test_forecast_store_no_float16_overflow(tmp_path):
    """M10: values far beyond float16 range (1.75% of m4_hourly before) round-trip within 2^-11 s_w."""
    import types

    import tsfm_adapt.finetune.run as run_mod

    rng = np.random.default_rng(0)
    q = (rng.standard_normal((5, H, 9)) * 1e6).astype(np.float32)  # [n, H, Q]
    fd = types.SimpleNamespace(row={"role": "development"})
    spec = rs.CellSpec("toy-1m", "toy", "head", 64).sweep_runs()[0]
    _, local, info = run_mod._store(q, "test", "ft_effect", fd, None, spec, tmp_path)
    assert set(local) == {"forecasts/test__ft_effect.npy", "forecasts/test__ft_effect.scale.npy"}
    back = out.load_forecast(tmp_path / "forecasts" / "test__ft_effect.npy")
    ref = q.transpose(0, 2, 1)
    s_w = np.abs(ref).reshape(5, -1).max(1)
    assert np.isfinite(back).all() and info["nonfinite"] == 0
    assert (np.abs(back - ref) <= 2.0 ** -11 * s_w[:, None, None] * 1.001).all()


def test_flowstate_scale_factor_every_dataset():
    """M10: every datasets.csv frequency maps to a FlowState scale factor (S: pilot's 24/60)."""
    import csv

    from tsfm_adapt.finetune.run import task_kwargs
    from tsfm_adapt.settings import REPO_ROOT

    gff = pytest.importorskip("tsfm_public.models.flowstate.utils.utils").get_fixed_factor
    rows = list(csv.DictReader(open(REPO_ROOT / "data" / "datasets.csv")))
    assert rows
    for r in rows:
        k = task_kwargs(r)
        sf = k.get("scale_factor") or gff(k["freq"], k["domain"])
        assert sf > 0, r["dataset_id"]
        if r["freq"] == "S":
            assert sf == pytest.approx(24 / 60)
        if r["freq"] == "3T":
            assert sf == pytest.approx(gff("3T"))
    with pytest.raises(KeyError):
        task_kwargs({"dataset_id": "x", "freq": "S", "source_config": "128 Hz"})


def test_holdout_seals_every_group(tmp_path, env):
    import tsfm_adapt.finetune.run as run_mod

    csv = make_frozen(tmp_path / "nas_h", role="holdout", budgets="4096")
    run_mod._DATASET_CACHE.clear()
    env.nas_root, env.datasets_csv = tmp_path / "nas_h", csv
    spec = rs.CellSpec("toy-1m", "toy", "head", 4096).sweep_runs()[0]
    o = run_mod.execute_run(spec, env)
    assert o.outcome == "done"
    d = out.run_dir(env.results_root, spec)
    assert not (d / "forecasts").exists()
    root = env.results_root / "sealed" / "holdout" / "forecasts" / "toy-1m" / "toy" / spec.run_id
    assert {p.name for p in root.iterdir()} == {"test__ft_effect.npy", "unseen__ft_effect.npy",
                                                "test__ft_effect.scale.npy", "unseen__ft_effect.scale.npy"}


def test_failed_run_leaves_cell_incomplete(env, monkeypatch):
    from tsfm_adapt.finetune.cell import execute_cell

    monkeypatch.setattr(P, "lr_centre", lambda m, k: (_ for _ in ()).throw(KeyError("no lr")))
    res = execute_cell(rs.CellSpec("toy-1m", "toy", "lora", 64), env)
    assert res.status == "incomplete" and "failed" in res.runs.values() and res.errors
    assert not list(env.results_root.rglob("*.tmp-*"))  # failed runs leave no temp dirs


def test_attempts_exhausted(env):
    from tsfm_adapt.finetune.run import execute_run

    spec = rs.CellSpec("toy-1m", "toy", "lora", 64).sweep_runs()[0]
    for _ in range(st.MAX_ATTEMPTS):
        st.claim_attempt(env.status_root, spec.run_id, {})
    assert execute_run(spec, env).outcome == "attempts_exhausted"


def test_gc_between_runs(env, monkeypatch):
    """Each run ends with a cyclic GC (memory held across runs, grid 12-17), also after a failure."""
    from tsfm_adapt.finetune import run as R

    calls = []
    monkeypatch.setattr(R.gc, "collect", lambda *a: calls.append(1) or 0)
    spec = rs.CellSpec("toy-1m", "toy", "lora", 64).sweep_runs()[0]
    R.execute_run(spec, env)
    assert calls
    calls.clear()
    monkeypatch.setattr(R, "_prepare", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
    assert R.execute_run(spec, env).outcome == "failed" and calls


def test_zs_attempts_held_by_concurrent_cells(env, monkeypatch):
    """Shared ZS run whose attempts are held by concurrent cells: wait for their DONE -> skipped_done."""
    import dataclasses
    from tsfm_adapt.finetune import run as R

    spec = rs.zs_run("toy-1m", "toy")
    for _ in range(st.MAX_ATTEMPTS):
        st.claim_attempt(env.status_root, spec.run_id, {})
    other = dataclasses.replace(env, claim_attempts=False)
    monkeypatch.setattr(R, "ZS_CLAIM_POLL_S", 0.0)
    monkeypatch.setattr(R.time, "sleep", lambda s: R.execute_run(spec, other))  # the other cell publishes
    assert R.execute_run(spec, env).outcome == "skipped_done"
    monkeypatch.setattr(R, "ZS_CLAIM_WAIT_S", 0.0)
    spec2 = rs.zs_run("toy-1m", "toy", role="zs_l1")
    for _ in range(st.MAX_ATTEMPTS):
        st.claim_attempt(env.status_root, spec2.run_id, {})
    assert R.execute_run(spec2, env).outcome == "attempts_exhausted"


# ------------------------------------------------------------------------------------------ heartbeat
def test_heartbeat_throttle_and_fields(tmp_path):
    t = [0.0]
    hb = Heartbeat(tmp_path, "test", submission="s1", runs_total=3, env={"SLURM_ARRAY_JOB_ID": "7",
                   "SLURM_ARRAY_TASK_ID": "2"}, clock=lambda: t[0])
    assert hb.beat(phase="train", run_id="r", step=1)
    assert not hb.beat(step=2)
    t[0] = 200.0
    assert hb.beat(step=3, last_val_loss=float("nan"))
    rec = json.loads((tmp_path / "heartbeats" / "test" / "7_2.json").read_text())
    assert rec["seq"] == 2 and rec["step"] == 3 and rec["last_val_loss"] is None
    assert st.HEARTBEAT_FIELDS <= set(rec)
    assert hb.beat(run_id="r2")  # run change forces a write
    with pytest.raises(KeyError):
        hb.beat(test_mase=1.0)


def test_heartbeat_written_during_cell(env, tmp_path):
    from tsfm_adapt.finetune.cell import execute_cell

    env.heartbeat = Heartbeat(env.status_root, "test", runs_total=8, env={"SLURM_JOB_ID": "99"})
    execute_cell(rs.CellSpec("toy-1m", "toy", "head", 64), env)
    rec = json.loads((env.status_root / "heartbeats" / "test" / "99.json").read_text())
    assert rec["runs_done"] == 8 and rec["seq"] <= 20  # per run/cell change and run end, not per eval


def test_oom_fails_run_without_adapting_or_leftovers(env, monkeypatch):
    import tsfm_adapt.finetune.run as run_mod

    def boom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    monkeypatch.setattr(run_mod, "train_loop", boom)
    spec = rs.CellSpec("toy-1m", "toy", "full", 64).sweep_runs()[0]
    o = run_mod.execute_run(spec, env)
    assert o.outcome == "failed" and "out of memory" in o.error
    assert not out.run_dir(env.results_root, spec).exists() and not list(env.results_root.rglob("*.tmp-*"))
    assert not list(env.local_root.rglob("*.safetensors"))
    assert (env.status_root / "attempts" / spec.run_id / "attempt-1.json").exists()  # the attempt counts


def test_check_outputs_on_a_cell(env, monkeypatch):
    from tsfm_adapt.finetune.cell import execute_cell
    from tsfm_adapt.finetune.check_outputs import check_root
    from tsfm_adapt.finetune.heartbeat import Heartbeat

    monkeypatch.setattr(sc, "PART2_MODELS", ("toy-1m",))
    monkeypatch.setattr(sc, "DELTAW_BUDGETS", (64,))
    env.heartbeat = Heartbeat(env.status_root, "test", runs_total=10, env={"SLURM_JOB_ID": "1"})
    reps = [execute_cell(rs.CellSpec("toy-1m", "toy", m, 64), env).to_dict() for m in ("head", "full")]
    r = check_root(env.results_root, env.local_root, env.status_root, reps, env.nas_root, env.datasets_csv)
    assert r["n_issues"] == 0, r["issues"]
    assert r["n_sidecars"] == 6 and r["n_heartbeats"] >= 1 and r["n_forecast_files"] > 10
    # a tampered forecast is caught
    f = next((env.results_root / "runs").rglob("test__ft_effect.npy"))
    f.write_bytes(f.read_bytes()[:-2] + b"\x00\x7c")  # last value -> float16 inf
    r = check_root(env.results_root, env.local_root, None, reps, env.nas_root, env.datasets_csv)
    assert any("DONE hashes" in i for i in r["issues"]) and any("inf" in i for i in r["issues"])
