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
from tsfm_adapt.finetune.frozen_windows import KeyedSampler, WindowSource, zs_l1_ids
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
    assert P.micro_batch("chronos2-28m", "full", 2048) == (32, 128)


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
    ids = zs_l1_ids(fd)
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
    f = np.load(d / "forecasts" / "test__ft_effect.npy")
    assert f.dtype == np.float16 and f.shape == (6, 9, H)
    sealed = env.results_root / "sealed" / "unseen_dev" / "forecasts" / "toy-1m" / "toy" / rid / "unseen__ft_effect.npy"
    assert np.load(sealed).shape == (2, 9, H)
    idx = np.load(d / "sampled_idx.npy")
    assert idx.dtype == np.int32 and idx.shape == (rec["steps_run"], 32)
    assert (d / "adapter.safetensors").exists() and not (d / "delta_w.safetensors").exists()
    done = out.read_done(d)
    assert str(sealed) in done["sealed_outputs"] and "forecasts/test__ft_effect.npy" in done["outputs"]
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
    from tsfm_adapt.finetune.run import execute_run

    monkeypatch.setattr(P, "PART2_MODELS", ("toy-1m",))
    monkeypatch.setattr(P, "DW_BUDGETS", (64,))
    spec = rs.CellSpec("toy-1m", "toy", "full", 64).sweep_runs()[3]
    o = execute_run(spec, env)
    d = out.run_dir(env.results_root, spec)
    from safetensors.torch import load_file

    dw = load_file(str(d / "delta_w.safetensors"))
    assert set(dw) == {"body.weight", "body.bias", "head.weight", "head.bias"}
    assert any(float(v.abs().max()) > 0 for v in dw.values())
    assert o.record["buffers_equal_base"] is True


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
    assert {p.name for p in root.iterdir()} == {"test__ft_effect.npy", "unseen__ft_effect.npy"}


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


def test_d14_checkpoints_behind_flag(env, monkeypatch, tmp_path):
    import tsfm_adapt.finetune.run as run_mod

    csv = make_frozen(tmp_path / "nas4k", budgets="4096")
    run_mod._DATASET_CACHE.clear()
    env.nas_root, env.datasets_csv = tmp_path / "nas4k", csv
    monkeypatch.setattr(P, "MATCHED_TIER", ("toy-1m",))
    env.schedule_override = {"step_cap": 60, "eval_every": 25, "patience": 10}
    spec = rs.CellSpec("toy-1m", "toy", "lora", 4096).sweep_runs()[0]
    run_mod.execute_run(spec, env)
    assert not (out.run_dir(env.results_root, spec) / "ckpts").exists()  # flag off by default
    env.save_d14, env.results_root = True, tmp_path / "r_d14"
    run_mod.execute_run(spec, env)
    d = out.run_dir(env.results_root, spec)
    assert sorted(p.name for p in (d / "ckpts").iterdir()) == ["step25.safetensors", "step50.safetensors"]
    assert "ckpts/step25.safetensors" in out.read_done(d)["outputs"]


def test_oom_fails_run_without_adapting_or_leftovers(env, monkeypatch):
    import tsfm_adapt.finetune.run as run_mod

    def boom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    monkeypatch.setattr(run_mod, "train_loop", boom)
    spec = rs.CellSpec("toy-1m", "toy", "full", 64).sweep_runs()[0]
    o = run_mod.execute_run(spec, env)
    assert o.outcome == "failed" and "out of memory" in o.error
    assert not out.run_dir(env.results_root, spec).exists() and not list(env.results_root.rglob("*.tmp-*"))
    assert (env.status_root / "attempts" / spec.run_id / "attempt-1.json").exists()  # the attempt counts
