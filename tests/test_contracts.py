"""Unit tests for the step-0 contracts (docs/CONTRACTS.md). CPU only, no NAS access."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsfm_adapt import settings as st
from tsfm_adapt.contracts import SCHEMA_VERSION, outputs as out, runspec as rs, seeding as sk, sidecar as sc, status as ss, tables as tb
from tsfm_adapt.contracts.hashing import canonical_json, config_hash


# ---------------------------------------------------------------- §1 settings
def test_env_expansion_and_precedence(tmp_path):
    f = tmp_path / "x.env"
    f.write_text("# c\nA=${A:-/a}\nB=${B:-${A}/b}\nexport C=\"$B/c\"\nD=${UNSET:-}\n")
    assert st.parse_env_file(f, {}) == {"A": "/a", "B": "/a/b", "C": "/a/b/c", "D": ""}
    assert st.parse_env_file(f, {"A": "/z"})["C"] == "/z/b/c"  # process env wins, and propagates


@pytest.mark.parametrize("cluster", st.CLUSTERS)
def test_cluster_env_files(cluster):
    s = st.load_settings(cluster, environ={"USER": "u"})
    for k in ("NAS_ROOT", "LOCAL_SCRATCH", "CACHE_ROOT", "HF_HOME", "GIFT_EVAL", "GIFT_DATASET_PROPERTIES",
              "GIFT_RESULTS", "TSFM_DATA", "MITBIH_RAW", "TSFM_SLURM_PARTITION"):
        assert k in s.values, k
    assert s.nas.root == Path("/extra/datalab_scratch0/ctadler/tsfm-adapt")
    assert str(s.gift_eval).startswith(str(s.nas.root))  # data comes from the NAS on both clusters
    assert "${" not in "".join(s.values.values())
    if cluster == "denali":
        assert s.values["TSFM_SLURM_EXCLUDE"] == "denali-[11-16]" and s.values["TSFM_SLURM_QOS"] == "normal"
        assert str(s.hf_home).startswith(str(s.nas.root))


def test_cluster_env_files_source_in_bash():
    import subprocess

    for c in st.CLUSTERS:
        r = subprocess.run(["bash", "-c", f'set -a; . "{st.CLUSTER_DIR}/{c}.env"; set +a; echo "$GIFT_EVAL|$HF_HOME"'],
                           capture_output=True, text=True, check=True, env={"USER": "u", "PATH": os.environ["PATH"]})
        s = st.load_settings(c, environ={"USER": "u"})
        assert r.stdout.strip() == f"{s.values['GIFT_EVAL']}|{s.values['HF_HOME']}"


def test_detect_cluster():
    assert st.detect_cluster({}, "markov-2.ics.uci.edu") == "markov2"
    assert st.detect_cluster({}, "denali-3") == "denali"
    assert st.detect_cluster({"TSFM_CLUSTER": "denali"}, "markov-2") == "denali"
    with pytest.raises(RuntimeError):
        st.detect_cluster({}, "laptop")


def test_nas_layout(tmp_path):
    n = st.NasLayout(tmp_path)
    n.create()
    for p in (n.raw, n.processed, n.frozen, n.hf_cache, n.releases, n.envs, n.jobs, n.runs,
              n.sealed_unseen_dev, n.sealed_holdout, n.status):
        assert p.is_dir() and tmp_path in p.parents


def test_no_hardcoded_paths_in_src():
    root = st.REPO_ROOT / "src"
    hits = [str(p) for p in root.rglob("*.py")
            if any(s in p.read_text() for s in ("/srv/disk00/", "/scratch/ctadler", "/extra/datalab"))]
    assert hits == []


# ---------------------------------------------------------------- §3.3 seeding
def test_seed_rule():
    k = "electricity_h|budget|1"
    assert sk.seed_from_key(k) == int(hashlib.sha256(k.encode()).hexdigest()[:16], 16)
    assert sk.seed32(k) < 2**32
    assert sk.seed_from_key("a") != sk.seed_from_key("b")


def test_keys_exact():
    assert sk.key_budget_draw("m5", 2) == "m5|budget|2"
    assert sk.key_testsub("m5") == "m5|testsub"
    assert sk.key_train("toto2-4m", "m5", "lora", 4096, "m0.25", 1) == "toto2-4m|m5|lora|4096|m0.25|1|train"
    assert sk.key_init("toto2-4m", "m5", "lora", 4096, "m0.25", 1) == "toto2-4m|m5|lora|4096|m0.25|1|init"
    assert sk.key_lrrange("toto2-4m", "full", "m5") == "toto2-4m|full|m5|lrrange"
    assert sk.key_setest("toto2-4m", "m5", "full", 512) == "toto2-4m|m5|full|512|setest"
    assert sk.lr_label(1 / 16) == "m0.0625" and sk.lr_label(4) == "m4"
    with pytest.raises(ValueError):
        sk.key_train("a", "b", "lora", 64, "1.0", 0)  # index/float instead of a label
    with pytest.raises(ValueError):
        sk.key_valsub("a|b")


# ---------------------------------------------------------------- §3 run spec
def test_protocol_rows_match_m1():
    P = rs.PROTOCOL_ROWS
    assert P[64]["lr_mults"] == P[512]["lr_mults"] == ("m0.0625", "m0.25", "m1", "m4")
    assert P[4096]["lr_mults"] == P[32768]["lr_mults"] == ("m0.25", "m1", "m4")
    assert [P[b]["step_cap"] for b in (64, 512, 4096, 32768)] == [2000, 2000, 2000, 5000]
    assert all(P[b]["patience"] == 6 and P[b]["eval_every"] == 25 for b in P)
    assert P[64]["early_evals"] == (2, 5, 10, 15, 20) and P[512]["early_evals"] == (5, 10, 15, 20)
    for b, r in P.items():
        assert r["runs_per_cell"] == len(r["lr_mults"]) + 2


def test_cell_expansion_and_ids():
    ids = set()
    for b in rs.PROTOCOL_ROWS:
        for m in rs.METHODS:
            c = rs.CellSpec("chronos2-28m", "electricity_h", m, b)
            runs = c.sweep_runs() + c.seed_runs("m1") + c.replacement_runs("m1", 2)
            assert len(c.sweep_runs()) + 2 == c.row["runs_per_cell"]
            assert {r.cell_id for r in runs} == {c.cell_id}
            ids |= {r.run_id for r in runs}
    assert len(ids) == 4 * 3 * 0 + sum(len(r["lr_mults"]) + 4 for r in rs.PROTOCOL_ROWS.values()) * 3
    r = rs.CellSpec("kairos-23m", "m5", "full", 4096).seed_runs("m4")[0]
    assert r.run_id == "kairos-23m__m5__full__b4096__m4__s1__bf16"
    assert rs.RunSpec.from_dict(r.to_dict()) == r
    assert rs.CellSpec("kairos-23m", "m5", "full", 4096).as_fp32().sweep_runs()[0].run_id.endswith("__fp32")
    with pytest.raises(ValueError):
        rs.CellSpec("a", "b", "lora", 4096).seed_runs("m0.0625")  # not in the 4096 grid


def test_run_seeding_keys():
    r = rs.RunSpec("toto2-22m", "ilinet", "head", 512, "m0.0625", 2, "seed")
    k = r.seeding_keys()
    assert k["budget_draw"] == "ilinet|budget|2"
    assert k["train"] == "toto2-22m|ilinet|head|512|m0.0625|2|train"
    assert k["init"] == "toto2-22m|ilinet|head|512|m0.0625|2|init"
    assert k["testsub"] == "ilinet|testsub"
    assert r.seeds()["train"] == sk.seed_from_key(k["train"])
    # precision is not part of any key: an fp32 restart reuses the same seeds (§4.3)
    assert rs.RunSpec("toto2-22m", "ilinet", "head", 512, "m0.0625", 2, "seed", "fp32").seeding_keys() == k


def test_zs_and_validation():
    z = rs.zs_run("tirex2-83m", "m5")
    assert z.run_id == "tirex2-83m__m5__zs__bf16" and z.cell_id is None
    assert "train" not in z.seeding_keys()
    assert rs.zs_run("tirex2-83m", "m5", role="zs_l1").run_id == "tirex2-83m__m5__zs_l1__bf16"
    for bad in [dict(model="a__b"), dict(dataset="x/y"), dict(lr_mult="m3"), dict(seed=7), dict(budget=100)]:
        kw = dict(model="a", dataset="d", method="lora", budget=64, lr_mult="m1", seed=0, role="sweep") | bad
        with pytest.raises(ValueError):
            rs.RunSpec(**kw)


def test_config_hash_canonical():
    assert config_hash({"a": 1, "b": [1.5, "x"]}) == config_hash({"b": [1.5, "x"], "a": 1})
    assert canonical_json({"a": np.int64(3)}) == '{"a":3}'
    with pytest.raises(ValueError):
        canonical_json({"a": float("nan")})


# ---------------------------------------------------------------- §2 frozen tables
def _toy_frozen(root: Path, H=4, C=8):
    """Two series, three entities' worth of tables, written exactly as the data worktree would."""
    nas = root
    pd_, fd_ = tb.processed_dir(nas, "toy"), tb.frozen_dir(nas, "toy")
    (fd_ / "draws").mkdir(parents=True)
    pd_.mkdir(parents=True)
    s0 = np.arange(40, dtype=np.float32)
    s1 = np.arange(100, 130, dtype=np.float32)
    np.save(pd_ / "values.npy", np.concatenate([s0, s1]))
    pd.DataFrame({"series_idx": [0, 1], "series_id": ["a", "b"], "entity_id": ["e0", "e1"], "variable": ["", ""],
                  "offset": [0, 40], "length": [40, 30], "start": ["", ""], "test_sealed": [False, False]}
                 ).to_parquet(pd_ / "series.parquet")
    tb.write_manifest(pd_, "toy", "code", {}, {})
    pd.DataFrame({"series_idx": [0, 1], "pool_start": [0, 0], "val_start": [32, 22], "test_start": [36, 26],
                  "test_end": [40, 30]}).to_parquet(fd_ / "splits.parquet")
    # valid target_starts: t >= min(C,H)=4 and t+H <= val_start
    seg = pd.DataFrame({"series_idx": [0, 1], "t0": [4, 4], "n": [25, 15]})
    seg["first_id"] = np.r_[0, np.cumsum(seg.n)[:-1]]
    seg.to_parquet(fd_ / "pool_segments.parquet")
    pd.DataFrame({"series_idx": [0, 1], "target_start": [32, 22], "in_valsub": [True, False],
                  "in_sigval": [True, True]}).to_parquet(fd_ / "val_windows.parquet")
    pd.DataFrame({"series_idx": [0, 1], "target_start": [36, 26], "entity_id": ["e0", "e1"],
                  "group": ["test", "unseen"], "in_testsub": [True, True], "half": np.array([0, 1], np.int8)}
                 ).to_parquet(fd_ / "test_windows.parquet")
    pd.DataFrame({"entity_id": ["e0", "e1"], "n_series": [1, 1], "n_pool_windows_full": [25, 15],
                  "unseen": [False, True], "in_testsub": [True, True], "half": np.array([0, 1], np.int8),
                  "pool_len_tercile": np.array([1, 0], np.int8)}).to_parquet(fd_ / "entities.parquet")
    for s in tb.DRAW_SEEDS:
        np.save(fd_ / "draws" / f"seed{s}.npy", sk.rng(sk.key_budget_draw("toy", s)).choice(40, 40, replace=False))
    tb.write_manifest(fd_, "toy", "code", {"budget": "toy|budget|{seed}"}, {"n_pool": 40})
    row = {c: 0 for c in tb.DATASETS_COLUMNS} | {
        "dataset_id": "toy", "display_name": "Toy", "domain": "synthetic", "role": "development",
        "pilot_status": "not_seen", "raw_source": "toy", "source_config": "", "freq": "H", "H": H, "C": C,
        "entity_definition": "series", "budgets_run": "64;512", "b_eff_64": 40, "b_eff_512": 40,
        "b_eff_4096": 40, "b_eff_32768": 40, "licence": "", "processed_sha256": "", "frozen_sha256": ""}
    pd.DataFrame([row]).to_csv(root / "datasets.csv", index=False)
    return tb.FrozenDataset.open("toy", nas_root=nas, datasets_csv=root / "datasets.csv", verify=True)


def test_frozen_loader(tmp_path):
    fd = _toy_frozen(tmp_path)
    assert fd.n_pool == 40 and fd.budgets == (64, 512) and fd.H == 4 and fd.C == 8
    s, t = fd.pool_windows(np.array([0, 24, 25, 39]))
    assert s.tolist() == [0, 0, 1, 1] and t.tolist() == [4, 28, 4, 18]
    with pytest.raises(IndexError):
        fd.pool_windows(np.array([40]))
    ids = fd.train_ids(seed=1, budget=64)
    assert (np.diff(ids) > 0).all() and len(ids) == 40
    assert not np.array_equal(fd.draw(0), fd.draw(1))  # per-seed draws (§3.4)
    ctx = fd.context(1, 6)
    assert np.isnan(ctx[:2]).all() and ctx[2:].tolist() == list(range(100, 106))
    assert fd.target(0, 36).tolist() == [36, 37, 38, 39]
    assert fd.test_windows("unseen").series_idx.tolist() == [1]
    assert len(fd.val_windows("valsub")) == 1 and len(fd.val_windows("outside_valsub")) == 1
    np.save(fd.frozen / "draws" / "seed0.npy", np.arange(40))  # tamper
    with pytest.raises(ValueError):
        fd.verify()


def test_datasets_csv_schema(tmp_path):
    pd.DataFrame([{"dataset_id": "x"}]).to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError):
        tb.read_datasets_csv(tmp_path / "d.csv")


# ---------------------------------------------------------------- §4 run outputs
def _record(spec, **kw):
    r = {k: None for k in out.RECORD_REQUIRED} | {
        "run_id": spec.run_id, "cell_id": spec.cell_id, "spec": spec.to_dict(),
        "config_hash": "c" * 64, "code_hash": "g" * 40, "image_hash": "i", "status": "ok", "cluster": "markov2",
        "host": "h", "slurm_job_id": "1", "array_task_id": "0", "attempt": 1, "val_history": [[0, 1.0], [25, 0.9]]}
    return r | kw


def _write_run(results, spec, fc, job="1"):
    final = out.run_dir(results, spec)
    tmp = out.temp_dir(final, "markov2", job, 1)
    tmp.mkdir(parents=True)
    out.write_forecast(tmp / "forecasts" / out.forecast_name("test", "ft_effect"), fc, 9, 4)
    out.write_sampled_idx(tmp / "sampled_idx.npy", np.zeros((10, 32)))
    rec = out.write_record(tmp / "record.json", _record(spec))
    out.make_done(tmp, spec, rec)
    return tmp, final


def test_publish_done_cycle(tmp_path):
    spec = rs.CellSpec("toto2-4m", "toy", "lora", 64).sweep_runs()[0]
    fc = np.ones((3, 9, 4), np.float32)
    tmp, final = _write_run(tmp_path, spec, fc)
    assert not out.is_finished(final, "c" * 64, "g" * 40)
    assert out.publish(tmp, final) == "published"
    assert out.is_finished(final, "c" * 64, "g" * 40, verify_outputs=True)
    assert not out.is_finished(final, "c" * 64, "other")  # new code -> rerun
    assert json.loads((final / "record.json").read_text())["schema_version"] == SCHEMA_VERSION
    assert set(out.read_done(final)["outputs"]) >= {"forecasts/test__ft_effect.npy", "forecasts/test__ft_effect.scale.npy"}
    np.testing.assert_array_equal(out.load_forecast(final / "forecasts" / "test__ft_effect.npy"), fc)
    tmp2, _ = _write_run(tmp_path, spec, fc, job="2")
    assert out.publish(tmp2, final) == "duplicate_identical" and not tmp2.exists()
    tmp3, _ = _write_run(tmp_path, spec, fc * 2, job="3")
    assert out.publish(tmp3, final) == "duplicate_mismatch"
    assert list(final.parent.glob(f"{final.name}.dup-*"))


def test_output_guards(tmp_path):
    spec = rs.zs_run("m", "d")
    with pytest.raises(TypeError):  # pre-cast float16 may already have overflowed
        out.write_forecast(tmp_path / "f.npy", np.ones((1, 9, 4), np.float16), 9, 4)
    with pytest.raises(ValueError):
        out.write_forecast(tmp_path / "f.npy", np.ones((1, 9, 5), np.float32), 9, 4)
    with pytest.raises(ValueError):
        out.forecast_name("test", "deployed")  # M10: no separate deployed file
    with pytest.raises(ValueError):
        out.check_record(_record(spec, extra={"test_mase": 1.0}))
    with pytest.raises(ValueError):
        out.check_record({k: v for k, v in _record(spec).items() if k != "steps_run"})
    out.check_record(_record(spec, test_ids_sha256="x", ft_effect_val_loss=0.5))
    assert out.sealed_root_for("holdout", "test") == "holdout"
    assert out.sealed_root_for("development", "unseen") == "unseen_dev"
    assert out.sealed_root_for("development", "test") is None


# ---------------------------------------------------------------- §5 status
def test_heartbeat_events_attempts(tmp_path):
    hb = {k: 0 for k in ss.HEARTBEAT_FIELDS - {"schema_version"}} | {"cluster": "denali", "job_key": "77_3", "utc": ss.utcnow(), "seq": 1}
    ss.write_heartbeat(tmp_path, hb)
    got = ss.read_json_tolerant(ss.heartbeat_path(tmp_path, "denali", "77_3"))
    assert got["seq"] == 1 and got["schema_version"] == SCHEMA_VERSION
    ev = {k: 0 for k in ss.JOB_EVENT_FIELDS - {"schema_version"}} | {"event": "start", "cluster": "denali", "job_key": "77_3", "restart_count": 0}
    p = ss.write_job_event(tmp_path, ev)
    assert json.loads(p.read_text())["schema_version"] == SCHEMA_VERSION  # writers set it (M10)
    with pytest.raises(FileExistsError):
        ss.write_job_event(tmp_path, ev)
    with pytest.raises(ValueError):
        ss.write_job_event(tmp_path, ev | {"event": "end"})  # end needs exit_reason, runs, ...
    assert [ss.claim_attempt(tmp_path, "r", {}) for _ in range(4)] == [1, 2, 3, None]
    assert ss.job_key({"SLURM_ARRAY_JOB_ID": "9", "SLURM_ARRAY_TASK_ID": "4", "SLURM_JOB_ID": "12"}) == "9_4"


def test_staleness():
    now = dt.datetime.now(dt.timezone.utc)
    fresh = {"utc": now.isoformat(), "seq": 5}
    assert not ss.is_stale(None, None, 900, now)  # missing != stale
    assert not ss.is_stale(fresh, fresh, ss.HEARTBEAT_EVERY_S, now)  # within the NFS-lag window
    assert ss.is_stale(fresh, fresh, ss.STALE_AFTER_S + 1, now)
    old = {"utc": (now - dt.timedelta(seconds=ss.STALE_AFTER_S + 5)).isoformat(), "seq": 6}
    assert ss.is_stale(fresh, old, 10, now)


def test_whitelist_has_no_test_fields():
    assert not any(out.FORBIDDEN_KEY.search(k) for k in ss.STATUS_WHITELIST)
    rec = {"status": "ok", "ft_effect_val_loss": 0.4, "test_mase": 1.0}
    assert ss.whitelisted(rec) == {"status": "ok", "ft_effect_val_loss": 0.4}


# ---------------------------------------------------------------- M10
def test_forecast_window_scale(tmp_path):
    rng = np.random.default_rng(0)
    q = rng.normal(size=(5, 9, 4)) * np.array([1e-3, 1.0, 7e4, 3e6, 1.0])[:, None, None]  # m4-like magnitudes
    q[4] = 0.0  # all-zero window -> s_w = 1
    q[1, 0, 0] = np.nan  # a non-finite value does not set the scale
    q = q.astype(np.float32)
    hs = out.write_forecast(tmp_path / "test__zs.npy", q, 9, 4)
    assert set(hs) == {str(tmp_path / "test__zs.npy"), str(tmp_path / "test__zs.scale.npy")}
    z, s = out.load_forecast_scaled(tmp_path / "test__zs.npy")
    assert z.dtype == np.float16 and s.dtype == np.float32 and s.shape == (5,)
    assert np.isfinite(np.asarray(z)[~np.isnan(q)]).all() and np.nanmax(np.abs(np.asarray(z), dtype=np.float32)) <= 1
    a = np.abs(np.where(np.isfinite(q), q, 0)).reshape(5, -1).max(1)
    np.testing.assert_allclose(s, np.where(a > 0, a, 1))
    back = out.load_forecast(tmp_path / "test__zs.npy")
    ok = ~np.isnan(q)
    assert (np.abs(back - q)[ok] <= 5e-4 * np.repeat(s, 36).reshape(q.shape)[ok]).all()  # float16 rel. step


def test_run_dir_guards(tmp_path):
    spec = rs.CellSpec("toto2-4m", "toy", "full", 4096).sweep_runs()[0]
    final = out.run_dir(tmp_path, spec)
    tmp = out.temp_dir(final, "markov2", "1", 1)
    tmp.mkdir(parents=True)
    (tmp / "delta_w.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError):  # ΔW never inside a run dir (M10)
        out.make_done(tmp, spec, out.write_record(tmp / "record.json", _record(spec)))
    (tmp / "delta_w.safetensors").unlink()
    out.write_forecast(tmp / "forecasts" / "test__ft_effect.npy", np.ones((1, 9, 4), np.float32), 9, 4)
    with pytest.raises(ValueError):  # diverged runs write no forecasts
        out.make_done(tmp, spec, out.write_record(tmp / "record.json", _record(spec, status="diverged")))


def _safetensors(path, dtype="F32"):
    hdr = json.dumps({"w": {"dtype": dtype, "shape": [2], "data_offsets": [0, 8]}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\0" * 8)


def test_sidecar_areas(tmp_path):
    local, res = tmp_path / "local", tmp_path / "res"
    cell = rs.CellSpec("chronos2-28m", "toy", "full", 4096)
    sweep = cell.sweep_runs()
    sel = sweep[1].lr_mult
    assert sc.wants("deltaw", sweep[0], "development") and not sc.wants("deltaw", sweep[0], "holdout")
    assert not sc.wants("deltaw", rs.CellSpec("chronos2-28m", "toy", "head", 4096).sweep_runs()[0], "development")
    assert not sc.wants("deltaw", rs.CellSpec("chronos2-28m", "toy", "full", 512).sweep_runs()[0], "development")
    assert not sc.wants("deltaw", rs.CellSpec("toto2-4m", "toy", "full", 4096).sweep_runs()[0], "development")
    assert sc.wants("adapters", rs.CellSpec("toto2-4m", "toy", "lora", 64).sweep_runs()[0], "holdout")
    for r in sweep:
        _safetensors(sc.staged_file(local, "deltaw", r))
    done = lambda r: {"run_id": r.run_id, "status": "ok", "config_hash": "c", "code_hash": "g", "outputs": {"a": "1"}}
    with pytest.raises(ValueError):  # unselected LR is never published
        sc.publish_sidecar(local, res, "deltaw", sweep[0], "development", sel, done(sweep[0]), "markov2", "1", 1)
    for r in sweep:
        if r.lr_mult != sel:
            sc.discard_staged(local, r)
    r0 = sweep[1]
    assert sc.publish_sidecar(local, res, "deltaw", r0, "development", sel, done(r0), "markov2", "1", 1) == "published"
    assert not sc.stage_dir(local, "deltaw", r0).exists()
    assert sc.is_published(res, "deltaw", r0, "c", "g") and not out.run_dir(res, r0).exists()
    assert [m["run_id"] for m in sc.index(res, "deltaw")] == [r0.run_id]
    assert not list((local / "sidecar").rglob("*.safetensors"))  # unselected discarded
    s1 = cell.seed_runs(sel)[0]
    _safetensors(sc.staged_file(local, "deltaw", s1), dtype="BF16")
    with pytest.raises(ValueError):  # ΔW is fp32
        sc.publish_sidecar(local, res, "deltaw", s1, "development", sel, done(s1), "markov2", "1", 1)
    _safetensors(sc.staged_file(local, "deltaw", r0))
    assert sc.publish_sidecar(local, res, "deltaw", r0, "development", sel, done(r0), "denali", "2", 1) == "duplicate_identical"


def test_fp32_supersession(tmp_path):
    assert sc.mark_fp32(tmp_path, "kairos-23m", "toy", "full", "trig", [64, 4096])
    assert not sc.mark_fp32(tmp_path, "kairos-23m", "toy", "full", "trig2", [64])  # O_EXCL, first wins
    tri = sc.fp32_triples(tmp_path)
    bf = rs.CellSpec("kairos-23m", "toy", "full", 512)
    assert all(sc.is_superseded(r, tri) for r in bf.sweep_runs())
    assert not any(sc.is_superseded(r, tri) for r in bf.as_fp32().sweep_runs())
    assert not sc.is_superseded(rs.CellSpec("kairos-23m", "toy", "lora", 512).sweep_runs()[0], tri)
    assert not sc.is_superseded(rs.zs_run("kairos-23m", "toy"), tri)
    assert sc.analysis_precision("kairos-23m", "toy", "full", tri) == "fp32"
    assert sc.analysis_precision("kairos-23m", "toy", "lora", tri) == "bf16"


def test_zs_l1_rows(tmp_path):
    fd = _toy_frozen(tmp_path)
    ids = fd.zs_l1_ids()
    b = max(fd.budgets)
    want = np.unique(np.concatenate([fd.draw(s)[: fd.b_eff(b)] for s in (0, 1, 2)]))
    assert (np.diff(ids) > 0).all() and np.array_equal(ids, want)


def test_hf_hub_cache_setting(monkeypatch):
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", "/x/hf")
    for c in ("markov2", "denali"):
        assert str(st.load_settings(c).hf_hub_cache) == "/x/hf"


# ---------------------------------------------------------------- §2 real frozen tables (tables schema 1)
def test_tables_schema_separate_from_run_schema():
    from tsfm_adapt.contracts import TABLES_SCHEMA_VERSION
    assert TABLES_SCHEMA_VERSION == 1 and SCHEMA_VERSION == 2  # M10 changed run outputs, not the tables


def _real_dataset_ids():
    p = Path(__file__).resolve().parents[1] / "data" / "datasets.csv"
    return list(pd.read_csv(p, keep_default_na=False).dataset_id) if p.exists() else []


@pytest.mark.parametrize("dataset_id", _real_dataset_ids())
def test_real_frozen_tables_verify(dataset_id):
    if not (st.get_settings().nas.data / "frozen" / dataset_id / "MANIFEST.json").exists():
        pytest.skip("NAS frozen tables not mounted")
    fd = tb.FrozenDataset.open(dataset_id, verify=True)
    assert fd.n_pool > 0


def test_real_dataset_count():
    assert len(_real_dataset_ids()) == 33
