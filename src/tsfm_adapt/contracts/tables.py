"""Frozen-table schemas, paths and the loader API (docs/CONTRACTS.md §2).

Written by the ``data`` worktree, read by ``train`` and ``infra``. All window references are
**(series_idx, target_start)** pairs: the target is ``values[t : t + H]`` of that series and the
context is the ``C`` points before ``t``, left-padded with NaN where the series is shorter.

Layout (``NAS = settings.nas``)::

    repo  data/datasets.csv                      one row per dataset (DATASETS_COLUMNS)
    repo  data/frozen_manifest.json              {dataset_id: sha256 of its frozen MANIFEST.json}
    NAS   data/processed/<id>/values.npy         float32, all series concatenated (series.parquet offsets)
                              series.parquet     SERIES_COLUMNS
                              MANIFEST.json
    NAS   data/frozen/<id>/splits.parquet        SPLITS_COLUMNS   (per series boundaries)
                           pool_segments.parquet POOL_SEGMENT_COLUMNS (stride-1 pool, unseen removed)
                           val_windows.parquet   VAL_COLUMNS
                           test_windows.parquet  TEST_COLUMNS
                           entities.parquet      ENTITY_COLUMNS
                           draws/seed{k}.npy     int64 pool window ids, k = 0..4
                           MANIFEST.json         MANIFEST_KEYS
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from tsfm_adapt.contracts import TABLES_SCHEMA_VERSION
from tsfm_adapt.contracts.hashing import sha256_file

BUDGETS = (64, 512, 4096, 32768)
MAX_DRAW = 32768
DRAW_SEEDS = (0, 1, 2, 3, 4)  # 0-2 main; 3-4 only as §4.3 replacement seeds
ROLES = ("development", "holdout", "synthetic_control", "exploratory")
TEST_GROUPS = ("test", "unseen")  # 'test' = non-unseen entities (primary + pool entities), 'unseen' = test_unseen
TESTSUB_CAP = 10_000  # amendment M3
VALSUB_CAP, SIGVAL_CAP = 512, 4096

# column -> (dtype, meaning). dtype is a numpy/pyarrow-compatible name; "bool" columns are 0/1 in CSV.
DATASETS_COLUMNS: dict[str, tuple[str, str]] = {
    "dataset_id": ("str", "key component in every seeding key; [a-z0-9_]+"),
    "display_name": ("str", "the only name used in the paper"),
    "domain": ("str", "energy|transport|web_cloud|retail|health|nature|finance|industrial|synthetic"),
    "role": ("str", "development|holdout|synthetic_control|exploratory"),
    "pilot_status": ("str", "seen|not_seen"),
    "raw_source": ("str", "NAS data/raw/<raw_source>/ directory"),
    "source_config": ("str", "sub-config inside the raw source (e.g. 'H' for electricity), '' if none"),
    "freq": ("str", "pandas frequency alias of the processed series"),
    "H": ("int64", "horizon (§3.2; physiological 60)"),
    "C": ("int64", "context length 2048 or 512 (§3.3; computed on the full pool before unseen removal)"),
    "mase_season": ("int64", "§2.1"),
    "model_season": ("int64", "§6.1"),
    "entity_definition": ("str", "what one entity is (household, sensor, mooring, subject, ...)"),
    "n_series": ("int64", "univariate series after splitting multivariate sources"),
    "n_entities": ("int64", ""),
    "test_windows_per_series": ("int64", "w of §3.1"),
    "n_pool_windows_full": ("int64", "stride-1 pool windows before unseen removal"),
    "n_pool_windows": ("int64", "after unseen removal; the population the draws index"),
    "unseen_eligible": ("bool", "§3.6: >= 25 entities and pool after removal >= 32768"),
    "n_unseen_entities": ("int64", "0 if not eligible"),
    "budgets_run": ("str", "';'-joined nominal budgets, after the duplicate-cap rule and M5 (hold-out: '4096')"),
    "b_eff_64": ("int64", "min(64, n_pool_windows)"),
    "b_eff_512": ("int64", ""),
    "b_eff_4096": ("int64", ""),
    "b_eff_32768": ("int64", ""),
    "enters_4096": ("bool", "b_eff_4096 >= 2048"),
    "n_val_windows": ("int64", "unseen entities excluded"),
    "n_valsub": ("int64", "<= 512"),
    "n_sigval": ("int64", "<= 4096"),
    "n_test_windows": ("int64", "all test windows, both groups"),
    "n_test_windows_sampled": ("int64", "in the M3 test-entity sample (<= 10000)"),
    "licence": ("str", ""),
    "processed_sha256": ("str", "sha256 of processed/<id>/MANIFEST.json"),
    "frozen_sha256": ("str", "sha256 of frozen/<id>/MANIFEST.json"),
}

SERIES_COLUMNS = {
    "series_idx": ("int32", "0..n_series-1; row order is the canonical order (windows ordered by (series_idx, t))"),
    "series_id": ("str", "stable source id, e.g. 'MT_001' or 'NRSMAI/TEMP'"),
    "entity_id": ("str", "physical unit (M6); several series may share one entity"),
    "variable": ("str", "variable name for multivariate sources, '' otherwise"),
    "offset": ("int64", "start of this series in values.npy"),
    "length": ("int64", ""),
    "start": ("str", "ISO timestamp of the first point, '' if unknown"),
    "test_sealed": ("bool", "test-region values are NaN in values.npy; true targets are encrypted (F7)"),
}
SPLITS_COLUMNS = {
    "series_idx": ("int32", ""),
    "pool_start": ("int64", "first observed value (§3.1)"),
    "val_start": ("int64", "= pool end; targets must end <= val_start"),
    "test_start": ("int64", "= val end"),
    "test_end": ("int64", "= length"),
}
POOL_SEGMENT_COLUMNS = {
    "series_idx": ("int32", "sorted ascending, then t0"),
    "t0": ("int64", "first valid target_start of the segment"),
    "n": ("int64", "valid target_starts t0 .. t0+n-1 (target inside the pool, >= min(C,H) observed context)"),
    "first_id": ("int64", "global pool window id of t0 = cumulative sum of n over earlier rows"),
}
VAL_COLUMNS = {
    "series_idx": ("int32", "rows sorted by (series_idx, target_start); val_id = row number"),
    "target_start": ("int64", ""),
    "in_valsub": ("bool", "checkpointing subsample, key {dataset}|valsub"),
    "in_sigval": ("bool", "signal-validation set, key {dataset}|sigval (may overlap valsub)"),
}
TEST_COLUMNS = {
    "series_idx": ("int32", "rows sorted by (series_idx, target_start); test_id = row number"),
    "target_start": ("int64", ""),
    "entity_id": ("str", ""),
    "group": ("str", "'test' (non-unseen entities) or 'unseen'"),
    "in_testsub": ("bool", "in the M3 test-entity sample; every forecast and test metric uses only these"),
    "half": ("int8", "§3.7 test half 0/1; -1 = dataset excluded from split-half statistics"),
}
ENTITY_COLUMNS = {
    "entity_id": ("str", ""),
    "n_series": ("int64", ""),
    "n_pool_windows_full": ("int64", "before unseen removal (for 1/pi_e weights)"),
    "unseen": ("bool", "key {dataset}|unseen"),
    "in_testsub": ("bool", "key {dataset}|testsub"),
    "half": ("int8", "key {dataset}|split; -1 if split by window parity or excluded"),
    "pool_len_tercile": ("int8", "0,1,2"),
}
MANIFEST_KEYS = ("schema_version", "dataset_id", "created_utc", "code_hash", "files", "keys", "counts")


def processed_dir(nas_root: Path, dataset_id: str) -> Path:
    return Path(nas_root) / "data" / "processed" / dataset_id


def frozen_dir(nas_root: Path, dataset_id: str) -> Path:
    return Path(nas_root) / "data" / "frozen" / dataset_id


def draw_path(nas_root: Path, dataset_id: str, seed: int) -> Path:
    return frozen_dir(nas_root, dataset_id) / "draws" / f"seed{seed}.npy"


def check_columns(df, schema: dict[str, tuple[str, str]], name: str) -> None:
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")


def write_manifest(d: Path, dataset_id: str, code_hash: str, keys: dict, counts: dict) -> dict:
    """Helper for the data worktree: hash every file under ``d`` and write MANIFEST.json."""
    import datetime as dt

    files = {str(p.relative_to(d)): sha256_file(p) for p in sorted(Path(d).rglob("*"))
             if p.is_file() and p.name != "MANIFEST.json"}
    m = {"schema_version": TABLES_SCHEMA_VERSION, "dataset_id": dataset_id,
         "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
         "code_hash": code_hash, "files": files, "keys": keys, "counts": counts}
    (Path(d) / "MANIFEST.json").write_text(json.dumps(m, indent=1, sort_keys=True))
    return m


def verify_manifest(d: Path) -> None:
    m = json.loads((Path(d) / "MANIFEST.json").read_text())
    if m["schema_version"] != TABLES_SCHEMA_VERSION:
        raise ValueError(f"{d}: tables schema_version {m['schema_version']} != {TABLES_SCHEMA_VERSION}")
    for rel, h in m["files"].items():
        if sha256_file(Path(d) / rel) != h:
            raise ValueError(f"{d}/{rel}: sha256 mismatch")


def read_datasets_csv(path: Path):
    import pandas as pd

    df = pd.read_csv(path, dtype={"budgets_run": str, "source_config": str}, keep_default_na=False)
    check_columns(df, DATASETS_COLUMNS, str(path))
    if df.dataset_id.duplicated().any():
        raise ValueError("duplicate dataset_id")
    bad = set(df.role) - set(ROLES)
    if bad:
        raise ValueError(f"unknown roles {bad}")
    return df


def budgets_of(row) -> tuple[int, ...]:
    return tuple(int(b) for b in str(row["budgets_run"]).split(";") if b)


@dataclass
class FrozenDataset:
    """Read-only view of one dataset's processed series and frozen tables.

    >>> fd = FrozenDataset.open("electricity_h")          # uses settings + data/datasets.csv
    >>> ids = fd.train_ids(seed=1, budget=4096)            # sorted pool window ids
    >>> s, t = fd.pool_windows(ids)                        # (series_idx, target_start)
    >>> ctx, y = fd.context(s[0], t[0]), fd.target(s[0], t[0])
    >>> tw = fd.test_windows("test")                       # M3 sample, forecast row order
    """

    dataset_id: str
    row: dict
    processed: Path
    frozen: Path

    @classmethod
    def open(cls, dataset_id: str, nas_root: Path | None = None, datasets_csv: Path | None = None,
             verify: bool = False) -> "FrozenDataset":
        from tsfm_adapt.settings import REPO_ROOT, get_settings

        nas_root = Path(nas_root) if nas_root else get_settings().nas.root
        df = read_datasets_csv(datasets_csv or REPO_ROOT / "data" / "datasets.csv")
        r = df[df.dataset_id == dataset_id]
        if len(r) != 1:
            raise KeyError(dataset_id)
        fd = cls(dataset_id, r.iloc[0].to_dict(), processed_dir(nas_root, dataset_id), frozen_dir(nas_root, dataset_id))
        if verify:
            fd.verify()
        return fd

    def verify(self) -> None:
        verify_manifest(self.processed)
        verify_manifest(self.frozen)

    # ---- scalars
    @property
    def H(self) -> int: return int(self.row["H"])
    @property
    def C(self) -> int: return int(self.row["C"])
    @property
    def budgets(self) -> tuple[int, ...]: return budgets_of(self.row)

    def b_eff(self, budget: int) -> int:
        return int(self.row[f"b_eff_{budget}"])

    # ---- series
    @cached_property
    def series(self):
        import pandas as pd

        df = pd.read_parquet(self.processed / "series.parquet")
        check_columns(df, SERIES_COLUMNS, "series.parquet")
        return df

    @cached_property
    def values(self) -> np.ndarray:
        return np.load(self.processed / "values.npy", mmap_mode="r")

    def series_values(self, i: int) -> np.ndarray:
        r = self.series.iloc[int(i)]
        return self.values[int(r.offset): int(r.offset) + int(r.length)]

    def context(self, series_idx: int, target_start: int, C: int | None = None) -> np.ndarray:
        C = C or self.C
        v = self.series_values(series_idx)
        lo = target_start - C
        out = np.full(C, np.nan, np.float32)
        out[max(0, -lo):] = v[max(0, lo): target_start]
        return out

    def target(self, series_idx: int, target_start: int) -> np.ndarray:
        return np.asarray(self.series_values(series_idx)[target_start: target_start + self.H], np.float32)

    # ---- pool and draws
    @cached_property
    def pool_segments(self):
        import pandas as pd

        df = pd.read_parquet(self.frozen / "pool_segments.parquet")
        check_columns(df, POOL_SEGMENT_COLUMNS, "pool_segments.parquet")
        return df

    @property
    def n_pool(self) -> int:
        seg = self.pool_segments
        return int(seg.first_id.iloc[-1] + seg.n.iloc[-1]) if len(seg) else 0

    def pool_windows(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map global pool window ids to (series_idx, target_start)."""
        ids = np.asarray(ids, np.int64)
        seg = self.pool_segments
        first = seg.first_id.to_numpy()
        k = np.searchsorted(first, ids, side="right") - 1
        if (ids < 0).any() or (ids >= self.n_pool).any():
            raise IndexError("pool window id out of range")
        return seg.series_idx.to_numpy()[k], seg.t0.to_numpy()[k] + (ids - first[k])

    def draw(self, seed: int) -> np.ndarray:
        """The seed's ordered draw (length min(32768, n_pool)); budget b uses its first b_eff ids."""
        return np.load(self.frozen / "draws" / f"seed{seed}.npy")

    def train_ids(self, seed: int, budget: int) -> np.ndarray:
        """Training set at a nominal budget: the first b_eff ids of the seed's draw, sorted ascending.
        The sampler draws positions in this sorted array; logs record the pool ids (outputs §4.5)."""
        return np.sort(self.draw(seed)[: self.b_eff(budget)])

    def zs_l1_ids(self) -> np.ndarray:
        """Rows of the L1 zero-shot forecasts (group 'draws', CONTRACTS §4): the union of the seeds
        0-2 training ids at the dataset's largest run budget, sorted ascending by pool id (M10)."""
        b = max(self.budgets)
        return np.unique(np.concatenate([self.train_ids(s, b) for s in (0, 1, 2)]))

    # ---- validation / test
    @cached_property
    def splits(self):
        import pandas as pd

        df = pd.read_parquet(self.frozen / "splits.parquet")
        check_columns(df, SPLITS_COLUMNS, "splits.parquet")
        return df

    @cached_property
    def entities(self):
        import pandas as pd

        df = pd.read_parquet(self.frozen / "entities.parquet")
        check_columns(df, ENTITY_COLUMNS, "entities.parquet")
        return df

    def val_windows(self, subset: str = "valsub"):
        """subset: 'all' | 'valsub' | 'sigval' | 'outside_valsub'. Row index = val_id."""
        import pandas as pd

        df = pd.read_parquet(self.frozen / "val_windows.parquet")
        check_columns(df, VAL_COLUMNS, "val_windows.parquet")
        if subset == "all":
            return df
        if subset == "outside_valsub":
            return df[~df.in_valsub.astype(bool)]
        return df[df[f"in_{subset}"].astype(bool)]

    def test_windows(self, group: str, sampled: bool = True):
        """Test windows of one group in forecast-file row order (ascending test_id). Row index = test_id."""
        import pandas as pd

        if group not in TEST_GROUPS:
            raise ValueError(group)
        df = pd.read_parquet(self.frozen / "test_windows.parquet")
        check_columns(df, TEST_COLUMNS, "test_windows.parquet")
        df = df[df.group == group]
        return df[df.in_testsub.astype(bool)] if sampled else df
