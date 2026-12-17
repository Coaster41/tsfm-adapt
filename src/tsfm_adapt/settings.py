"""Cluster paths: the one place code learns where things live. Contract: docs/CONTRACTS.md §1.

Values come from ``configs/cluster/<cluster>.env`` with the process environment taking precedence.
The cluster is ``$TSFM_CLUSTER`` if set, else detected from the hostname (markov-2 -> ``markov2``,
denali-* -> ``denali``). Nothing here imports torch or HF libraries, so it is safe to import first
and call :func:`export_env` before them (HF reads ``HF_HOME`` at import time).

    from tsfm_adapt.settings import get_settings
    s = get_settings()
    s.nas.frozen / "electricity_h"        # NAS layout (A1)
    s.gift_eval                           # legacy GIFT-Eval view
"""

from __future__ import annotations

import os
import re
import socket
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(os.environ.get("TSFM_REPO", Path(__file__).resolve().parents[2]))
CLUSTER_DIR = REPO_ROOT / "configs" / "cluster"
CLUSTERS = ("markov2", "denali")

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def _expand(s: str, env: dict[str, str]) -> str:
    """Expand ``${NAME}`` and ``${NAME:-default}`` (default may itself contain ``${...}``)."""
    out, i = [], 0
    while i < len(s):
        if s.startswith("${", i):
            depth, j = 1, i + 2
            while j < len(s) and depth:
                depth += s.startswith("${", j) - (s[j] == "}")
                j += 1 if not s.startswith("${", j) else 2
            if depth:
                raise ValueError(f"unbalanced braces in {s!r}")
            body = s[i + 2 : j - 1]
            name, sep, default = body.partition(":-")
            val = env.get(name, "")
            out.append(val if val else (_expand(default, env) if sep else ""))
            i = j
        elif s[i] == "$" and i + 1 < len(s) and (s[i + 1].isalpha() or s[i + 1] == "_"):
            m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", s[i + 1 :])
            out.append(env.get(m.group(0), ""))
            i += 1 + m.end()
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def parse_env_file(path: Path, environ: dict[str, str] | None = None) -> dict[str, str]:
    """Parse a ``KEY=VALUE`` file the way ``set -a; . file`` would for the syntax we allow.

    Returns only the keys defined in the file, after expansion against ``environ`` (default
    ``os.environ``) plus the keys defined earlier in the file.
    """
    env = dict(os.environ if environ is None else environ)
    out: dict[str, str] = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            raise ValueError(f"{path}: cannot parse line {raw!r}")
        key, val = m.group(1), m.group(2).strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        env[key] = out[key] = _expand(val, env)
    return out


def detect_cluster(environ: dict[str, str] | None = None, hostname: str | None = None) -> str:
    env = os.environ if environ is None else environ
    if env.get("TSFM_CLUSTER"):
        c = env["TSFM_CLUSTER"]
    else:
        h = (hostname or socket.gethostname()).split(".")[0]
        c = "markov2" if h.startswith("markov") else "denali" if h.startswith("denali") else ""
    if c not in CLUSTERS:
        raise RuntimeError(f"unknown cluster {c!r}: set TSFM_CLUSTER to one of {CLUSTERS}")
    return c


@dataclass(frozen=True)
class NasLayout:
    """The NAS tree (implementation-todos A1). Paths only; :meth:`create` makes the directories."""

    root: Path

    @property
    def data(self) -> Path: return self.root / "data"
    @property
    def raw(self) -> Path: return self.data / "raw"              # <dataset_id>/ + SOURCE.json
    @property
    def processed(self) -> Path: return self.data / "processed"  # <dataset_id>/ canonical series
    @property
    def frozen(self) -> Path: return self.data / "frozen"        # <dataset_id>/ frozen tables
    @property
    def hf_cache(self) -> Path: return self.root / "hf_cache"
    @property
    def releases(self) -> Path: return self.root / "releases"    # <git-sha>/
    @property
    def envs(self) -> Path: return self.root / "envs"            # images (.sif), lock files
    @property
    def jobs(self) -> Path: return self.root / "jobs"            # <submission>/ bundles, job IDs
    @property
    def results(self) -> Path: return self.root / "results"
    @property
    def runs(self) -> Path: return self.results / "runs"         # per-run directories (§4)
    @property
    def sealed(self) -> Path: return self.results / "sealed"
    @property
    def sealed_unseen_dev(self) -> Path: return self.sealed / "unseen_dev"
    @property
    def sealed_holdout(self) -> Path: return self.sealed / "holdout"
    @property
    def deltaw(self) -> Path: return self.results / "deltaw"     # M10 sidecar areas (contracts.sidecar)
    @property
    def adapters(self) -> Path: return self.results / "adapters"
    @property
    def superseded(self) -> Path: return self.results / "superseded"  # fp32 markers
    @property
    def status(self) -> Path: return self.root / "status"        # heartbeats, job records (§5)

    def release(self, git_sha: str) -> Path:
        return self.releases / git_sha

    def create(self) -> None:
        for p in (self.raw, self.processed, self.frozen, self.hf_cache, self.releases, self.envs, self.jobs,
                  self.runs, self.sealed_unseen_dev, self.sealed_holdout, self.deltaw, self.adapters,
                  self.superseded, self.status):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Settings:
    cluster: str
    values: dict  # every key from the env file, after precedence and expansion

    def _p(self, key: str) -> Path:
        v = self.values.get(key, "")
        if not v:
            raise KeyError(f"{key} is not set for cluster {self.cluster}")
        return Path(v)

    @property
    def nas(self) -> NasLayout: return NasLayout(self._p("NAS_ROOT"))
    @property
    def local_scratch(self) -> Path: return self._p("LOCAL_SCRATCH")
    @property
    def cache_root(self) -> Path: return self._p("CACHE_ROOT")
    @property
    def hf_home(self) -> Path: return self._p("HF_HOME")
    @property
    def hf_hub_cache(self) -> Path: return self._p("HF_HUB_CACHE")  # = HF_HOME (flat hub layout)
    @property
    def gift_eval(self) -> Path: return self._p("GIFT_EVAL")
    @property
    def gift_dataset_properties(self) -> Path: return self._p("GIFT_DATASET_PROPERTIES")
    @property
    def gift_results(self) -> Path: return self._p("GIFT_RESULTS")
    @property
    def pilot_data(self) -> Path: return self._p("TSFM_DATA")
    @property
    def mitbih_raw(self) -> Path: return self._p("MITBIH_RAW")
    @property
    def repo(self) -> Path: return REPO_ROOT

    def get(self, key: str, default: str | None = None) -> str | None:
        return self.values.get(key) or default


def load_settings(cluster: str | None = None, environ: dict[str, str] | None = None) -> Settings:
    env = dict(os.environ if environ is None else environ)
    c = cluster or detect_cluster(env)
    vals = parse_env_file(CLUSTER_DIR / f"{c}.env", env)
    return Settings(cluster=c, values=vals)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def export_env(s: Settings | None = None, keys: tuple[str, ...] = ("HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE")) -> None:
    """Put selected settings into ``os.environ`` (call before importing HF libraries)."""
    s = s or get_settings()
    for k in keys:
        if s.values.get(k):
            os.environ.setdefault(k, s.values[k])
