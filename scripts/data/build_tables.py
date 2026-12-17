"""Assemble the repo-side frozen tables from data/build_log/*.json and the NAS frozen tables.

    PYTHONPATH=src python scripts/data/build_tables.py

Writes (repo):
  data/datasets.csv            one row per dataset (contracts.tables.DATASETS_COLUMNS)
  data/frozen_manifest.json    {dataset_id: sha256(frozen/<id>/MANIFEST.json)}
  data/unseen_split.json       {dataset_id: {eligible, n_entities, unseen: [entity_id...]}}
  data/c4_coverage.csv         per development dataset x budget x seed (0-2): draw coverage and group sizes
  data/c4_coverage.json        the C4 filter decision (§3.6: 50% filter unless < 8 datasets pass at 4096)
  data/eligibility.csv         per dataset: b_eff, enters_4096, unseen eligibility; plus per-budget dev counts
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from tsfm_adapt.contracts.tables import BUDGETS, DATASETS_COLUMNS, FrozenDataset, read_datasets_csv
from tsfm_adapt.data.build import registry
from tsfm_adapt.settings import REPO_ROOT, get_settings

DATA = REPO_ROOT / "data"
LOG = DATA / "build_log"
C4_SEEDS = (0, 1, 2)
C4_MIN_COVERAGE, C4_MIN_DATASETS = 0.5, 8
REPORT_MIN_ENT, REPORT_MIN_WIN = 20, 100


def datasets_csv() -> pd.DataFrame:
    rows = []
    for spec in registry.SPECS:
        p = LOG / f"{spec.dataset_id}.json"
        if not p.exists():
            print(f"missing build log: {spec.dataset_id}", file=sys.stderr)
            continue
        b = json.loads(p.read_text())
        beff = {int(k): int(v) for k, v in b["b_eff"].items()}
        rows.append({
            "dataset_id": spec.dataset_id, "display_name": spec.display_name, "domain": spec.domain,
            "role": spec.role, "pilot_status": spec.pilot_status, "raw_source": spec.raw_source,
            "source_config": spec.source_config, "freq": spec.freq, "H": spec.H, "C": b["C"],
            "mase_season": b["mase_season"], "model_season": b["model_season"],
            "entity_definition": spec.entity_definition, "n_series": b["n_series"], "n_entities": b["n_entities"],
            "test_windows_per_series": b["w"], "n_pool_windows_full": b["n_pool_windows_full"],
            "n_pool_windows": b["n_pool_windows"], "unseen_eligible": int(b["unseen_eligible"]),
            "n_unseen_entities": b["n_unseen_entities"], "budgets_run": ";".join(map(str, b["budgets_run"])),
            **{f"b_eff_{k}": beff[k] for k in BUDGETS}, "enters_4096": int(beff[4096] >= 2048),
            "n_val_windows": b["n_val_windows"], "n_valsub": b["n_valsub"], "n_sigval": b["n_sigval"],
            "n_test_windows": b["n_test_windows"], "n_test_windows_sampled": b["n_test_windows_sampled"],
            "licence": b["licence"], "processed_sha256": b["processed_sha256"], "frozen_sha256": b["frozen_sha256"],
        })
    df = pd.DataFrame(rows)[list(DATASETS_COLUMNS)]
    df.to_csv(DATA / "datasets.csv", index=False)
    read_datasets_csv(DATA / "datasets.csv")  # schema check
    (DATA / "frozen_manifest.json").write_text(json.dumps(dict(zip(df.dataset_id, df.frozen_sha256)), indent=1))
    return df


def unseen_split(df: pd.DataFrame) -> None:
    out = {}
    for d in df.dataset_id:
        fd = FrozenDataset.open(d)
        e = fd.entities
        out[d] = {"eligible": bool(e.unseen.any()), "n_entities": int(len(e)),
                  "unseen": sorted(e.entity_id[e.unseen].tolist())}
    (DATA / "unseen_split.json").write_text(json.dumps(out, indent=1))


def c4(df: pd.DataFrame) -> None:
    rows = []
    for _, r in df[df.role == "development"].iterrows():
        fd = FrozenDataset.open(r.dataset_id)
        ent = fd.entities
        ser_ent = fd.series.entity_id.to_numpy()
        tw = fd.test_windows("test", sampled=True)
        tu = fd.test_windows("unseen", sampled=True)
        pool_ents = set(ent.entity_id[(~ent.unseen) & (ent.n_pool_windows_full > 0)])
        for b in BUDGETS:
            for k in C4_SEEDS:
                ids = fd.draw(k)[: fd.b_eff(b)]
                s, _ = fd.pool_windows(ids)
                covered = set(ser_ent[np.unique(s)])
                trained = tw.entity_id.isin(covered)
                rows.append({
                    "dataset_id": r.dataset_id, "unseen_eligible": int(r.unseen_eligible), "budget": b, "seed": k,
                    "b_eff": fd.b_eff(b), "n_pool_entities": len(pool_ents), "n_covered_entities": len(covered),
                    "coverage": len(covered) / max(len(pool_ents), 1),
                    "n_trained_entities": int(tw.entity_id[trained].nunique()), "n_trained_windows": int(trained.sum()),
                    "n_unsampled_entities": int(tw.entity_id[~trained].nunique()),
                    "n_unsampled_windows": int((~trained).sum()),
                    "n_unseen_entities": int(tu.entity_id.nunique()), "n_unseen_windows": len(tu),
                })
    c = pd.DataFrame(rows)
    c["unsampled_reportable"] = ((c.n_unsampled_entities >= REPORT_MIN_ENT) & (c.n_unsampled_windows >= REPORT_MIN_WIN)).astype(int)
    passes = c.groupby(["dataset_id", "budget"]).coverage.min().ge(C4_MIN_COVERAGE).rename("passes_coverage_50")
    c = c.merge(passes.astype(int).reset_index(), on=["dataset_id", "budget"])
    c.to_csv(DATA / "c4_coverage.csv", index=False)
    elig = c[c.unseen_eligible == 1].drop_duplicates(["dataset_id", "budget"])
    n_pass = elig.groupby("budget").passes_coverage_50.sum().astype(int).to_dict()
    rule = "coverage_50" if n_pass.get(4096, 0) >= C4_MIN_DATASETS else "pi_weighting_only"
    (DATA / "c4_coverage.json").write_text(json.dumps({
        "note": "trained/unsampled here = covered / not covered by the first b_eff ids of the frozen draw (seeds 0-2), "
                "within the M3 test sample; per-run groups come from the sampled-index log",
        "n_unseen_eligible_dev": int(elig.dataset_id.nunique()),
        "n_passing_coverage_50_by_budget": {str(k): v for k, v in n_pass.items()},
        "rule": rule}, indent=1))


def eligibility(df: pd.DataFrame) -> None:
    e = df[["dataset_id", "role", "n_entities", "n_pool_windows_full", "n_pool_windows", "unseen_eligible",
            "n_unseen_entities", "budgets_run"] + [f"b_eff_{b}" for b in BUDGETS] + ["enters_4096"]].copy()
    e.to_csv(DATA / "eligibility.csv", index=False)
    dev = df[df.role == "development"]
    summ = {"n_development": int(len(dev)), "n_unseen_eligible": int(dev.unseen_eligible.sum()),
            "n_enters_4096 (b_eff_4096 >= 2048)": int(dev.enters_4096.sum())}
    for b in BUDGETS:
        summ[f"n_full_b_eff_{b}"] = int((dev[f"b_eff_{b}"] == b).sum())
        summ[f"n_runs_budget_{b}"] = int(dev.budgets_run.str.split(";").apply(lambda x: str(b) in x).sum())
    (DATA / "eligibility.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    df = datasets_csv()
    unseen_split(df)
    c4(df)
    eligibility(df)
