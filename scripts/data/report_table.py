"""Print the per-dataset markdown table for docs/DATA_REPORT.md from data/datasets.csv (+ audit.csv).

    PYTHONPATH=src python scripts/data/report_table.py
"""

from __future__ import annotations

import pandas as pd

from tsfm_adapt.contracts.tables import read_datasets_csv
from tsfm_adapt.settings import REPO_ROOT


def _k(x: int) -> str:
    x = int(x)
    return f"{x / 1e6:.1f}M" if x >= 10**6 else f"{x / 1e3:.0f}k" if x >= 10**4 else str(x)


def main() -> None:
    df = read_datasets_csv(REPO_ROOT / "data" / "datasets.csv")
    role = {"development": "dev", "holdout": "hold", "synthetic_control": "syn", "exploratory": "expl"}
    print("| id | role | series | ent | freq | H | C | w | pool (full→after unseen) | b_eff 64/512/4096/32768 | budgets | test → sample | unseen |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        be = "/".join(_k(r[f"b_eff_{b}"]) for b in (64, 512, 4096, 32768))
        un = f"yes ({r.n_unseen_entities})" if int(r.unseen_eligible) else "no"
        print(f"| {r.dataset_id} | {role[r.role]} | {r.n_series} | {r.n_entities} | {r.freq} | {r.H} | {r.C} | "
              f"{r.test_windows_per_series} | {_k(r.n_pool_windows_full)}→{_k(r.n_pool_windows)} | {be} | "
              f"{r.budgets_run} | {r.n_test_windows}→{r.n_test_windows_sampled} | {un} |")


if __name__ == "__main__":
    main()
