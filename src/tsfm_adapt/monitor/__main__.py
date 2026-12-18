"""Monitor CLI (lead session on markov-2).

    PYTHONPATH=src python -m tsfm_adapt.monitor poll     # new alerts, one block each (push these), state saved
    PYTHONPATH=src python -m tsfm_adapt.monitor report   # daily status-only report -> status/reports/<date>.md
    PYTHONPATH=src python -m tsfm_adapt.monitor denali-load   # one line: should I submit to Denali now?

``poll`` also reads my Denali queue from ICS Grafana (monitor/grafana.py) while a Denali submission exists;
``--grafana off`` skips it, ``--grafana on`` queries even without one.

Run ``poll`` every 10-15 min from the lead session (e.g. ``/loop 15m``) and send each printed alert as a
push notification (it carries the copy-paste fix). Run ``report`` once a day and push its first lines.
Options: --usd-per-gpu-h (default $TSFM_DENALI_USD_PER_GPU_H, else TSFM_USD_PER_GPU_H in configs/cluster/denali.env,
$0.62 on spot.p),
--budget-usd (850), --storage-remaining-tb (outputs still to be written; core.STORAGE_REMAINING_TB).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from tsfm_adapt.monitor.core import BUDGET_USD, STORAGE_REMAINING_TB, Monitor


def main(argv=None) -> int:
    from tsfm_adapt.settings import get_settings, load_settings
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("poll", "report", "denali-load"))
    ap.add_argument("--grafana", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--usd-per-gpu-h", type=float, default=None)
    ap.add_argument("--budget-usd", type=float, default=BUDGET_USD)
    ap.add_argument("--storage-remaining-tb", type=float, default=STORAGE_REMAINING_TB)
    ap.add_argument("--state", default=None, help="state file (default status/monitor/state.json)")
    ap.add_argument("--spend-clusters", default="denali", help="billed clusters (tests: denali,markov2)")
    a = ap.parse_args(argv)
    if a.cmd == "denali-load":
        from tsfm_adapt.monitor import grafana
        print(grafana.load_line(grafana.denali_load(grafana.Prom())))
        return 0
    s = get_settings()
    rate = os.environ.get("TSFM_DENALI_USD_PER_GPU_H") or load_settings("denali").get("TSFM_USD_PER_GPU_H")
    usd = a.usd_per_gpu_h or (float(rate) if rate else None)
    mon = Monitor(s.nas.root, usd_per_gpu_h=usd, budget_usd=a.budget_usd,
                  local_disks=tuple(p for p in (s.local_scratch.parent, s.repo) if p.exists()),
                  storage_remaining_bytes=a.storage_remaining_tb * 1e12,
                  state_path=Path(a.state) if a.state else None, spend_clusters=tuple(a.spend_clusters.split(",")))
    if mon.usd is None:
        rates = [sub.get("usd_per_gpu_h") for sub, _ in mon.submissions().values() if sub["cluster"] == "denali"]
        mon.usd = next((r for r in rates if r), None)
    if a.cmd == "poll" and a.grafana != "off":
        from tsfm_adapt.monitor import grafana
        mon.prom = grafana.Prom()
        if a.grafana == "on":
            mon.prom.force = True
    alerts = mon.poll()
    if a.cmd == "poll":
        fresh = mon.new_alerts(alerts)
        mon.write_outbox(fresh)
        mon.save()
        for al in fresh:
            print(al.line() + "\n")
        if not fresh:
            print(f"no new alerts ({len(alerts)} open)")
        return 0
    from tsfm_adapt.monitor.report import build_report
    text = build_report(mon, mon.submissions(), mon.events(), alerts)
    d = mon.status / "reports"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{mon.now:%Y-%m-%d}.md").write_text(text)
    mon.save()
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
