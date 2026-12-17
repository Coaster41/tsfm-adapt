# Denali job monitoring through ICS Grafana: findings and design proposal

Explored 2026-12-17 from markov-2, read-only. Each request was a single `curl` with 2–3 s sleeps between requests; about 40 requests in total. Section 3 describes what was then built.

## 1. Findings

### Access
- Anonymous read works from markov-2. No auth or cookie is needed; `GET` returns 200 in about 0.2 s.
  ```
  B=https://grafana.ics.uci.edu/api/datasources/proxy/uid/deq6o3hzh3vnkb/api/v1
  curl -sS -G "$B/query"       --data-urlencode 'query=up'
  curl -sS -G "$B/query_range" --data-urlencode 'query=...' --data-urlencode start=<unix|RFC3339> \
       --data-urlencode end=... --data-urlencode step=60
  curl -sS "$B/label/__name__/values"
  curl -sS -G "$B/series" --data-urlencode 'match[]={__name__=~"slurm_node_.*",instance="slurm-denali.ics.uci.edu:7002",node="denali-1"}'
  ```
- `/api/search` and `/api/dashboards/uid/<uid>` are also readable without login, and so is `/api/datasources`. That last one shows the backends: `prometheus` is `http://prometheus.ics.uci.edu:9090`; `observium` is `http://observium.ics.uci.edu:9090`.
- `query_range` works. Retention is about 13 days. The first sample of every series, including `up`, is at about **2026-12-04 12:10 UTC**. So this is a rolling ~13–15-day window (likely the Prometheus TSDB default), not "since the exporter was installed". Anything older than about 13 days is gone.

### What exists (967 metric names in `prometheus`, 35 in `observium`)
- `prometheus`:
  - 645 `node_*` (node_exporter) series, but **none for denali-\***. `node_uname_info{nodename=~"(?i)denali.*"}` and every `up{instance=~".*denali.*"}` other than the Slurm exporter return nothing. The `slurmd` scrape group (228 hosts) is Stairs nodes (arcus, circinus, …).
  - 277 `slurm_*` series.
  - **No GPU metrics:** nothing matches `gpu`, `dcgm`, `nvidia` or `job` outside `slurm_*`. `slurm_gpus_utilization` is listed but has no Denali samples.
- `observium` only has `raritan_pdu_*` (PDU current and power), plus `up` and `scrape_*`.
- Denali Slurm targets:

  | `up{instance="slurm-denali.ics.uci.edu:7002"}` | job | labels on its series |
  |---|---|---|
  | 1 | `slurm_jua` | `slurm_user_*` (`username`), `slurm_account_*` (`account`) |
  | 1 | `slurm_partitions` | `slurm_partition_*` (`partition`) |
  | 1 | `slurm_nodes` | `slurm_node_*` (`node` = denali-1 … denali-16) |
  | 1 | `slurm_scheduler` | sdiag / backfill / scheduler stats |
  | **0** | `slurm_metrics` | down on :7002 |

  `slurm_account_fairshare` comes from a different target, `slurm-denali.ics.uci.edu:8080` (`job="slurm_metrics"`). It was sampled about every 2 min, with `denali_datalab.a` = **0** throughout, but it **stopped at 2026-12-11 00:58 UTC** (section 3d).
- **No series carries a job ID, job name, exit code or per-job node.** The ICS dashboards that would show this query metrics this Prometheus doesn't have, so they render empty:
  - "Slurm Cgroups" uses `cgroups_slurm_*{job_id=...}`.
  - "Slurm DashboardV2" uses `slurm_proc_cpu_usage{jobid}`.

  Both sit in the "To be fixed" folder. The live dashboards ("SLURM Dashboard" `slurm_generic` / `bX7jn6dZk`, "Slurm Native OpenMetrics") use only the aggregate series listed above.

### Exporter semantics, measured on 3 days of 1-min `query_range` for two busy users
- **Scrape interval: 60 s** for `slurm_jua`, `slurm_partitions` and `slurm_nodes`. The raw sample spacing (`metric[10m]` instant query) is 60.0 ± 0.004 s. Fairshare is about 120 s.
- **`slurm_user_jobs_{failed,timeout,outofmemory,cancelled,completed,preempted}` are current-queue gauges, not counters.** They count jobs that are in that state in `squeue` right now. They go down often (stephjy1 failed: 51 decreases in 3 days). A nonzero stretch typically lasts **about 5 min (max 12 min)**, which matches Slurm's `MinJobAge` (300 s) purge of finished jobs. A finished job is therefore visible for about 5 samples.
- **A user with no jobs in the queue has no series at all; the values don't drop to 0.** stephjy1 had 26 gaps, up to 4.5 h. In every gap all of the user's series vanish together, and the sample just before a gap is always a terminal state (`completed`/`failed`/`timeout` = 1). So "all my jobs ended" looks like a terminal gauge going up for about 5 min, then the series disappearing.
- `ctadler` has never appeared: no series for that username. `denali_datalab.a` exists only in fairshare; the account job series only list the 13 accounts that have had jobs.
- Because the history is kept for about 13 days, short blips are not lost between polls. A poll every 15 min can read the last 15 min of 1-min samples with `query_range` and still see a 5-min `failed=1` blip. **So polling does not need to be faster than the blip.**

### Exact queries that worked (all against `$B`)
```
# per-user state (absent = no jobs in queue)
{__name__=~"slurm_user_jobs_(running|pending|failed|timeout|outofmemory|cancelled|completed|preempted|node_failed|requeued)",instance="slurm-denali.ics.uci.edu:7002",username="ctadler"}
slurm_user_jobs_gpus_alloc{instance="slurm-denali.ics.uci.edu:7002",username="ctadler"}
# account level, and fairshare (other target)
slurm_account_jobs_running{instance="slurm-denali.ics.uci.edu:7002",account="denali_datalab.a"}
slurm_account_fairshare{account="denali_datalab.a"}                       # instance ...:8080
# queue depth and load
slurm_partition_jobs_pending{instance="slurm-denali.ics.uci.edu:7002",partition="spot.p"}
sum(slurm_node_gpus{instance="slurm-denali.ics.uci.edu:7002",node!~"denali-1[1-6]"}
  - slurm_node_gpus_alloc{instance="slurm-denali.ics.uci.edu:7002",node!~"denali-1[1-6]"})   # idle GPUs we may use
# exporter health
up{instance="slurm-denali.ics.uci.edu:7002"}
# history checks used above
topk(3, changes(slurm_user_jobs_failed{instance="slurm-denali.ics.uci.edu:7002"}[3d]))
count(max_over_time(slurm_user_jobs_failed{instance="slurm-denali.ics.uci.edu:7002"}[10d]) > 0)
min_over_time(timestamp(slurm_account_fairshare{account="denali_datalab.a"})[13d:1h])   # first sample
max_over_time(timestamp(slurm_account_fairshare{account="denali_datalab.a"})[13d:5m])   # last sample (not timestamp(last_over_time(...)))
```
Snapshot at 19:57 UTC: Denali has 128 GPUs (16 nodes × 8) with 49 allocated. Outside denali-[11-16] there are 80 GPUs, 59 of them idle. spot.p has 96 pending jobs.

### What we can learn
- Per user, each minute: how many of my jobs are running, pending, failed, timed out, OOMed, cancelled, completed, node-failed or preempted, and how many GPUs I hold.
- When the queue empties of my jobs, which shows as the series disappearing.
- Per node: allocated GPUs, CPUs and memory, and free memory (Slurm's view, not the hardware's).
- Per partition: pending and running counts and idle resources. Overall: nodes down/drain/fail and scheduler/backfill stats.
- Fairshare for `denali_datalab.a`, but only when its target is up. It stopped on 2026-12-11; before that it was 0.

### What we cannot learn
- Which job ID or array task changed state. Its name, exit code, reason or node.
- GPU utilization or GPU memory of any kind; DCGM/nvidia exporters don't exist for Denali.
- node_exporter data for Denali nodes (CPU, disk, network, `/tmp` space, temperatures).
- Per-job priority or queue position, and why a job is pending (Resources/Priority/QOS).
- Anything older than about 13 days.
- Counts are per user across all accounts and partitions. Anything else I run on Denali is mixed in.

## 2. What the NAS already gives us (existing `tsfm_adapt.monitor`)
`python -m tsfm_adapt.monitor poll` already reads, per job key (`<array>_<task>`):
- `status/jobs/<cluster>/<key>/{start,end,sigterm}-r<n>.json`. The end event includes `exit_reason` and per-run outcomes.
- `status/heartbeats/<cluster>/<key>.json`: phase, run ID, step, GPU memory, elapsed time.
- `jobs/<submission>/jobids.txt`.

It raises alerts for stale heartbeats, jobs that ended unfinished (with a ready resubmit line), not-started tasks, spend, throughput, disk, selection and duplicate DONEs. Logs are already on the NAS (`jobs/<sub>/logs/%A_%a.out`), so the log tail is free.

**The gaps are the cases where Slurm kills or never starts the job, so nothing writes an end event:**
- the cgroup OOM killer (SIGKILL, so no trap runs);
- a failure before the dispatcher writes `start` (NAS not mounted, image staging, bad `--export`);
- a node failure;
- a job stuck pending.

Today these surface only as "stale heartbeat" (about 30 min late) or "no start event after N h". Grafana closes most of these gaps, and the NAS adds the job identity Grafana lacks.

## 3. What was built (2026-12-17, approved by Coen)
Decisions: notifications go through Claude Code only (no third-party push). The sbatch marker ships with the next Denali release.

### 3a. Grafana check in the monitor: `src/tsfm_adapt/monitor/grafana.py`
- `python -m tsfm_adapt.monitor poll` calls `grafana.check()` whenever a Denali submission has a non-empty `jobids.txt`, or my series were present at the last poll. Otherwise it sends no requests.
  - `--grafana off` skips the check.
  - `--grafana on` forces it.
  - `report` never queries Grafana.
- **Requests:** one `query_range` per poll, from `last_end + 60 s` to now at step 60. The selector covers my `slurm_user_jobs_*` series plus the exporter's `up{job="slurm_jua"}`. That's about 100 requests a day at `/loop 15m`, at least 1 s apart.
- **State** lives under `"grafana"` in `status/monitor/state.json`: `last_end`, the last value of each gauge, `last_seen` (the last minute my series existed) and `present`.
- **Detection** (`detect()`, a pure function):
  - A positive step in `failed | timeout | outofmemory | node_failed | cancelled | preempted` means that many jobs entered the state.
  - Series missing at a minute when `up == 1` means 0 jobs. If they stay missing for 10 min or more, the queue is empty.
  - The window only advances to the last `up == 1` minute, so an exporter outage is caught up afterwards.
  - The window covers at most 24 h; a longer gap gives a `warn`.
- **Attribution** to NAS job keys, for a blip at *t*. A key is a candidate when:
  - it has a `start` event but no `end`, and its last heartbeat (or its start time) is before *t* + 3 min; or
  - its `end` is not `completed` and falls within [*t* − 10 min, *t* + 3 min]; or
  - it has an `sbatch-start` marker but no runner `start` event.

  When exactly one key matches, the alert includes its log tail. The fix line is a `sacct -j <ids> …` you can paste on denali-submit. With no match, the alert says the job died before its first NAS write, attaches the tails of the logs written near *t*, and gives an `squeue`/`sacct` fix line.
- **Severity**:
  - `outofmemory`, `failed`, `node_failed` and `timeout` are `alert`.
  - `preempted` and `cancelled` are `info`.
  - A job key requeued 3 or more times (from NAS `start` restart counts) is a `warn`.
  - Queue empty is `info` ("all finished") when every task is DONE. If tasks are unfinished it's an `alert`, with the resubmit line from `submit.sbatch_line`.
- **Tests:** `tests/test_monitor_grafana.py`, 11 offline tests. A fake Prometheus replays the measured exporter behaviour.
- **Live check, 2026-12-17:** with my username, one request and no alerts. With a busy user it read the current running/pending state correctly.

### 3b. sbatch start marker: `scripts/slurm/{grid_denali,denali_gates}.sbatch`
This is smaller than first proposed. Right before `exec bash …` each script writes `$NAS_ROOT/status/sbatch/denali/<array>_<task>/sbatch-start-r<restart>.json`, containing host, UTC time, restart count and submission.
- **No EXIT trap:** `exec` replaces the batch shell, so a trap would never run. Dropping `exec` would mean writing a signal-forwarding wrapper on the grid's critical path. The exit code is already captured one level down: `grid_job.sh` runs on the compute node and writes `end error "runner exit code <rc>"` when a runner dies (137 for an OOM kill).
- **Why a separate tree:** markers go in `status/sbatch/`, not `status/jobs/`, because `Monitor.events()` parses every JSON under `status/jobs/` as a full job event.
- **Status:** committed; it reaches Denali with the next release (the eval-batch release from STEP 2). Release 80425e1 (STEP 1 gates) does not have it, so for the gates the "died before the runner started" case falls back to log tails.

### 3c. Running it: Claude Code session on markov-2
- Open a Claude Code session in tmux on markov-2, in the repo, and run `/loop 15m` with `PYTHONPATH=src python -m tsfm_adapt.monitor poll`. The session pushes each printed alert, after reading the log tail and DONEs.
- A late or missed loop iteration loses nothing (up to 24 h), because the next poll reads the history since `last_end`.
- `systemctl --user` exists, but `Linger=no`, so tmux is the way to keep the session alive.
- Every alert is also written to `status/monitor/alerts/<date>.jsonl`.

### 3d. `python -m tsfm_adapt.monitor denali-load`
This sends 6 requests and prints one line. Live example:
`Denali: submit now | idle GPUs we may use 68/80 (excl. denali-[11-16]) | spot.p pending 96 | mine running 0 pending 0 GPUs 0 | fairshare ? | idle 24h p10/p50/p90 32/60/67`
- **Advice:** "submit now" if at least 8 GPUs are idle outside the `TSFM_SLURM_EXCLUDE` nodes.
- **Why spot.p pending isn't used:** 96 jobs were pending while 68 usable GPUs sat idle, so those jobs wait on their own limits, not on GPUs.
- **Caveat:** drained nodes count as idle, because node state isn't exported.
- **Fairshare shows "?":** its target (`slurm-denali.ics.uci.edu:8080`, `job="slurm_metrics"`) stopped reporting at **2026-12-11 00:58 UTC**. The earlier "sampled every ~2 min, last today" reading was wrong; `timestamp(last_over_time(…))` returns the evaluation time, not the sample's. Use `max_over_time(timestamp(slurm_account_fairshare{…})[13d:5m])` instead.
