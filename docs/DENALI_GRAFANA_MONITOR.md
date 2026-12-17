# Denali job monitoring through ICS Grafana: findings and design proposal

Explored 2026-12-17 from markov-2, read-only. Each request was a single `curl` with 2–3 s sleeps between requests; about 40 requests in total. Nothing has been built yet: the design in section 3 is waiting for Coen's OK.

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

  `slurm_account_fairshare` comes from a different target, `slurm-denali.ics.uci.edu:8080` (`job="slurm_metrics"`). It is sampled about every 2 min, and `denali_datalab.a` = **0** for all 13 days.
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
min_over_time(timestamp(slurm_account_fairshare{account="denali_datalab.a"})[13d:1h])
```
Snapshot at 19:57 UTC: Denali has 128 GPUs (16 nodes × 8) with 49 allocated. Outside denali-[11-16] there are 80 GPUs, 59 of them idle. spot.p has 96 pending jobs.

### What we can learn
- Per user, each minute: how many of my jobs are running, pending, failed, timed out, OOMed, cancelled, completed, node-failed or preempted, and how many GPUs I hold.
- When the queue empties of my jobs, which shows as the series disappearing.
- Per node: allocated GPUs, CPUs and memory, and free memory (Slurm's view, not the hardware's).
- Per partition: pending and running counts and idle resources. Overall: nodes down/drain/fail and scheduler/backfill stats.
- Fairshare for `denali_datalab.a` (0 so far; probably meaningful only once usage is charged).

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

## 3. Proposed design (not built)

### 3a. A Grafana check inside the existing monitor
- New module `tsfm_adapt/monitor/grafana.py`, with `check_denali(state)` called from `Monitor.poll()` when `cluster=denali` submissions exist (so it costs nothing until then).
  - Each poll sends **one** `query_range` for the per-user state selector above, from `last_end` to now, at step 60. It also sends 3 instant queries: `up`, idle GPUs and spot.p pending. That's about 4 requests per poll, about 400 a day at a 15-min poll.
- **State** goes in `status/monitor/state.json` under `"grafana"`: `last_end` (the timestamp of the last sample seen), the last value of each gauge, and `last_present` (whether the series existed).
- **Event detection** runs on the 1-min samples since `last_end`:
  - A **new terminal job** is a positive step in `failed|timeout|outofmemory|node_failed|cancelled|preempted`. The increment is the count. This undercounts only if one job enters and another leaves the same state within the same minute.
  - `completed` steps are counted for progress only and don't raise alerts.
  - **Queue empty** means the series were present before and absent now. Prometheus only says absent if there have been no samples for 5 min. The check confirms with `absent_over_time(slurm_user_jobs_running{...}[10m])`.
  - **Exporter down**: `up == 0` or no samples for 10 min sends one `info` alert, and the check holds `last_end` so nothing is missed when the exporter comes back (as long as that's within ~13 days).
- **Attribution against the NAS**: for each terminal blip at time *t*, the check matches Denali job keys that have a `start` but no `end` event and whose heartbeat stopped advancing near *t* (±3 min). Then:
  - Exactly one candidate: the alert names the job key and submission, attaches the last 20 lines of `jobs/<sub>/logs/<key>.out`, and carries the existing resubmit line.
  - Several candidates (a whole array died): one alert lists them all.
  - No candidate: the job failed before its first NAS write. The alert says so, lists the tasks with no start event, and attaches the log tails of the newest `.out` files.
- **Severity**:
  - `outofmemory`, `failed`, `node_failed` and `timeout` raise an `alert`.
  - `preempted`/`cancelled` raise `info`, because spot.p preemption is expected and handled by `--requeue`. If the same key is preempted 3 or more times, the check raises a `warn`.
  - "All my Denali jobs have finished" is an `info` (a finish notification). It's suppressed while `jobids.txt` shows tasks that haven't started yet.

### 3b. Minimal sbatch template change
This closes the OOM, timeout and pre-start gaps that Grafana can only count. It goes in `denali_gates.sbatch` and `grid_denali.sbatch` (the bridge also uses `grid_denali.sbatch`), about 6 lines at the very top, before any staging:
```bash
K=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}; D=$NAS_ROOT/status/jobs/denali/$K; R=${SLURM_RESTART_COUNT:-0}
mkdir -p "$D" && printf '{"event":"sbatch_start","utc":"%s","host":"%s","restart_count":%s}\n' "$(date -u +%FT%TZ)" "$(hostname -s)" "$R" > "$D/sbatch-start-r$R.json"
trap 'rc=$?; printf "{\"event\":\"sbatch_exit\",\"utc\":\"%s\",\"rc\":%s,\"restart_count\":%s}\n" "$(date -u +%FT%TZ)" $rc $R > "$D/sbatch-exit-r$R.json"' EXIT
```
- The outer batch shell survives when a child is cgroup-OOM-killed, so its EXIT trap records `rc=137`.
- At timeout, the existing `--signal=B:USR1@300` path already writes `end`.
- A missing `sbatch-start` together with a Grafana `failed` blip means the job died before bash ran, or the NAS wasn't mounted on that node.
- The monitor reads these two files next to the existing events. Old submissions without them keep working.
- This is a release change, so it can be part of the eval-batch release that STEP 2 needs anyway.

### 3c. Running it on markov-2: Claude Code does the polling and notification
- **Recommended:** a long-lived Claude Code session on markov-2 (inside tmux, so it survives disconnects) runs `/loop 15m` with `python -m tsfm_adapt.monitor poll`.
  - `poll` already prints only *new* alerts, each with its fix line, and keeps the de-duplication state on the NAS. The session sends each printed block as a push notification to your phone, and it can investigate before you look (read the log tail, check DONEs, draft the resubmit line).
  - Nothing runs on Denali, and there is no cron job.
  - Because detection reads history with `query_range`, a missed or late loop iteration loses nothing: the next poll catches up from `last_end`.
- **Fallback if the session dies:** `systemctl --user` is available, but `Linger=no`. A user timer would stop at logout unless ICS enables lingering, so tmux is the practical option. The alerts are also always written to `status/monitor/alerts/<date>.jsonl` on the NAS. A fresh session picks up from `state.json` with no gap.
- **Fully autonomous alternative, not recommended for now:** tmux plus a `while sleep 900` shell loop that posts to a push service such as ntfy. That sends job details to a third-party service, so it needs your OK, and it loses the investigation step.

### 3d. Optional "should I submit now?"
`python -m tsfm_adapt.monitor denali-load` would print one line, for example: `idle GPUs we can use: 59/80 (excl. denali-[11-16]); spot.p pending: 96; my running/pending: 0/0; fairshare 0`.
- Advice: "submit" if idle ≥ 8 and spot.p pending is under about 50. "expect queueing" otherwise.
- The thresholds are guesses until we watch a few days of data. Idle GPUs don't guarantee spot.p can schedule there, because node-to-partition mapping isn't exported.
- Optionally, `report` could add a 24-h p10/p50 of idle GPUs, to pick submission times.

### Open for Coen
1. OK to build 3a + 3d now (no release needed, markov-2 only)?
2. OK to put the 3b sbatch lines into the next Denali release (the eval-batch one)?
3. Notifications: is Claude Code push via the `/loop` session enough, or do you also want ntfy (third-party)?
