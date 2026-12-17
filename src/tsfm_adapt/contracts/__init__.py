"""Shared contracts between the data, train and infra worktrees (docs/CONTRACTS.md).

Owned by the lead session: a change here goes through the lead, bumps ``SCHEMA_VERSION`` when a
file format changes, and is mirrored in docs/CONTRACTS.md. Modules are light (stdlib + numpy;
pandas/pyarrow imported lazily) so the runner and monitor can import them without torch.

- ``hashing``   canonical JSON, file hashes, config hash
- ``seeding``   spec §1.2 SHA-256 seed rule and every key
- ``tables``    frozen-table schemas, paths and the loader API (data writes, train reads)
- ``runspec``   RunSpec / CellSpec, run IDs, protocol rows (M1)
- ``outputs``   per-run directory, DONE schema, forecast files, run record, atomic publish
- ``status``    heartbeat, job-event and attempt-marker schemas (runner writes, monitor reads)
- ``sidecar``   ΔW and adapter areas outside the run directories (M10) and the fp32 supersession markers

Writers set ``schema_version`` themselves; callers never pass it (M10).
"""

SCHEMA_VERSION = 2  # 2: forecasts float16 q/s_w + s_w (M10); no deployed file; ΔW/adapters out of run dirs
# Processed/frozen table manifests (``tables.write_manifest``/``verify_manifest``) have their own version: the table
# format did not change in M10, so the NAS manifests stay at 1. Run outputs, heartbeats, job records, sidecars use SCHEMA_VERSION.
TABLES_SCHEMA_VERSION = 1
