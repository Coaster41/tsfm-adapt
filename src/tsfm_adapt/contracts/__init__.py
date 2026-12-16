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
"""

SCHEMA_VERSION = 1
