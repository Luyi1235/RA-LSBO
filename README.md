# X-57 R9 server comparison

Frozen code: `60d3d4ef8a609570c86dbb45b77642a6c0e1e701`
(`dev/r9-case1-case2-comparison-w72`).

* Case A qualification: 12 physical evaluations.
* Case A ablation and external comparison: 2,736 physical evaluations.
* Case B external comparison: 1,344 physical evaluations.

See `results/` for all reports, plans, trajectory tables and compressed call ledgers.
Case B N48 and N64 were paired against the workstation's pinned R9 reference
archives using only settled receipts; pairing launched no additional physical calls.
Earlier standalone `external-only` tables are retained as historical outputs.

`receipts/` contains per-trajectory original selection, request, response,
mass, timing, settlement and solver log files where produced. `provenance/`
records the environments, frozen-model hashes, reference metadata and run logs.
`publication.json` records counts and the SHA-256 of the full return archive on
the workstation, which also preserves auxiliary solver and optimizer artifacts.
