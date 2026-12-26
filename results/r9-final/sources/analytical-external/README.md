# RA-LSBO v0.4 analytical benchmark: 20-seed external comparison

All 140 external trajectories reached N64: 7 algorithms, 20 paired seeds each (530001–530020), and 7,840 new charged analytical evaluations. The 20 frozen RA-LSBO comparator trajectories and their shared N8 rows are already tracked by the parent commit under `results/r9-final/analytical-v04`; their original reference is recorded in `report.json`.

`tables/checkpoint.csv` contains the N16/N32/N48/N64 comparisons; `tables/per_seed.csv` and `tables/progress.csv` contain individual results and coverage. The published tables match a fresh read-only run of the fixed summarizer. `evidence/` contains one archive per algorithm with the original selection/evaluation receipt chain, checkpoint seals, preflight and runtime logs, and per-file SHA-256 manifests. The root manifest covers the publication files. No evaluations were rerun for publication. `logs/` and `affinity.json` document the execution and pinned environments. The 40 value is the configured concurrency limit, not a measured peak.

The archived protocol and frozen benchmark remain unchanged. The checkpoint table reports raw sign-test p values; see the experiment protocol before drawing multiple-comparison conclusions.
