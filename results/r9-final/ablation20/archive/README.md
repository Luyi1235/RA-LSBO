# R9 Case A and Case B ablation results — 20 paired seeds through N64

120 trajectories, 6,720 online evaluations and 320 distinct shared N8 observations. Case A A1 is `complete_observations_only`; Case B A1 is `no_partial_energy`. A2 is `local_risk`; A3 is `no_risk_head`. The deprecated Case B new-A1 supplement and its derivatives are absent. No seed is dropped globally.

`checkpoints.csv` is computed from the included ledgers at N8/N16/N32/N48/N64. `evidence` contains gzip JSON-lines shards with source paths, raw receipts, validated result rows and references to the source plans and recovery provenance. The source plan bytes and SHA256 indexes are supplied in `sources.json`. The shared N8 cohort and paired RA-LSBO reference are pinned to `f6f582362ca0001181a720e7e46dc86a7a7c3f71`. Case A and Case B score scales differ; do not pool them. Verified postprocess rejections are charged calls without target labels.
