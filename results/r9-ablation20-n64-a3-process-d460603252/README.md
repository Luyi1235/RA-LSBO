# R9 replacement A3: process risk decision off

Case A and B each contain 20 paired seeds. Each trajectory reuses N1–N8 and evaluates N9–N64. Process forecasts remain trained in shadow mode; their decision weight is neutral. The dispatch limit remains 47,000 Wh. The solver wall limit is 3,600 seconds.

`caseA/` and `caseB/` contain unmodified N16/N32/N48/N64 exports, plans, preflight proposals and logs. Each `evidence/<seed>.jsonl.gz` contains 56 slot records with the exact UTF-8 file content and per-file SHA-256 for original task receipts, proposal audit, solver log and emitted diagnostics. `shared-n8.jsonl.gz` contains the validated shared rows from the reference commit in `report.json`; the original shared receipts and RA-LSBO comparator records remain in that pinned reference archive. Duplicated solver scratch inputs and lock files stay on the source server. No A1, A2 or legacy A3 run is included.
