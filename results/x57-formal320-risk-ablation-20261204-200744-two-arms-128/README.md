# X-57 Formal320 risk ablation: completed 128-evaluation arms

This archive contains the completed no_partial_energy and no_cross_branch_completion arms only. The no_risk_head trajectory and the full same-history prediction analysis are outside this snapshot. run_plan.json is the unchanged plan of the parent campaign.

- Frozen code: 18c30eb18532c58b31f7aa5ac632fda5d4c23adc
- Shared initialization and full RA-LSBO reference: fca0e5748b498bf40863374bd5318846ae784a13
- Six seeds, 192 reused shared observations, and 1,152 new charged evaluations in this snapshot.
- calls_<seed>.jsonl.gz contains one dispatch intent, worker start, and settlement per archived task.
- paired_48.csv, paired_64.csv, and paired_128.csv compare each archived arm against full RA-LSBO. A positive variant-minus-full-RA energy difference favors full RA-LSBO; wins and losses are reported from the perspective of full RA-LSBO.
- The target of 47,500 Wh is for the best feasible design objective; the separate terminal-energy cap is 47,000 Wh.
