# X-57 early partial-energy feedback fork

Frozen sources: full RA result fca0e5748b498bf40863374bd5318846ae784a13,
ablation code 18c30eb18532c58b31f7aa5ac632fda5d4c23adc, and exact-only control result
02f9f6c81c03b3cf75902ca90964c309dbfef1df. Verify all six prefixes without RCAIDE
by running this directory's run.py with no arguments. After committing, run preflight
on that commit, push dev/x57-formal320-energy-prefix and use --physical --publish.
The same output directory resumes by replaying settled work. A started task with no
verified response is preserved without automatic redispatch.

This fork uses the original interval energy surrogate through decision 64, and
refits using exact energy data only starting at 65. Earlier lower bounds are
excluded from all fits after the switch. Neither completion risk nor the other
search settings change. Evaluation budget is 320; this study stops at 128.
The six sequential trajectories share a six-slot budget and run at below-normal
OS process priority to leave priority with the original no_risk_head run.

The full RA and the fork share their 64-evaluation prefix. The exact-only
control diverges after evaluation 32, so its step-64 incumbent can differ.
The reports show changes both relative to full RA's shared 64 benchmark and
relative to each method's own step-64 incumbent, in Wh. Positive means lower
energy. No new evaluations are made for either control.
