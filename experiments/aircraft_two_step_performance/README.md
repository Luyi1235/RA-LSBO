# PR150 two-query replay

Run `run.py` in PyCharm with the `Rcaide_vsp` interpreter. The default archive root is `D:/LSBO` and must contain the sealed PR149 and PR150 checkouts named in `audit_aircraft_archived_prefixes.py`. The default run directory is `D:/RA-LSBO/runs/aircraft-two-step-performance` on the work machine. Use `--output` with a new directory to repeat a run after the default directory has been written. Open `Watch-Aircraft-Two-Step.cmd` to monitor the default run or pass `-OutputDir` followed by the alternate directory. The watcher reads a status file once per minute and stops at completion or failure.

The [frozen plan](plan.json) defines the shared target, feedback model and contrasts. A reproduces the archived interval completion rule. B maximizes modeled feasible target attainment on the next call. C uses the same three fitted heads and maximizes modeled attainment over the next two calls. The lookahead branches use model probabilities only. The actual second decision refits using the original precision of the selected first observation. The original EI modules are unchanged.

See the [archived results](../../results/aircraft-two-step-performance) for per-step decisions, trajectory outcomes and paired summaries.
