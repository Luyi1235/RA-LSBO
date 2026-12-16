# Case B cold margin development probe

Run run_probe.py in the same Windows Rcaide_vsp installation as the original experiment. Use --prepare-only for a zero-call check. The default command performs both preflights before evaluation. Do not run the five-arm run.py for this probe.

The archive at 98dbe41dd23928407c61f949e873f0796501f1f4 contains two runs with no feasible initialization. Read only each seed's eight shared evaluations and first Direct observation. Both seeds must reproduce the ninth design hash and phase before sharing its physical result. Do not use any future labels, resample initial points or replace the original results.

For engineering margins during the search for a first feasible design, use g=0 as GP prior mean. Divide exact signed margins by the root mean square distance to the constraint boundary. Use a fixed Matérn 5/2 kernel with length scale 0.5 on normalized features, unit variance and a 1e-4 nugget. This choice matches the energy component kernel scale and avoids estimating the output spread from a near-constant sample. With one observation, local predictions reflect its sign and distant predictions return toward 0.5. No observation still gives 0.5. Physical thresholds, completion and energy models and subsequent EI remain unchanged. These are development assumptions, not calibrated probability claims.

Run positions 10–32 of the original 64-call schedule in two parallel single-thread trajectories. The test measures time to first feasible, continued energy stops, stall violations and best feasible transport efficiency at 16, 24 and 32. It is exploratory because the seeds were selected for their failures. No generalization claim or replacement of the original six-seed estimates is allowed.

Outputs under D:/RA-LSBO/runs/x57-case-b-cold-margin-<short SHA> include per-seed logs. Restart with the original command and the same code. A started but unsettled task requires inspection. Result branches use results/x57-case-b-cold-margin-<short SHA>. The full five-arm experiment remains at dev/x57-case-b-formal64.
