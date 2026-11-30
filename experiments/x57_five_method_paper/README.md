# X-57 Formal320

Open the worktree in PyCharm and select `X57_Five_Methods_Formal320`. Each new run creates a separate timestamped batch. `--prepare-only` checks both environments, the five policies, the frozen roster, the compute cap, recovery and output without calling RCAIDE.

Resume with the same checkout and interpreters:

```powershell
& 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe' -B experiments/x57_five_method_paper/run.py --profile formal320 --workers 12 --resume --output 'D:\RA-LSBO\runs\x57-formal320-fresh-YYYYMMDD-HHMMSS'
```

The files under `tasks` are authoritative. Each task retains its frozen request, start receipt, worker response, and normalized settlement. The central ledger is reconstructed from those receipts when resuming. A complete response can be settled after the coordinator exits. Any started task without a recoverable response blocks its trajectory and is retained for inspection. GA freezes each generation and RNG state before dispatch. BO resumes by replaying and checking the proposals against their task identities.

Add `--publish-on-completion` to push the finished run to `results/<batch-id>`. To publish separately, pass the batch directory to `publish.py`. The archive contains the plan, checkpoint tables, report, launch logs when available, and compressed call ledgers by seed.
