# X-57 Formal320 risk ablations

The physical contract and full RA-LSBO trajectories come from result commit fca0e5748b498bf40863374bd5318846ae784a13. The original algorithm is based on 68b85343fc4ace000393b790fddf5a50bde3b963. The local input is the SHA-256 verified ZIP under archives/ra-lsbo-paper-main.

| Variant | Cumulative endpoint | New evaluations across six seeds |
| --- | ---: | ---: |
| No partial energy | 128 | 576 |
| No cross-branch completion | 128 | 576 |
| No risk head | 320 | 1728 |

All optimizers receive 32 shared records per seed and use a planning budget of 320. The mission is 47.5 nmi. Feasible objective attainment is measured at 47,500 Wh and the separate terminal-energy constraint cap is 47,000 Wh. The online performance GP uses the frozen mean setting for cumulative evaluation 33 and later.

Use the Rcaide_vsp interpreter. Run preflight.py for zero-RCAIDE validation. The PyCharm configuration X57_Formal320_Risk_Ablation starts a physical batch when selected and resumes the recorded output directory on subsequent launches. The default is at most 12 single-thread compute slots. On restart the coordinator checks for worker artifacts before dispatch. A started task with no recoverable response is preserved and stops its trajectory. Other trajectories can continue.

Run predictions.py --output OUTPUT for the same-history Brier analysis on designs actually visited by full RA-LSBO. Run report.py --batch OUTPUT for the paired checkpoint tables and figures. Positive paired differences mean lower energy for full RA-LSBO.

For publication, point predictions.py at the completed batch directory, then run publish.py OUTPUT.
