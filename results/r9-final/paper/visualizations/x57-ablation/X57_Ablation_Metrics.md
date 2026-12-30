# X-57 ablation metrics

This table replaces `Ablation-03-AUC-SD-Brier-AB`. Each case uses 20 seeds.

| Case | Method | Attainment AUC (%) ↑ | N64 sample SD ↓ | Online energy Brier ↓ | Scored / online |
| :--- | :--- | ---: | ---: | ---: | ---: |
| A | RA-LSBO | 60.36 | 0.5498 | 0.0099 | 1120 / 1120 |
| A | A1 | 52.47 | 1.1219 | 0.1356 | 1114 / 1120 |
| A | A2 | 45.61 | 1.0736 | 0.0366 | 1120 / 1120 |
| A | A3 | 51.89 | 0.7825 | 0.0134 | 1120 / 1120 |
| B | RA-LSBO | 47.82 | 0.0365 | 0.0194 | 1119 / 1120 |
| B | A1 | 42.87 | 0.0443 | 0.0269 | 1120 / 1120 |
| B | A2 | 31.18 | 0.0488 | 0.0412 | 1116 / 1120 |
| B | A3 | 38.16 | 0.0518 | 0.0237 | 1119 / 1120 |

- AUC is the mean target attainment over evaluations 1–64, on a common 101-target grid within each case.
- SD is across the 20 N64 best feasible objectives: kWh for Case A and transport utility for Case B.
- Brier uses each method’s own online energy predictions and observed outcomes (N9–64); missing prediction/label pairs are omitted. This is not a shared-test-set comparison.
- A1 is `complete_observations_only` for Case A and `no_partial_energy` for Case B. A2 is `local_risk`; A3 is `no_process_risk_decision`.

[Download full-precision CSV](X57_Ablation_Metrics.csv).
