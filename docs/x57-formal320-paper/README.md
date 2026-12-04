# RA-LSBO paper: X-57 Formal320 main experiment

The figures use the six paired seeds from the 47.5 nmi X-57 Formal320 experiment. Each seed shares 32 initialization evaluations across five methods. Each method then has its own trajectory to a total of 320 evaluations.

- Source commit: `fca0e5748b498bf40863374bd5318846ae784a13`
- [Frozen result directory](../../results/x57-formal320-fresh-20261130-140519/)
- [Plotting script](plot_formal320.py)

| Figure | PDF | PNG | Source data |
| --- | --- | --- | --- |
| Best feasible energy versus cumulative evaluations | [PDF](01_best_feasible_energy.pdf) | [PNG](01_best_feasible_energy.png) | [CSV](01_best_feasible_energy.csv) |
| Paired RA-LSBO at 128 versus four baselines at 320 | [PDF](02_paired_ra128_vs_baselines320.pdf) | [PNG](02_paired_ra128_vs_baselines320.png) | [CSV](02_paired_ra128_vs_baselines320.csv) |
| Cumulative attainment of 47,500 Wh | [PDF](03_target_attainment.pdf) | [PNG](03_target_attainment.png) | [CSV](03_target_attainment.csv) |

Best feasible energy is the cumulative minimum of the exact objective among usable settlements. Figure 1 shows the arithmetic mean and the 25th to 75th percentiles across the six seeds at each evaluation. Quartiles use linear interpolation. Figure 2 compares methods within each seed. Its CSV reports baseline energy minus RA-LSBO energy, with positive values favoring RA-LSBO. Figure 3 counts a seed from the first evaluation where its best feasible energy is at or below 47,500 Wh. At evaluation 32, four of six seeds meet the target and all six have a feasible design. Methods can share the same step path, as indicated by different markers along overlapping segments.

The script rebuilds the trajectories from 8,832 unique charged settlements and verifies 180 seed/method rows from the archived tables at evaluations 32, 48, 64, 128, 256 and 320. It checks best energy, first feasible and first target evaluation positions and candidate IDs, and initialization feasibility counts. No new RCAIDE evaluations are needed.

Run from the repository root with Python, NumPy and Matplotlib. The published figures were drawn with NumPy 2.0.2, Matplotlib 3.9.4 and TeX Gyre Heros. Supply the TTF directory with `--font-dir` to match the typography. Otherwise the script uses an available fallback font.

```sh
python -B docs/x57-formal320-paper/plot_formal320.py
```
