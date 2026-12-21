# Numerical tables · R9

Case A uses Wh (lower is better). Case B uses transport utility (higher is better). SD is the sample standard deviation across six seeds. W/T/L and mean paired change are from the perspective of RA-LSBO. Feasible counts and stops exclude N1–8 (336 calls per row). SCBO* denotes the screened adaptation. The RA-LSBO rows are reused across comparisons.

## External comparison

Case | Method | Mean | SD | Median | W/T/L | % change | Feasible | Stops
--- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---:
A | RA-LSBO | 42458.6 | 208.3 | 42388.6 | -- | -- | 270 | 2
A | logCEI | 44101.4 | 569.4 | 43997.4 | 6/0/0 | +3.716 | 165 | 25
A | Mixed GA | 45291.8 | 969.2 | 45210.7 | 6/0/0 | +6.217 | 272 | 32
A | SCBO* | 45762.8 | 656.7 | 45644.7 | 6/0/0 | +7.205 | 76 | 203
A | Random | 45875.0 | 323.8 | 45932.4 | 6/0/0 | +7.443 | 65 | 221
B | RA-LSBO | 1.82723 | 0.03053 | 1.83390 | -- | -- | 288 | 12
B | logCEI | 1.74613 | 0.03628 | 1.74852 | 6/0/0 | +4.669 | 152 | 23
B | Mixed GA | 1.73272 | 0.04598 | 1.73697 | 6/0/0 | +5.506 | 274 | 7
B | SCBO* | 1.69044 | 0.03350 | 1.68323 | 6/0/0 | +8.122 | 130 | 71
B | Random | 1.65684 | 0.04038 | 1.66633 | 6/0/0 | +10.351 | 115 | 85

## Ablation

Case | Method | Mean | SD | Median | W/T/L | % change | Feasible | Stops
--- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---:
A | RA-LSBO | 42458.6 | 208.3 | 42388.6 | -- | -- | 270 | 2
A | A1-new | 42976.5 | 803.9 | 42899.5 | 4/0/2 | +1.174 | 249 | 11
A | A2 | 43608.5 | 1139.2 | 43230.0 | 6/0/0 | +2.578 | 265 | 5
A | A3 | 42608.5 | 1008.5 | 42426.0 | 2/0/4 | +0.302 | 282 | 0
B | RA-LSBO | 1.82723 | 0.03053 | 1.83390 | -- | -- | 288 | 12
B | A1-old | 1.82505 | 0.03501 | 1.81092 | 3/0/3 | +0.134 | 285 | 16
B | A2 | 1.78360 | 0.04353 | 1.77944 | 6/0/0 | +2.487 | 267 | 28
B | A3 | 1.81777 | 0.05751 | 1.81087 | 5/0/1 | +0.597 | 283 | 13

## First feasible evaluation

Each entry is an evaluation index. The last columns count seeds with at least one feasible design.

Case | Method | 104729 | 130363 | 155921 | 196613 | 230003 | 262147 | N8 | N16 | N32
--- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---:
A | RA-LSBO | 5 | 19 | 6 | 2 | 1 | 6 | 5/6 | 5/6 | 6/6
A | logCEI | 5 | 9 | 6 | 2 | 1 | 6 | 5/6 | 6/6 | 6/6
A | Mixed GA | 5 | 13 | 6 | 2 | 1 | 6 | 5/6 | 6/6 | 6/6
A | SCBO* | 5 | 9 | 6 | 2 | 1 | 6 | 5/6 | 6/6 | 6/6
A | Random | 5 | 19 | 6 | 2 | 1 | 6 | 5/6 | 5/6 | 6/6
A | A1-new | 5 | 9 | 6 | 2 | 1 | 6 | 5/6 | 6/6 | 6/6
A | A2 | 5 | 9 | 6 | 2 | 1 | 6 | 5/6 | 6/6 | 6/6
A | A3 | 5 | 9 | 6 | 2 | 1 | 6 | 5/6 | 6/6 | 6/6
B | RA-LSBO | 10 | 1 | 3 | 2 | 1 | 2 | 5/6 | 6/6 | 6/6
B | logCEI | 9 | 1 | 3 | 2 | 1 | 2 | 5/6 | 6/6 | 6/6
B | Mixed GA | 13 | 1 | 3 | 2 | 1 | 2 | 5/6 | 6/6 | 6/6
B | SCBO* | 9 | 1 | 3 | 2 | 1 | 2 | 5/6 | 6/6 | 6/6
B | Random | 9 | 1 | 3 | 2 | 1 | 2 | 5/6 | 6/6 | 6/6
B | A1-old | 10 | 1 | 3 | 2 | 1 | 2 | 5/6 | 6/6 | 6/6
B | A2 | 9 | 1 | 3 | 2 | 1 | 2 | 5/6 | 6/6 | 6/6
B | A3 | 10 | 1 | 3 | 2 | 1 | 2 | 5/6 | 6/6 | 6/6

## Case B reward sensitivity

Mean of per-seed maxima over the same feasible designs. The zero-weight column reports kg/kWh.

Method | 0 | 0.5 | 1
--- | ---: | ---: | ---:
RA-LSBO | 1.816009 | 1.821621 | 1.827233
logCEI | 1.734000 | 1.740066 | 1.746132
Mixed GA | 1.711023 | 1.721463 | 1.732722
SCBO* | 1.676430 | 1.683119 | 1.690439
Random | 1.645128 | 1.650942 | 1.656839
A1-old | 1.816146 | 1.820599 | 1.825051
A2 | 1.772776 | 1.778158 | 1.783604
A3 | 1.804521 | 1.811029 | 1.817768

## RA-LSBO designs at N64

One best feasible design per seed. The full candidate IDs and eight continuous coordinates are in [geometry.csv](geometry.csv).

Case | Seed | Layout | Payload (kg) | Area (m²) | Aspect ratio | Selected at | Best value
--- | ---: | --- | ---: | ---: | ---: | ---: | ---:
A | 104729 | Distributed | 41.0 | 9.000 | 11.604 | 54 | 42245.3
A | 130363 | Distributed | 41.0 | 9.542 | 11.579 | 64 | 42303.9
A | 155921 | Distributed | 41.0 | 10.616 | 11.522 | 64 | 42647.3
A | 196613 | Distributed | 41.0 | 9.893 | 11.526 | 63 | 42777.8
A | 230003 | Distributed | 41.0 | 9.672 | 12.405 | 64 | 42377.2
A | 262147 | Distributed | 41.0 | 9.476 | 11.789 | 48 | 42400.0
B | 104729 | Wingtip | 82.0 | 11.195 | 11.550 | 64 | 1.79028
B | 130363 | Tip + lift | 82.0 | 11.073 | 11.522 | 64 | 1.84772
B | 155921 | Distributed | 82.0 | 10.343 | 11.791 | 64 | 1.85391
B | 196613 | Tip + lift | 82.0 | 11.101 | 12.383 | 64 | 1.82008
B | 230003 | Distributed | 82.0 | 10.236 | 11.522 | 64 | 1.85816
B | 262147 | Tip + lift | 82.0 | 10.933 | 9.314 | 64 | 1.79325
