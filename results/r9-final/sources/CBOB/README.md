# R9 CBOB results — Cases A and B

40 N64 trajectories: 20 seeds per case; 2,240 online slots and 320 distinct shared N8 observations. Only CBOB is included. The frozen code is `29f235fe46130ec77e4300a7f9165bc3a605ecf1` and the five-method paired reference is `f6f582362ca0001181a720e7e46dc86a7a7c3f71`. See `experiments/x57_arch/CBO20.md` in the pinned code for the authors’ GPy variant and adaptation protocol.

- `checkpoints.csv`: best usable observation and feasible count per seed, case and checkpoint. Do not pool the two score scales.
- `cbo_audit.csv`: physical and selection durations, native asks, rejections and paid random fallback reasons.
- `evidence/`: gzip JSON-lines with frozen requests, proposals, worker receipts, settlement, recovery provenance and shared N8. Includes the case plans and engine version metadata. Server verification reconstructed the planned requests, validated the physical receipts and audited each proposal against its prior history without launching workers.
- Case B seed 370003 N19 is a verified postprocess rejection, charged once without a synthesized training target. Its original receipts and the validated N20–N64 continuation are retained. Superseded timeout attempts are recorded separately and excluded from the 2,240 slots.
