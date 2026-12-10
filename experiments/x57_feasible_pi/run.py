"""Online comparison of probability and magnitude of feasible improvement on X-57."""
import csv
import json
import os
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

from ra_lsbo.x57_formal_native import PI_ARMS

ENDS = dict.fromkeys(PI_ARMS, 128)


def export(batch, archived):
    metrics = []
    for seed, history in archived.items():
        for arm in (history[-1]["arm"], *PI_ARMS):
            rows = history[:128]
            if arm in PI_ARMS:
                rows = list(history[:32])
                for step in range(33, 129):
                    path = batch / "tasks" / str(seed) / arm / f"{step:03d}" / "settled.json"
                    row = json.loads(path.read_bytes())
                    if (row["seed"], row["evaluation"], row["arm"], row["charged"]) != (seed, step, arm, True):
                        raise ValueError(f"Invalid settlement for {seed}/{arm}/{step}")
                    rows.append(row)
            best = None
            target = None
            for step, row in enumerate(rows, 1):
                feedback = row["feedback"]
                if feedback["usable"]:
                    energy = feedback["objective_Wh"]
                    best = energy if best is None else min(best, energy)
                    if best <= 47500 and target is None:
                        target = step
                metrics.append(dict(seed=seed, arm=arm, step=step, best_feasible_Wh=best,
                                    first_target=target, usable=feedback["usable"]))
    # Positive differences favor the complete PI arm. Freeze the pilot decision
    # before any new outcomes arrive. Seeds used for diagnosis are development data.
    lookup = {(r["seed"], r["arm"], r["step"]): r["best_feasible_Wh"] for r in metrics}
    summaries = []
    for step in (48, 64, 96, 128):
        for comparator in (next(iter(archived.values()))[-1]["arm"], PI_ARMS[1]):
            paired = {seed: lookup[seed, comparator, step] - lookup[seed, PI_ARMS[0], step]
                      for seed in archived}
            summaries.append(dict(step=step, comparator=comparator, delta_Wh_by_seed=paired,
                                  mean_delta_Wh=mean(paired.values()), median_delta_Wh=median(paired.values()),
                                  wins=sum(x > 0 for x in paired.values()), ties=sum(x == 0 for x in paired.values())))
    primary = next(r for r in summaries if r["step"] == 128 and r["comparator"] not in PI_ARMS)
    decision = dict(primary_evaluation=128, comparator=primary["comparator"],
                    advance_to_independent_validation=primary["mean_delta_Wh"] > 0 and primary["wins"] >= 4)
    with (batch / "pilot_decision.json").open("w", encoding="utf-8") as stream:
        json.dump(decision, stream, indent=2, allow_nan=False)
    with (batch / "paired_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summaries, stream, indent=2, allow_nan=False)
    with (batch / "paired_curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)


def publish_batch(output):
    from experiments.x57_five_method_paper import run as formal
    from experiments.x57_five_method_paper.publish import publish

    sha = publish(output, expected_calls=1152,
                  extra_patterns=("paired_summary.json", "pilot_decision.json", "progress.log"))
    # The shared publisher is idempotent on an existing branch. Verify its
    # content before reporting an already-present branch as our own result.
    git = formal.launcher_module().git
    for name in ("run_plan.json", "paired_summary.json", "pilot_decision.json", "paired_curves.csv"):
        blob = git(ROOT, "show", f"{sha}:results/{output.name}/{name}")
        if blob.splitlines() != (output / name).read_bytes().splitlines():
            raise ValueError(f"Published {name} differs from the local result")
    print(f"Verified results/{output.name} {sha}", flush=True)


if __name__ == "__main__":
    from experiments.x57_formal320_ablation.run import main

    if sys.argv[1:2] == ["--publish-only"] and len(sys.argv) == 3:
        publish_batch(Path(sys.argv[2]).resolve())
        sys.exit(0)
    if len(sys.argv) == 1:
        sys.argv.append("--physical")
    batch = main(ends=ENDS, name="x57-feasible-pi-128", report_export=export)
    publish_batch(batch)
