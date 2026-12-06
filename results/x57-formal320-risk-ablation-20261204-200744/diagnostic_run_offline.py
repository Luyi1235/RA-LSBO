"""Offline wrapper around the frozen X-57 risk prediction functions."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import sys
from types import SimpleNamespace

WORKSPACE = Path(r"D:\RA-LSBO")
CODE = WORKSPACE / "x57-formal320-risk-ablation"
sys.path.insert(0, str(CODE))
from experiments.x57_formal320_ablation import predictions as pred, preflight as pre
from experiments.x57_five_method_paper import run as formal
from experiments.x57_five_method_paper.durable import write
import torch

BATCH = WORKSPACE / "runs/x57-formal320-risk-ablation-20261204-200744"
ARCHIVE = WORKSPACE / "archives/ra-lsbo-paper-main" / f"{pre.RUN_NAME}-fca0e574.zip"
STAGE = BATCH / "offline-risk-audit"
SEED = 130363
ARMS = (formal.RA, "no_partial_energy", "no_cross_branch_completion")


def table(name, rows, dest=STAGE):
    target = dest / name
    temp = target.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(target)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_bytes())


def forecast(seed, plan, history):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    done = STAGE / f"scored_{seed}.csv"
    if done.exists() and [int(x["evaluation"]) for x in read_csv(done)] == list(range(33,129)):
        return seed
    with TemporaryDirectory(prefix=f"audit-{seed}-", dir=STAGE) as scratch, (
        STAGE / f"seed_{seed}.log"
    ).open("w", encoding="utf-8", buffering=1) as log, redirect_stdout(log), (
        STAGE / f"sealed_{seed}.csv"
    ).open("w", encoding="utf-8", newline="") as f:
        root = Path(scratch)
        problem, _, _, _ = formal.prepare(root, SimpleNamespace(workspace=WORKSPACE), formal.launcher_module())
        if plan["contract_id"] != problem.contract_id:
            raise ValueError("Frozen physical contract mismatch")
        rows = list(pred.predict_seed(problem, seed, history, root, 128, pred.Forecast(f)))
        table(done.name, rows)
    return seed


def compact_history(history):
    # The frozen adapter uses only candidate identity, feedback and selected
    # metrics during ask/tell. Keep archived rows intact for this replay.
    return history[:128]


def case_table(history):
    rows = []
    first = {}
    best = {arm: None for arm in ARMS}
    for position, ra in enumerate(history[:128], 1):
        for arm in ARMS:
            row = ra if arm == formal.RA or position <= 32 else read(
                BATCH / "tasks" / str(SEED) / arm / f"{position:03d}" / "settled.json")
            if row["evaluation"] != position or row["seed"] != SEED:
                raise ValueError("Unexpected case settlement identity")
            if position > 32 and row["arm"] != arm:
                raise ValueError("Unexpected case arm")
            f, p = row["feedback"], row["proposal"]
            if f["outcome"] == "infrastructure_error":
                raise ValueError("Invalid case settlement")
            if f["usable"]:
                value = f["objective_Wh"]
                best[arm] = value if best[arm] is None else min(best[arm], value)
            different = row["candidate_id"] != ra["candidate_id"]
            if different:
                first.setdefault(arm, position)
            violations = {k: v for k, v in f["constraints"].items() if v is not None and v > 0}
            violations.update({k: "verified_violation" for k in f.get("known_constraint_violations", ()) if k not in violations})
            rows.append(dict(seed=SEED, evaluation=position, arm=arm,
                             source_arm=row["arm"], candidate_id=row["candidate_id"],
                             differs_from_full_ra=different, phase=row["phase"],
                             source=p.get("source"), risk_stage=p.get("risk_stage"),
                             configuration=json.dumps(row["candidate"]["discrete"], sort_keys=True),
                             p_complete=p.get("p_complete"), p_usable_energy=p.get("p_usable_energy"),
                             engineering_log_probability=p.get("engineering_log_probability"),
                             completion=f["completion"], outcome=f["outcome"], usable=f["usable"],
                             verified_violations=json.dumps(violations, sort_keys=True),
                             objective_Wh=f["objective_Wh"], best_feasible_Wh=best[arm]))
    table("case_130363.csv", rows, BATCH)
    divergence = []
    for arm in ARMS[1:]:
        pos = first.get(arm)
        if pos:
            divergence.extend(dict(contrast=arm, **r) for r in rows if r["evaluation"] == pos and r["arm"] in (arm, formal.RA))
    if divergence:
        table("case_130363_first_divergence.csv", divergence, BATCH)
    write(BATCH / "case_130363_summary.json", dict(seed=SEED, arms=ARMS,
          first_divergence_vs_full_ra=first, best_feasible_128_Wh=best,
          note="Blank probabilities were not recorded at selection; blank completion denotes unknown. The case is descriptive; retain all six seeds in the aggregate."))
    print("Case:", first, best, flush=True)


def aggregate():
    rows, sealed = [], []
    for seed in formal.SEEDS:
        for row in read_csv(STAGE / f"scored_{seed}.csv"):
            for k in ("seed", "evaluation", "branch_history_n", "branch_completion_n"):
                row[k] = int(row[k])
            for k in ("energy_truth", "completion_truth"):
                row[k] = int(row[k]) if row[k] != "" else None
            for k in ("energy_full", "energy_exact_only", "completion_full", "completion_branch_only"):
                row[k] = float(row[k])
            rows.append(row)
        sealed.extend(read_csv(STAGE / f"sealed_{seed}.csv"))
    if len(rows) != 576 or len(sealed) != 576:
        raise ValueError("Prediction coverage mismatch")
    if [{k: "" if row[k] is None else str(row[k]) for k in sealed[0]} for row in rows] != sealed:
        raise ValueError("Sealed forecasts disagree with scored table")
    table("predictions_before_feedback.csv", sealed, BATCH)
    table("predictions.csv", rows, BATCH)
    table("brier_by_seed.csv", pred.summarize(rows), BATCH)


def main():
    STAGE.mkdir(exist_ok=True)
    write(STAGE / "status.json", {"status": "reading_archive", "workers": 6})
    plan, trajectories = pre.load_archive(ARCHIVE)
    case_table(trajectories[SEED])
    write(STAGE / "status.json", {"status": "predicting", "workers": 6})
    with ProcessPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(forecast, seed, plan, compact_history(history))
                 for seed, history in trajectories.items()]
        errors = {}
        for seed, future in zip(trajectories, tasks):
            try:
                future.result()
                print(f"Seed {seed}: 96 predictions complete.", flush=True)
            except Exception as exc:
                errors[str(seed)] = repr(exc)
        if errors:
            raise RuntimeError(errors)
    aggregate()
    write(STAGE / "status.json", {"status": "complete", "workers": 0, "predictions": 576,
                                  "new_rcaide_calls": 0})


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write(STAGE / "status.json", {"status": "error", "error": repr(exc)})
        raise
