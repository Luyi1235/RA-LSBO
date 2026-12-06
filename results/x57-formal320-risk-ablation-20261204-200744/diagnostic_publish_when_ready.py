"""Publish the full batch after the existing simulation and offline audit finish."""
import json
import math
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\RA-LSBO")
CODE = ROOT / "x57-formal320-risk-ablation"
sys.path.insert(0, str(CODE))
from experiments.x57_five_method_paper.durable import write
from experiments.x57_five_method_paper.publish import publish
from experiments.x57_formal320_ablation.predictions import write_csv
from experiments.x57_formal320_ablation.preflight import NEW_CALLS
from run_offline import BATCH, STAGE, read_csv

STATUS = STAGE / "publication.json"


def read(path):
    return json.loads(path.read_bytes()) if path.exists() else {}


def main():
    while True:
        audit = read(STAGE / "status.json")
        report = read(BATCH / "report.json")
        if audit.get("status") == "error":
            raise RuntimeError(audit)
        if report.get("status") == "incomplete":
            raise RuntimeError("Physical report is incomplete; review errors and resume the original batch.")
        if audit.get("status") == "complete" and report.get("status") == "complete":
            break
        status = dict(status="waiting", diagnostic=audit.get("status", "pending"),
                      physical=report.get("status", "running_or_waiting_for_report"))
        if read(STATUS) != status:
            write(STATUS, status)
        time.sleep(60)
    if report["settled_total"] != NEW_CALLS:
        raise ValueError("Unexpected physical evaluation count")
    predictions = read_csv(BATCH / "predictions.csv")
    brier = read_csv(BATCH / "brier_by_seed.csv")
    sealed = read_csv(BATCH / "predictions_before_feedback.csv")
    case = read_csv(BATCH / "case_130363.csv")
    seeds = {104729, 130363, 155921, 196613, 230003, 262147}
    if ({(int(r["seed"]), int(r["evaluation"])) for r in predictions} !=
            {(s, i) for s in seeds for i in range(33, 129)} or len(predictions) != 576
            or len(sealed) != 576 or len(brier) != 12 or len(case) != 384):
        raise ValueError("Incomplete diagnostics")
    if any(not math.isfinite(float(r[k])) or not 0 <= float(r[k]) <= 1
           for r in predictions for k in ("energy_full", "energy_exact_only",
           "completion_full", "completion_branch_only")):
        raise ValueError("Invalid predictions")
    for name in ("convergence.pdf", "paired_deltas.pdf", "paired_320.csv"):
        # The coordinator commits its status JSON before it exports figures.
        for _ in range(120):
            if (BATCH / name).exists():
                break
            time.sleep(2)
        else:
            raise FileNotFoundError(name)
    names = ("launch.stdout.log", "launch.stderr.log")
    for name in names:
        for source in (BATCH.with_name(BATCH.name + "." + name), STAGE / name):
            if source.is_file():
                target = BATCH / (name if source.parent != STAGE else "offline." + name)
                shutil.copy2(source, target)
    for name in ("run_offline.py", "publish_when_ready.py"):
        shutil.copy2(STAGE / name, BATCH / ("diagnostic_" + name))
    write(STATUS, {"status": "publishing"})
    sha = publish(BATCH, expected_calls=NEW_CALLS, extra_patterns=(
        "predictions*.csv", "brier_by_seed.csv", "case_130363*",
        "convergence.*", "paired_deltas.*", "progress.log", "errors.json",
        "offline.launch.*.log", "diagnostic_*.py", "*.recovery.log"))
    write(STATUS, {"status": "published", "result_sha": sha,
                   "branch": "results/" + BATCH.name, "new_diagnostic_rcaide_calls": 0})
    print(sha, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write(STATUS, {"status": "error", "error": repr(exc)})
        raise
