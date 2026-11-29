"""Run the X-57 online mean-function fork with both native and risk-aware controls."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.x57_long_pair.run import ARMS, DATA, REPORT_HASH, SEEDS, read

CONTROL = ROOT / "results/x57-frozen-long-pair-c71c32c1-64/report.json"
CONTROL_HASH = "ccd9308487125ac5d262e60d0ebfdcb543b134ab805a9c028a70722f778ea6e0"


def export(current, control, end, output):
    matches = len(current["reused_matching_late_feedback"])
    charged = current["actual_rcaide_calls"]
    if (current["status"] != "complete" or current["checkpoint"] != end or
            current["reused_shared_calls"] != 48 or current["reused_online_prefix_calls"] != 288 or
            charged + matches != 12 * (end - 32)):
        raise ValueError("Incomplete fork or incorrect evaluation accounting")
    rows = []
    for seed in SEEDS:
        row = {"seed":seed, "checkpoint":end}
        for arm, label in zip(ARMS, ("lsbo", "ra")):
            base = control["per_seed"][seed][arm]["trajectory"][:end]
            flat = current["per_seed"][seed][arm]["trajectory"]
            if len(flat) != end or flat[:32] != base[:32]:
                raise ValueError(f"Prefix differs: {seed}/{arm}")
            for track, name in ((base,"learned"), (flat,"flat")):
                row[f"{label}_{name}_Wh"] = track[-1]["best_usable_Wh"]
                if end > 32:
                    row[f"{label}_{name}_mean_best_33_64_Wh"] = statistics.mean(
                        r["best_usable_Wh"] for r in track[32:])
        row["ra_flat_minus_ra_learned_Wh"] = row["ra_flat_Wh"] - row["ra_learned_Wh"]
        row["ra_flat_minus_lsbo_learned_Wh"] = row["ra_flat_Wh"] - row["lsbo_learned_Wh"]
        row["ra_flat_minus_lsbo_flat_Wh"] = row["ra_flat_Wh"] - row["lsbo_flat_Wh"]
        row["lsbo_flat_minus_lsbo_learned_Wh"] = row["lsbo_flat_Wh"] - row["lsbo_learned_Wh"]
        rows.append(row)
    with (output/f"paired_{end}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"checkpoint":end, "seeds":len(rows), "charged":charged, "matched_reuse":matches}
    for k in rows[0]:
        if "_minus_" in k:
            v = [r[k] for r in rows]
            summary[k] = {"mean":statistics.mean(v), "median":statistics.median(v),
                          "lower":sum(n < 0 for n in v), "equal":v.count(0), "higher":sum(n > 0 for n in v)}
    (output/f"summary_{end}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("D:/RA-LSBO"))
    args = parser.parse_args()
    root = args.workspace.resolve()
    module = ROOT/"results/x57-47p5-five-arm-checkpoint16/launcher/run.py"
    spec = importlib.util.spec_from_file_location("workstation_launcher", module)
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    qualification = root/"x57-qualification-v1-final/qualification_plan.json"
    for path, checksum in ((qualification, launch.PHYSICAL_PLAN_HASH), (DATA/"report.json", REPORT_HASH),
                           (CONTROL, CONTROL_HASH)):
        if not launch.matches(path, checksum):
            raise ValueError(f"Frozen input differs: {path}")
    control = read(CONTROL)
    if control["status"] != "complete" or control["checkpoint"] != 64:
        raise ValueError("Incomplete archived control")
    env = {**os.environ, **dict.fromkeys(launch.THREAD_VARS,"1"), "PYTHONUNBUFFERED":"1",
           "PYTHONIOENCODING":"utf-8", "PATH":str(Path(launch.git_exe()).parent)+os.pathsep+os.environ["PATH"]}
    code = launch.git(ROOT, "rev-parse", "HEAD").decode().strip()
    archive = launch.prepare_inputs(root/"x57-cold-start", root/"x57-cold-debug-publish/results",
                                    root/"x57-native-doe64-inputs"/launch.QUALIFICATION_SHA,
                                    launch.QUALIFICATION_SHA, launch.QUALIFICATION_INPUTS)
    output = root/("x57-flat-mean-online-"+code[:8])
    command = [sys.executable, "-B", str(ROOT/"run_x57_five_arm.py"), "--long-pair", "--flat-mean-fork",
               "--archive", str(archive), "--initial-replay", str(DATA), "--qualification-plan", str(qualification),
               "--external-python", sys.executable, "--output", str(output), "--execute-rcaide", "--workers", "12"]
    plan = output/"run_plan.json"
    current = launch.read_json(output/"report.json")
    if plan.exists():
        prior = read(plan)
        if prior["schema"] != "x57_flat_mean_fork_v1" or prior["code_sha"] != code:
            raise ValueError("Existing output belongs to another campaign")
    for end in (32, 64):
        if current.get("checkpoint", 0) > end:
            continue
        if current.get("checkpoint") != end or current.get("status") != "complete":
            rc = launch.run_stage(command, ROOT, output, end, plan.exists(), 12, env)
            if rc:
                return rc
            current = read(output/"report.json")
        export(current, control, end, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
