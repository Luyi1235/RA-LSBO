"""Independent X-57 two-arm replication at checkpoints 32 and 64."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("lsbo_full_budget", "ra_lsbo_energy_interval")
SEEDS = tuple(range(2026112901, 2026112907))


def export(report, output):
    end = report["checkpoint"]
    count = 48 + 12 * (end - 8)
    if (report["status"] != "complete" or report["actual_rcaide_calls"] != count or
            report["reused_shared_calls"] or report["quality_target_Wh"] != 47500 or
            set(report["per_seed"]) != set(map(str, SEEDS)) or not 0 < report["peak_workers"] <= 12):
        raise ValueError("Incomplete confirmation or unexpected budget")
    late = {}
    seen = set()
    with (output/"calls.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["event"] != "settled":
                continue
            key = r["seed"], r["arm"], r["evaluation"]
            if key in seen:
                raise ValueError("Duplicate settlement")
            seen.add(key)
            if r["evaluation"] <= 32:
                continue
            if r["proposal"].get("performance_gp_use_learned_mean") is not False:
                raise ValueError("Incorrect late mean policy")
            fb = r["feedback"]
            margin = fb["constraints"].get("stall_speed")
            if fb["completion"] is True and margin is not None and margin > 0:
                pair = r["seed"], r["arm"]
                late[pair] = late.get(pair, 0) + 1
    expected = {(s, "shared", i) for s in SEEDS for i in range(1, 9)}
    expected.update((s, a, i) for s in SEEDS for a in ARMS for i in range(9, end+1))
    if seen != expected:
        raise ValueError("Unexpected settlement identities")
    rows = []
    for seed in SEEDS:
        tracks = report["per_seed"][str(seed)]
        row = {"seed":seed, "initial_usable":sum(r["usable"] for r in tracks["shared"]["trajectory"])}
        for arm, label in zip(ARMS, ("lsbo", "ra")):
            t = tracks[arm]
            path = t["trajectory"]
            if len(path) != end or path[:8] != tracks["shared"]["trajectory"]:
                raise ValueError("Initial observations or trajectory length differ")
            row[label+"_best_Wh"] = t["best_usable_Wh"]
            row[label+"_first_usable"] = t["first_usable_call"]
            row[label+"_first_target"] = t["first_quality_call"]
            if end == 64:
                values = [r["best_usable_Wh"] for r in path[32:]]
                row[label+"_late_mean_Wh"] = statistics.mean(values) if None not in values else None
                row[label+"_late_stall_violations"] = late.get((seed, arm), 0)
        l, r = row["lsbo_best_Wh"], row["ra_best_Wh"]
        row["ra_minus_lsbo_Wh"] = r-l if None not in (r,l) else None
        rows.append(row)
    with (output/f"paired_{end}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    gaps = [r["ra_minus_lsbo_Wh"] for r in rows if r["ra_minus_lsbo_Wh"] is not None]
    summary = {"checkpoint":end, "calls":count, "finite_pairs":len(gaps),
               "mean_paired_Wh":statistics.mean(gaps) if gaps else None,
               "median_paired_Wh":statistics.median(gaps) if gaps else None,
               "ra_lower_tied_higher":[sum(v < 0 for v in gaps), gaps.count(0), sum(v > 0 for v in gaps)]}
    for label in ("lsbo","ra"):
        summary[label+"_without_usable"] = sum(r[label+"_best_Wh"] is None for r in rows)
        summary[label+"_target_hits"] = sum(r[label+"_first_target"] is not None for r in rows)
    (output/f"summary_{end}.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("D:/RA-LSBO"))
    root = parser.parse_args().workspace.resolve()
    path = ROOT/"results/x57-47p5-five-arm-checkpoint16/launcher/run.py"
    spec = importlib.util.spec_from_file_location("workstation_launcher", path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    qualification = root/"x57-qualification-v1-final/qualification_plan.json"
    if not launcher.matches(qualification, launcher.PHYSICAL_PLAN_HASH):
        raise ValueError("Qualification plan changed")
    archive = launcher.prepare_inputs(root/"x57-cold-start", root/"x57-cold-debug-publish/results",
                                      root/"x57-native-doe64-inputs"/launcher.QUALIFICATION_SHA,
                                      launcher.QUALIFICATION_SHA, launcher.QUALIFICATION_INPUTS)
    code = launcher.git(ROOT, "rev-parse", "HEAD").decode().strip()
    output = root/("x57-flat-mean-confirmation-"+code[:8])
    env = {**os.environ, **dict.fromkeys(launcher.THREAD_VARS,"1"), "PYTHONUNBUFFERED":"1",
           "PYTHONIOENCODING":"utf-8", "PATH":str(Path(launcher.git_exe()).parent)+os.pathsep+os.environ["PATH"]}
    command = [sys.executable, "-B", str(ROOT/"run_x57_five_arm.py"), "--flat-mean-confirmation",
               "--archive", str(archive), "--qualification-plan", str(qualification), "--external-python", sys.executable,
               "--output", str(output), "--execute-rcaide", "--workers", "12"]
    plan = output/"run_plan.json"
    if plan.exists():
        state = launcher.read_json(plan)
        if (state["code_sha"],state["schema"]) != (code,"x57_flat_mean_confirmation_v1"):
            raise ValueError("Output belongs to another experiment")
    current = launcher.read_json(output/"report.json")
    for end in (32,64):
        if current.get("checkpoint",0) > end:
            continue
        if current.get("checkpoint") != end or current.get("status") != "complete":
            rc = launcher.run_stage(command, ROOT, output, end, plan.exists(), 12, env)
            if rc:
                return rc
            current = launcher.read_json(output/"report.json")
        export(current, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
