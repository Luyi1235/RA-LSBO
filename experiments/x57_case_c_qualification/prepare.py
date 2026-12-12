"""Build a fixed-distance physics qualification roster from Formal320. No RCAIDE."""
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

SOURCE = "fca0e5748b498bf40863374bd5318846ae784a13"
ROOT = "results/x57-formal320-fresh-20261130-140519"
SEEDS = (104729, 130363, 155921, 196613, 230003, 262147)
DISTANCES = (52.5, 57.5)
CAP = 47000.0


def check(condition, message):
    if not condition:
        raise ValueError(message)


def blob(name):
    return subprocess.check_output(["git", "show", f"{SOURCE}:{ROOT}/{name}"])


def feasible(seed):
    import io
    seen = set()
    result = []
    complete = 0
    with gzip.GzipFile(fileobj=io.BytesIO(blob(f"calls_{seed}.jsonl.gz"))) as f:
        for line in f:
            row = json.loads(line)
            if row["event"] != "settled":
                continue
            task = row["task_id"]
            check(row["seed"] == seed and task not in seen, task)
            seen.add(task)
            y = row["feedback"]
            complete += int(y["objective_Wh"] is not None)
            if not y["usable"]:
                continue
            m = row["worker_result"]["metrics"]
            segments = m["mission_solver_segments"]
            check(m["mission_profile"]["cruise_distance_nmi"] == 47.5 and
                  len(segments) == 11 and all(s["converged"] for s in segments), task)
            cruise, = [s for s in segments if s["segment"] == "cruise"]
            bus, = cruise["electrical_summary"]
            check(m["terminal_energy_Wh"] <= CAP and bus["terminal_energy_Wh"] > 0, task)
            result.append(dict(seed=seed, task_id=task, candidate_id=row["candidate_id"],
                               candidate=row["candidate"], response_sha256=row["response_sha256"],
                               stored_Wh=y["objective_Wh"], terminal_Wh=m["terminal_energy_Wh"],
                               stall_g_mps=y["constraints"]["stall_speed"], final_soc=m["final_soc"],
                               cruise_only_terminal_Wh=bus["terminal_energy_Wh"]))
    check(len(seen) == 1472, seed)
    return sorted(result, key=lambda r: (r["stored_Wh"], r["candidate_id"], r["task_id"])), complete


def layout(row):
    return row["candidate"]["discrete"]["prop_layout"]


def summary(rows):
    # Hold all non-cruise consumption and cruise Wh/nmi fixed. No SOC or stall extrapolation.
    def count(d):
        return sum(r["terminal_Wh"] + (d - 47.5) * r["cruise_only_terminal_Wh"] / 47.5 <= CAP
                   for r in rows)
    return dict(n=len(rows), projected_terminal_cap_pass={str(d): count(d) for d in DISTANCES})


def main():
    roster, all_rows, near = [], [], []
    complete = 0
    for seed in SEEDS:
        rows, n = feasible(seed)
        complete += n
        all_rows.extend(rows)
        near.extend(r for r in rows if r["stored_Wh"] <= 1.01 * rows[0]["stored_Wh"])
        # No restriction by optimizer. The 0.5 m/s stratum is a sampling criterion only.
        groups = [
            ("best", rows[0]),
            ("distributed_stall_margin", next(r for r in rows if
                layout(r) == "leading_edge_distributed" and r["stall_g_mps"] <= -0.5)),
            ("wingtip_best", next(r for r in rows if layout(r) == "wingtip")),
            ("shared_best", next(r for r in rows if r["task_id"].split("/")[1] == "shared")),
        ]
        roster.extend(dict(stratum=g, **r) for g, r in groups)
    check((complete, len(all_rows)) == (5965, 3095), "Formal320 count mismatch")
    check(len({r["candidate_id"] for r in roster}) == 24, "roster design collision")
    groups = dict(all_feasible=all_rows, within_seed_1pct=near,
                  wingtip=[r for r in all_rows if layout(r) == "wingtip"],
                  shared=[r for r in all_rows if r["task_id"].split("/")[1] == "shared"],
                  qualified_for_probe=roster)
    plan = dict(source=SOURCE, source_path=ROOT, base_cruise_nmi=47.5,
                config_sha256=hashlib.sha256(blob("distance_47.5.json")).hexdigest(),
                probe_cruise_nmi=list(DISTANCES), terminal_cap_Wh=CAP,
                projected_only={k: summary(v) for k, v in groups.items()}, designs=roster)
    data = (json.dumps(plan, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    target = Path("roster.json")
    if target.exists():
        check(target.read_bytes().replace(b"\r\n", b"\n") == data, "existing roster differs")
    else:
        target.write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), plan["projected_only"])


if __name__ == "__main__":
    main()
