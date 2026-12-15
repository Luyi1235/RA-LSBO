"""Case B qualification. PyCharm Run dispatches 98 tasks, --prepare-only dispatches none."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.x57_case_c_payload import run as base
from experiments.x57_case_c_payload.prepare import checked, inputs, frozen_equations, wing_model
from experiments.x57_case_c_payload.mass import require
from experiments.x57_case_b_transport import payload as spec

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
from itertools import combinations
import json
from threading import Event
from time import monotonic

REFERENCE_SHA = "60206401793763d083210f8fd54666f725c81086e653413f7f63e13afcd50aa7"
CONTROLS = (0, 2)
ENTRY = HERE / "run.py"


def prepare(problem, physical, code, workers):
    original = frozen_equations(physical)
    points = json.loads(checked(HERE/"reference.json", REFERENCE_SHA))
    roster, refs, config = inputs()
    require(len(points) == len({r["candidate_id"] for r in points}) == 36, "Geometry roster")
    require(config["mission"]["cruise_distance_nmi"] == 47.5, "Task changed")
    tasks, checks, reused = [], [], []
    for i, r in enumerate(points):
        a = r["candidate"]
        pre = problem.precheck(a)
        require(problem.canonical(a) == a and problem.space.key(problem.candidate_class(**a)) == r["candidate_id"]
                and all(v <= 0 for v in pre.values()), "Geometry mismatch "+r["source"])
        wing = wing_model(a["continuous"])
        check = {}
        for mode, p in spec.LEVELS.items():
            if mode == "near" and r["stratum"] == "cold":
                continue
            fn, ledger = spec.sizing(original, p)
            check[mode] = ledger(float(fn(wing)))
            task = dict(task=f"{i:02d}-{mode}", mode=mode, design=i, payload_kg=p, code=code,
                        source=r["source"], contract=problem.contract_id, candidate=a, precheck=pre,
                        candidate_id=r["candidate_id"], config=config)
            if mode == "control" and i not in CONTROLS:
                f = r["feedback"]
                reused.append(dict(task=task["task"], design=i, mode=mode, source=r["source"],
                                   candidate_id=r["candidate_id"], layout=a["discrete"]["prop_layout"],
                                   outcome=f["outcome"], usable=f["usable"], stored_Wh=f["objective_Wh"],
                                   terminal_Wh=r["terminal_Wh"], final_soc=r["final_soc"],
                                   stall_g=f["constraints"]["stall_speed"], structure_g=f["constraints"]["structure"],
                                   terminal_lower_Wh=r["terminal_lower_Wh"], mass=check[mode], feedback=f,
                                   archive=r["archive"], response_sha256=r["response_sha256"]))
            else:
                tasks.append(task)
        require(abs(check["control"]["wing_kg"] - original(wing)) < 1e-8, "Reference wing changed")
        if i < 24:
            require(r["source"] == roster[i]["task_id"] and
                    abs(check["control"]["mission_kg"]-refs[r["source"]]["mass_kg"]) < 1e-6,
                    "Formal320 control changed")
        require(check["light"]["mission_kg"] < check["control"]["mission_kg"] < check["high"]["mission_kg"],
                "Invalid mass order")
        checks.append(check)
    require(len(tasks) == 98 and len(reused) == 34, "Budget mismatch")
    return dict(code=code, workers=workers, physics_sha256=base.MANIFEST, reference_sha256=REFERENCE_SHA,
                levels_kg=spec.LEVELS, tasks=tasks, reused=reused), checks


def validate(task, raw, audit, constraints, expected):
    from ra_lsbo.x57_residual import screened
    result = base.validate(task, raw, audit, constraints, expected)
    f = screened(dict(feedback=result["feedback"], worker_result=raw))["feedback"]
    result.update(feedback=f, outcome=f["outcome"], usable=f["usable"], stall_g=f["constraints"]["stall_speed"])
    if task["mode"] == "control":
        require(result["usable"], "Reference stall check failed")
    return result


def matrix(records):
    points = json.loads(checked(HERE/"reference.json", REFERENCE_SHA))
    cells = {(i, mode) for i, point in enumerate(points) for mode in spec.LEVELS
             if mode != "near" or point["stratum"] != "cold"}
    require(len(records) == len(cells) and {(r["design"], r["mode"]) for r in records} == cells,
            "Missing or repeated cells")
    rows = []
    for r in sorted(records, key=lambda r: (r["design"], r["mass"]["payload_kg"])):
        point = points[r["design"]]
        p = spec.LEVELS[r["mode"]]
        m = r["mass"]
        require(r["candidate_id"] == point["candidate_id"] and m["payload_kg"] == p and
                abs(m["mission_kg"] - (spec.FIXED+p+m["wing_kg"])) < 1e-6, "Wrong mass cell")
        f = r["feedback"]
        eta = spec.efficiency(p, r["stored_Wh"])
        require((eta is not None) == bool(f["completion"]) and (not r["usable"] or eta is not None),
                "Censored objective was filled or usable result lacks energy")
        failures = {k for k, v in f["constraints"].items() if v is not None and v > 0}
        failures.update(f.get("known_constraint_violations", []))
        rows.append(dict(design=r["design"], geometry=r["candidate_id"], source=r["source"],
                         group="cold" if point["stratum"]=="cold" else "historical", stratum=point["stratum"],
                         layout=r["layout"], reused="archive" in r, payload_kg=p, mission_kg=m["mission_kg"],
                         wing_kg=m["wing_kg"], outcome=r["outcome"], usable=r["usable"],
                         quarantine=f.get("stall_quarantine"), violations="|".join(sorted(failures)),
                         stall_g=r["stall_g"], structure_g=r["structure_g"], final_soc=r["final_soc"],
                         stored_Wh=r["stored_Wh"], terminal_Wh=r["terminal_Wh"],
                         lower_Wh=r["terminal_lower_Wh"], kg_per_kWh=eta,
                         cruise_credit_kg_km_per_kWh=eta*spec.CRUISE_KM if eta is not None else None,
                         feasible_score=eta if r["usable"] else None))
    return rows


def summarize(rows):
    def counts(group):
        return dict(n=len(group), usable=sum(r["usable"] for r in group),
                    outcomes=dict(Counter(r["outcome"] for r in group)),
                    violations=dict(Counter(k for r in group for k in r["violations"].split("|") if k)),
                    layouts=dict(Counter(r["layout"] for r in group if r["usable"])))

    groups = {}
    for name in ("cold", "historical", "all"):
        subset = [r for r in rows if name == "all" or r["group"] == name]
        levels = sorted({r["payload_kg"] for r in subset})
        by_mass = {str(p): counts([r for r in subset if r["payload_kg"] == p]) for p in levels}
        transitions = {}
        for lo, hi in combinations(levels, 2):
            pairs = [(a, b) for a in subset for b in subset if a["design"] == b["design"]
                     and a["payload_kg"] == lo and b["payload_kg"] == hi]
            exact = [(a,b) for a,b in pairs if a["kg_per_kWh"] is not None and b["kg_per_kWh"] is not None]
            joint = [(a,b) for a,b in exact if a["usable"] and b["usable"]]
            cross = [(a,b) for a in subset for b in subset if a["design"] != b["design"]
                     and a["usable"] and b["usable"] and a["payload_kg"] == lo and b["payload_kg"] == hi]
            transitions[f"{lo:g}->{hi:g}"] = dict(
                cross_design_pairs=len(cross),
                lighter_beats_heavier=sum(a["kg_per_kWh"] > b["kg_per_kWh"] for a,b in cross),
                n=len(pairs), exact=len(exact), joint_usable=len(joint),
                exact_efficiency_increases=sum(a["kg_per_kWh"] < b["kg_per_kWh"] for a,b in exact),
                joint_efficiency_increases=sum(a["kg_per_kWh"] < b["kg_per_kWh"] for a,b in joint),
                usable_to_unusable=sum(a["usable"] and not b["usable"] for a,b in pairs),
                unusable_to_usable=sum(not a["usable"] and b["usable"] for a,b in pairs))
        valid = [r for r in subset if r["usable"]]
        comparisons = [(a,b) for a in valid for b in valid if a["design"] != b["design"]
                       and a["payload_kg"] < b["payload_kg"]]
        winner = max(valid, key=lambda r:r["kg_per_kWh"], default=None)
        groups[name] = dict(by_payload=by_mass, transitions=transitions, best_sampled=winner,
                            cross_design_pairs=len(comparisons),
                            lighter_beats_heavier=sum(a["kg_per_kWh"] > b["kg_per_kWh"] for a,b in comparisons))
    return groups


def report(out, live, reused):
    rows = matrix(live+reused)
    events = sorted([(r["start"],1) for r in live]+[(r["finish"],-1) for r in live])
    active = peak = 0
    for _, delta in events:
        active += delta
        peak = max(active, peak)
    require(0 < peak <= 12 and not active and len(live)==98, "Concurrency or billing mismatch")
    with (out/"pairs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups = summarize(rows)
    base.write(out/"report.json", dict(total=len(live), reused=len(reused), peak=peak,
                                      groups=groups, records=sorted(live, key=lambda r:r["task"])))
    print(json.dumps(groups["all"], indent=2), flush=True)


def execute(out, problem, plan, checks):
    from experiments.x57_five_method_paper.durable import locked
    for claim in out.glob("*/started.json"):
        with locked(claim.parent/"worker.lock"):
            require(all((claim.parent/n).exists() for n in ("mass.json","response.json")),
                    "Unresolved previous launch. Inspect "+str(claim))
    rows, stop, start = [], Event(), monotonic()
    tasks = plan["tasks"]
    with ThreadPoolExecutor(max_workers=plan["workers"]) as pool:
        for control in (True, False):
            pending = {pool.submit(base.evaluate, out, task, problem.required_constraints, checks,
                                   stop, entry=ENTRY, validator=validate)
                       for task in tasks if (task["mode"]=="control") == control}
            while pending:
                done, pending = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
                for future in done:
                    row = future.result()
                    require(row is not None, "Worker stopped")
                    rows.append(row)
                n, total, elapsed = len(rows), len(tasks), monotonic()-start
                eta = round(elapsed*(total-n)/n) if n else "?"
                print(f"{n}/{total} ({n/total:.1%}) active <= {sum(f.running() for f in pending)} "
                      f"elapsed {elapsed:.0f}s ETA ~{eta}s", flush=True)
    base.verify_base()
    report(out, rows, plan["reused"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, choices=range(1,13))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return base.worker(args.worker, install=spec.install)
    from experiments.x57_five_method_paper.durable import locked
    code = base.git("rev-parse","HEAD")
    require(not base.git("status","--porcelain","--untracked-files=no"), "Tracked changes")
    out = Path("D:/RA-LSBO/runs") / ("x57-case-b-transport-"+code[:10])
    out.mkdir(parents=True, exist_ok=True)
    with locked(out/"coordinator.lock"):
        base.verify_base()
        problem = base.X57LiveProblem(base.PHYSICAL, base.HERE/"config.json", out/"unused")
        plan, checks = prepare(problem, base.PHYSICAL, code, args.workers)
        for name, data in (("plan",plan), ("mass_check",checks)):
            file = out/(name+".json")
            if file.exists():
                require(base.digest(base.read(file)) == base.digest(data), "Plan mismatch")
            else:
                base.write(file, data)
        print("VERIFIED_TRANSPORT_PLAN 24 x 4 + 12 x 3, 34 reused, 98 planned", out, flush=True)
        if args.prepare_only:
            return
        with locked(Path("D:/RA-LSBO/.x57-formal320.lock")):
            execute(out, problem, plan, checks)
        print("VERIFIED_CASE_B_TRANSPORT 98 physical, 34 archived", flush=True)
        if not args.no_push:
            base.publish(out, code, True)


if __name__ == "__main__":
    main()
