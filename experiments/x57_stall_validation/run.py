"""Case A and Case C. Challenge the three-mesh median against a separate fourth discretization."""
import argparse
import math
import sys
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from statistics import median

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parents[2]))
from experiments.x57_stall_probe import run as probe
from experiments.x57_stall_probe.run import read, write, require, git, CONFIG, PHYSICAL, verify_base, X57LiveProblem

MESHES = ((48, 5), (40, 5), (56, 5), (64, 6))
LIMIT = 31.4
SOURCES = ["fca0e5748b498bf40863374bd5318846ae784a13", probe.SOURCE, "215dc1b4c280a0d60fda1bd0072a6a05154a02aa"]
N = 36


def tasks(problem):
    refs = read(ENTRY.with_name("refs.json"))
    require([r["i"] for r in refs] == list(range(1,N+1)), "Unexpected design order")
    require(len({(r["candidate_id"],r["arm"] if r["group"]=="payload" else None) for r in refs}) == N, "Duplicate design")
    for ref in refs:
        c = ref["candidate"]
        require(problem.canonical(c) == c and
                problem.space.key(problem.candidate_class(**c)) == ref["candidate_id"]
                and all(v <= 0 for v in problem.precheck(c).values()), "Invalid candidate")
    require(len(refs[:12]) == 12 and all(r["group"] != "payload" for r in refs[:12]), "Unexpected Case A")
    for n,h in zip(refs[12::2],refs[13::2]):
        require(n["group"] == h["group"] == "payload" and n["arm"] == "normal"
                and h["arm"] == "heavy" and n["index"] == h["index"]
                and n["candidate"] == h["candidate"] and abs(h["mass_kg"]-n["mass_kg"]-13.255)<1e-6,
                "Unexpected load pair")
    return refs


def summarize(trace):
    """A provisional statistic only. The check grid never enters the training candidate."""
    rows = trace["grids"]
    if not trace["reference_match"] or not trace["grids_verified"]:
        return dict(valid=False, issue="reproduction or mesh check failed")
    if [(r["span"],r["chord"]) for r in rows] != list(MESHES):
        return dict(valid=False, issue="mesh mismatch")
    for r in rows:
        if (r.get("probe_error") or r.get("instrument_error") or not r.get("paired")
                or len(r["systems"]) != 2 or any(t["factor_status"] or t["condition_status"]
                or t["rcond1"] <= 0 for t in r["systems"])):
            return dict(valid=False, issue="invalid VLM record")
        for field in ("rpm_ratio", "dry_stall_speed_mps", "equivalent_stall_speed_mps",
                      "powered_stall_constraint", "delta_cl"):
            if r.get(field) is None or not math.isfinite(r[field]):
                return dict(valid=False, issue="missing "+field)
        if (abs(r["rpm_ratio"]-rows[0]["rpm_ratio"])>1e-10 or
                abs(r["dry_stall_speed_mps"]-rows[0]["dry_stall_speed_mps"])>1e-8 or
                abs(r["equivalent_stall_speed_mps"]-LIMIT-r["powered_stall_constraint"])>1e-7):
            return dict(valid=False, issue="inconsistent low-speed state")
    speeds = [r["equivalent_stall_speed_mps"] for r in rows]
    primary = speeds[:3]
    v, check = median(primary), speeds[3]
    return dict(valid=True, original=primary[0], median3=v, check=check,
                median_margin=v-LIMIT, split=min(primary)<=LIMIT<max(primary),
                original_check_disagree=(primary[0]<=LIMIT)!=(check<=LIMIT),
                median_check_disagree=(v<=LIMIT)!=(check<=LIMIT),
                changed=(primary[0]<=LIMIT)!=(v<=LIMIT),
                original_abs_gap=abs(primary[0]-check), median_abs_gap=abs(v-check),
                speeds=speeds, spread=max(primary)-min(primary))


def mass_matches(row, ref):
    audit = row.get("mass_audit")
    if ref["group"] != "payload":
        return audit is None
    from ra_lsbo.x57_energy_stop import MISSION_SEGMENTS
    if not audit or "mass" not in audit:
        return False
    segments = audit["segments"]
    return (abs(audit["mass"]["mission_kg"]-ref["mass_kg"]) < 1e-6
            and [s["tag"] for s in segments] == list(MISSION_SEGMENTS)
            and all(abs(s[k]-ref["mass_kg"]) < 1e-6 for s in segments for k in ("minimum_kg","maximum_kg")))


def payload_pairs(output):
    pairs = []
    for n,h in zip(output[12::2],output[13::2]):
        a,b = n["summary"],h["summary"]
        rec = dict(design=n["evaluation"], valid=a["valid"] and b["valid"])
        if rec["valid"]:
            for k in ("original","median3","check"):
                rec[k] = dict(normal_pass=a[k]<=LIMIT, heavy_pass=b[k]<=LIMIT,
                              change_to_violation=a[k]<=LIMIT<b[k], speed_shift=b[k]-a[k])
            rec["all_grids_change"] = all(x<=LIMIT<y for x,y in zip(a["speeds"],b["speeds"]))
        pairs.append(rec)
    return pairs


def report(refs, rows):
    lookup = {r["i"]:r for r in rows}
    require(len(lookup) == len(rows) == N, "Missing result")
    output = []
    for ref in refs:
        row = lookup[ref["i"]]
        summary = summarize(row)
        if not mass_matches(row, ref):
            summary = dict(valid=False, issue="mass mismatch")
        output.append(dict(i=ref["i"], group=ref["group"], arm=ref["arm"], seed=ref["seed"],
                           evaluation=ref["index"], summary=summary, audit=row))
    groups = {}
    for name in ("extreme", "boundary", "control", "incumbent", "payload"):
        a = [r["summary"] for r in output if r["group"] == name and r["summary"]["valid"]]
        groups[name] = dict(valid=len(a), **{k:sum(r[k] for r in a) for k in
                 ("changed","split","original_check_disagree","median_check_disagree")})
    events = sorted([(r["receipt"]["start"],1) for r in rows]+[(r["finish"],-1) for r in rows])
    peak = active = 0
    for _,step in events:
        active += step
        peak = max(peak,active)
    return dict(verified=all(r["summary"]["valid"] for r in output), calls=len(rows),
                peak=peak, paired_checks=sum(len(r["grids"]) for r in rows),
                groups=groups, payload_pairs=payload_pairs(output), records=output, scope="diagnostic only, comparison grid is not ground truth")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    if args.worker:
        return probe.worker(args.worker, MESHES)
    from experiments.x57_five_method_paper.durable import locked
    code = git("rev-parse","HEAD")
    require(not git("status","--porcelain","--untracked-files=no"),"Tracked changes")
    out = Path("D:/RA-LSBO/runs")/("x57-stall-validation-"+code[:10])
    out.mkdir(exist_ok=True,parents=True)
    with locked(out/"coordinator.lock"):
        verify_base()
        refs = tasks(X57LiveProblem(PHYSICAL,CONFIG,out/"unused"))
        plan = dict(code=code,sources=SOURCES,refs=refs,meshes=[list(m) for m in MESHES],
                    config=read(CONFIG),max_workers=12,limit=LIMIT,rule="median first three vs fourth")
        if (out/"plan.json").exists():
            require(read(out/"plan.json")==plan,"Plan mismatch")
        else:
            write(out/"plan.json",plan)
        print("CHECKED_STALL_VALIDATION 36 references",flush=True)
        if args.check_only:
            return
        if not (out/"commit.json").exists():
            with locked(Path("D:/RA-LSBO/.x57-formal320.lock")):
                for claim in out.glob("*/started.json"):
                    require((claim.parent/"trace.json").exists(),"Unresolved dispatch "+str(claim))
                rows = []
                print("0/36 settled",flush=True)
                with ThreadPoolExecutor(max_workers=12) as pool:
                    pending = {pool.submit(probe.run_one,out,ref,ENTRY,MESHES) for ref in refs}
                    while pending:
                        done,pending = wait(pending,timeout=20,return_when=FIRST_COMPLETED)
                        for future in done:
                            rows.append(future.result())
                        print(f"{len(rows)}/36 settled",flush=True)
                verify_base()
                write(out/"report.json",report(refs,rows))
        probe.publish(out,code,range(1,N+1))
        result = read(out/"report.json")
        print(result["groups"],flush=True)
        require(result["verified"],"Evidence uploaded, one or more records inconclusive")
        print("VERIFIED_STALL_VALIDATION 36 missions, 144 low-speed pairs")


if __name__ == "__main__":
    main()
