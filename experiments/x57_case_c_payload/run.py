"""PyCharm entry. Default checks only, --physical explicitly starts paired qualification."""
import os
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from importlib.metadata import version
from threading import Event

from experiments.x57_case_c_payload import mass
from experiments.x57_case_c_payload.mass import require
from experiments.x57_case_c_payload.prepare import HERE, ROOT, PHYSICAL, inputs, checked, preflight
from ra_lsbo.budget import digest
from ra_lsbo.x57_live import X57LiveProblem, evaluator_files
from ra_lsbo.x57_cold_feedback import normalize
from ra_lsbo.x57_energy_stop import MISSION_SEGMENTS, prefix_energy, dispatch_cap

MANIFEST = "4877e1997298fc317d99269914bd315b06994e9d1c44f225ea3db963fae5b2ab"
ENTRY = HERE / "run.py"


def git(*args, data=None, env=None):
    paths = [os.getenv("GIT_EXE"), shutil.which("git"), "C:/Program Files/Git/cmd/git.exe",
             Path.home()/".dsh/profiles/desktop/node_modules/@dsh-ops/bash-win32-x64/ucrt64/bin/git.exe"]
    exe = next((str(p) for p in paths if p and Path(p).is_file()), "git")
    return subprocess.check_output([exe, "-C", str(ROOT), *args], input=data, env=env).decode().strip()


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    temp = path.with_suffix(".writing")
    with temp.open("wb") as f:
        f.write((json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def verify_base():
    require(digest(evaluator_files(PHYSICAL)) == MANIFEST, "Expected Formal320 physical-base")
    checked(ROOT / "run_x57_energy_stop_worker.py",
            "9549d9e724afe70d552c9cf5cf4c720eafefb6643a012377e52cb6a40f2da952")
    require(version("RCAIDE_LEADS") == "1.2.1", "Use Rcaide_vsp (RCAIDE_LEADS 1.2.1)")


def tasks(problem, code):
    roster, references, config = inputs()
    result = []
    # Cross-check reference behavior on both propulsion layouts first.
    for mode, ids in (("control", (0, 2)), ("normal", range(24)), ("heavy", range(24))):
        for i in ids:
            r = roster[i]
            a = r["candidate"]
            candidate = problem.candidate_class(**a)
            pre = problem.precheck(a)
            require(problem.canonical(a) == a and problem.space.key(candidate) == r["candidate_id"]
                    and all(v <= 0 for v in pre.values()), "Candidate mismatch")
            result.append(dict(task=f"{i:02d}-{mode}", mode=mode, design=i,
                               code=code, contract=problem.contract_id, source=r["task_id"],
                               loads=mass.LOADS[mode], precheck=pre, candidate_id=r["candidate_id"],
                               candidate=a, config=config))
    require(len(set(t["task"] for t in result)) == 50, "Task identity collision")
    return result


def worker(folder, *, install=None):
    from experiments.x57_five_method_paper.durable import locked
    sys.path.insert(0, str(PHYSICAL.resolve()))
    with locked(folder / "worker.lock"):
        request = read(folder / "request.json")
        verify_base()
        require(Path.cwd().resolve() == PHYSICAL.resolve(), "Unexpected evaluator folder")
        from problems.x57 import worker as native
        require(Path(native.__file__).resolve().parent == PHYSICAL.resolve() / "problems/x57",
                "Incorrect evaluator")
        import run_x57_energy_stop_worker as physical
        audit = dict(request_hash=digest(request), segments=[])
        if install is None:
            mass.install(request["mode"], audit)
        else:
            install(request, audit)
        sys.argv = [physical.__file__, str(folder / "request.json"), str(folder / "response.json")]
        # Exclusive claim before a possible first physical dispatch. Never retry a claim.
        with (folder / "started.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(request_hash=digest(request), pid=os.getpid(), start=now()), stream)
            stream.flush()
            os.fsync(stream.fileno())
        physical.main()
        audit.update(finish=now(), response_sha256=hashlib.sha256((folder/"response.json").read_bytes()).hexdigest())
        write(folder / "mass.json", audit)


def validate(task, raw, audit, constraints, expected):
    mode = task["mode"]
    require(audit["request_hash"] == digest(task), "Wrong flight identity")
    feedback = normalize(raw, constraints, task["precheck"], "rcaide")
    require(feedback["outcome"] in ("completed_usable", "completed_constraint_violation",
            "engineering_energy_stop", "numerical_nonconvergence"), "Unusable response " + str(raw.get("status")))
    m = raw["metrics"]
    require(m["mission_profile"] == task["config"]["mission"], "Wrong mission")
    record = audit["mass"]
    for k, v in expected[mode].items():
        require(abs(record[k]-v) <= 1e-6, "Unexpected physical mass: "+k)
    tags = [s["tag"] for s in audit["segments"]]
    require(tags == list(MISSION_SEGMENTS[:len(tags)]), "Wrong segment order")
    for s in audit["segments"]:
        require(max(abs(s[k]-record["mission_kg"]) for k in ("minimum_kg","maximum_kg")) <= 1e-6,
                "Segment mass mismatch")
    lower, segments = prefix_energy(m.get("mission_solver_segments", []))
    if feedback["completion"]:
        require(len(tags) == len(MISSION_SEGMENTS) and m["energy_audit_status"] == "passed",
                "Incomplete mission evidence")
        require(abs(m["stall_speed_mps"]-31.4-feedback["constraints"]["stall_speed"]) < 1e-7,
                "Invalid stall evaluation")
    if feedback["outcome"] == "engineering_energy_stop":
        require(len(tags) == len(segments) and lower > dispatch_cap(task)
                and m["engineering_energy_stop"]["terminal_energy_cap_Wh"] == dispatch_cap(task), "Invalid stopped flight")
    if mode == "control":
        roster, refs, _ = inputs()
        base = roster[task["design"]]
        require(feedback["usable"] and abs(base["stored_Wh"]-raw["objective"]) < .01
                and abs(base["terminal_Wh"]-m["terminal_energy_Wh"]) < .01
                and abs(base["final_soc"]-m["final_soc"]) < 1e-6
                and abs(base["stall_g_mps"]-feedback["constraints"]["stall_speed"]) < 1e-5
                and abs(refs[task["source"]]["structure"]-m["structural_ratio"]) < 1e-6,
                "Zero-load control diverged from Formal320")
    return dict(task=task["task"], design=task["design"], mode=mode, source=task["source"],
                candidate_id=task["candidate_id"], layout=task["candidate"]["discrete"]["prop_layout"],
                outcome=feedback["outcome"], usable=feedback["usable"], stored_Wh=feedback["objective_Wh"],
                terminal_Wh=m.get("terminal_energy_Wh"), final_soc=m.get("final_soc"),
                stall_g=feedback["constraints"]["stall_speed"], structure_g=feedback["constraints"]["structure"],
                terminal_lower_Wh=lower if not feedback["completion"] else None,
                prefix_segments=len(segments), mass=record, feedback=feedback)


def evaluate(out, task, required, expected, stop, *, entry=ENTRY, validator=None, supervisor_timeout=None):
    from experiments.x57_five_method_paper.durable import locked
    if stop.is_set():
        return
    folder = out / task["task"]
    folder.mkdir(exist_ok=True)
    req = folder / "request.json"
    try:
        if req.exists():
            require(digest(read(req)) == digest(task), "Cannot resume different task")
        else:
            write(req, task)
        if not (folder / "started.json").exists():
            require(not (folder / "response.json").exists(), "Orphaned response")
            with (folder / "solver.log").open("ab") as log:
                subprocess.run([sys.executable, "-B", "-u", "-X", "faulthandler",
                                str(entry), "--worker", str(folder)], cwd=PHYSICAL, check=True,
                               stdout=log, stderr=subprocess.STDOUT,
                               timeout=(task["config"]["runtime"]["timeout_seconds"]
                                        if supervisor_timeout is None else supervisor_timeout))
        with locked(folder / "worker.lock"):
            started = read(folder / "started.json")
            require(started["request_hash"] == digest(task), "Mismatched receipt")
            audit = read(folder / "mass.json")
            response = (folder / "response.json").read_bytes()
            require(hashlib.sha256(response).hexdigest() == audit["response_sha256"], "Damaged result")
            validate_result = validator or validate
            row = validate_result(task, json.loads(response), audit, required, expected[task["design"]])
            row.update(start=started["start"], finish=audit["finish"], pid=started["pid"])
            write(folder / "settled.json", row)
            return row
    except BaseException:
        stop.set()
        print("Check worker files:", folder, flush=True)
        raise


def report(out, rows):
    rows.sort(key=lambda r: r["task"])
    roster = inputs()[0]
    events = sorted([(r["start"], 1) for r in rows] + [(r["finish"], -1) for r in rows])
    active = peak = 0
    for _, step in events:
        active += step
        peak = max(active, peak)
    require(0 < peak <= 12, "Invalid concurrency")
    pairs = []
    for i, design in enumerate(roster):
        n, h = [next(r for r in rows if r["design"] == i and r["mode"] == m) for m in ("normal","heavy")]
        for k in ("wing_kg","design_mass_kg","cg_m"):
            require(n["mass"][k] == h["mass"][k], "Airframe changed: "+k)
        if n["structure_g"] is not None and h["structure_g"] is not None:
            require(abs(n["structure_g"]-h["structure_g"]) < 1e-7, "Structure mismatch")
        pairs.append(dict(seed=design["seed"], stratum=design["stratum"], layout=n["layout"],
                          candidate_id=n["candidate_id"], normal=n["outcome"], heavy=h["outcome"],
                          normal_Wh=n["stored_Wh"], heavy_Wh=h["stored_Wh"],
                          normal_stall_g=n["stall_g"], heavy_stall_g=h["stall_g"],
                          normal_terminal_Wh=n["terminal_Wh"], heavy_terminal_Wh=h["terminal_Wh"],
                          heavy_bound_Wh=h["terminal_lower_Wh"], joint_usable=n["usable"] and h["usable"],
                          normal_mass=n["mass"]["mission_kg"], heavy_mass=h["mass"]["mission_kg"]))
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pairs[0].keys())
        w.writeheader()
        w.writerows(pairs)
    write(out / "report.json", dict(total=len(rows), peak=peak, pairs=pairs,
          normal_pass=sum(r["usable"] for r in rows if r["mode"]=="normal"),
          joint_pass=sum(p["joint_usable"] for p in pairs), records=rows))


def publish(out, code, live):
    """Build a result commit with an isolated index. Never change the working tree."""
    name = out.name
    branch = "refs/heads/results/" + name
    env = dict(os.environ, GIT_INDEX_FILE=str(out / ("index-" + uuid.uuid4().hex)))
    git("read-tree", code, env=env)
    paths = ["plan.json","mass_check.json"]
    if live:
        paths += ["pairs.csv","report.json"]
        # Retain original request/response bytes, flight receipts and mass evidence.
        with gzip.GzipFile(filename=str(out / "evidence.jsonl.gz"), mode="wb", mtime=0) as stream:
            for folder in sorted(p for p in out.iterdir() if p.is_dir()):
                for key in ("request","started","mass","response","settled"):
                    content = (folder / (key+".json")).read_bytes()
                    stream.write((json.dumps([folder.name, key, content.decode()])+"\n").encode())
        paths.append("evidence.jsonl.gz")
    for name_in_tree in paths:
        blob = git("hash-object", "-w", "--stdin", data=(out / name_in_tree).read_bytes())
        git("update-index", "--add", "--cacheinfo", "100644", blob,
            "results/"+name+"/"+name_in_tree, env=env)
    tree = git("write-tree", env=env)
    # Persist the exact commit prior to pushing, so a failed network operation is retryable.
    receipt = out / "commit.json"
    if receipt.exists():
        prior = read(receipt)
        require(prior["tree"] == tree, "Local results changed after archiving")
        sha = prior["sha"]
    else:
        sha = git("commit-tree", tree, "-p", code, "-m", "Archive "+name)
        write(receipt, dict(sha=sha, tree=tree))
    git("push", "origin", sha+":"+branch)
    require(git("ls-remote","origin",branch).split()[0] == sha, "Remote SHA mismatch")
    print("PUBLISHED", branch, sha, flush=True)


def qualification(out, plan, problem, checks):
    from experiments.x57_five_method_paper.durable import locked
    # Never create fresh slots over unresolved children from a previous invocation.
    for claim in out.glob("*/started.json"):
        with locked(claim.parent / "worker.lock"):
            require((claim.parent/"mass.json").exists() and (claim.parent/"response.json").exists(),
                    "Unresolved dispatch, retained without reissue: "+str(claim))
    rows = []
    stop = Event()
    start = time.monotonic()
    queue = plan["tasks"]
    first = {"00-normal","00-heavy","02-normal","02-heavy"}
    for batch in (queue[:2], [t for t in queue[2:] if t["task"] in first],
                  [t for t in queue[2:] if t["task"] not in first]):
        with ThreadPoolExecutor(max_workers=plan["workers"]) as pool:
            fs = [pool.submit(evaluate, out, t, problem.required_constraints, checks, stop) for t in batch]
            pending = set(fs)
            while pending:
                done, pending = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
                for fut in done:
                    r = fut.result()
                    if r:
                        rows.append(r)
                        print(r["task"], r["outcome"], flush=True)
                elapsed = time.monotonic() - start
                n = len(rows)
                eta = str(round(elapsed*(50-n)/n))+"s" if n else "pending"
                print(f"{n}/50  {2*n}%  active <= {sum(f.running() for f in pending)}  "
                      f"elapsed {elapsed:.0f}s  ETA ~{eta}", flush=True)
        require(not stop.is_set(), "Incomplete batch")
    verify_base()
    require(len(rows) == 50, "Incomplete ledger")
    report(out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    require(os.name == "nt" and 1 <= args.workers <= 12, "Windows workstation, 1..12 workers")
    from experiments.x57_five_method_paper.durable import locked
    code = git("rev-parse","HEAD")
    require(not git("status","--porcelain","--untracked-files=no"), "Tracked workspace changes")
    label = "qualification" if args.physical else "preflight"
    out = Path("D:/RA-LSBO/runs") / ("x57-case-c-mass-"+label+"-"+code[:10])
    out.mkdir(exist_ok=True, parents=True)
    with locked(out / "coordinator.lock"):
        print("Verifying frozen physical base and 24 reference masses", flush=True)
        verify_base()
        checks = preflight(PHYSICAL)
        problem = X57LiveProblem(PHYSICAL, HERE / "config.json", out / "unused")
        plan = dict(code=code, mode=label, workers=args.workers, delta_kg=mass.DELTA_KG,
                    physics_sha256=MANIFEST, tasks=tasks(problem,code),
                    scope="conceptual_mass_sensitivity_at_nominal_cg")
        for key, obj in (("plan", plan), ("mass_check", checks)):
            path = out / (key+".json")
            if path.exists():
                require(digest(read(path)) == digest(obj), "Run identity changed")
            else:
                write(path, obj)
        print("VERIFIED_MASS_PREFLIGHT 24 designs, 50 planned calls, NEW CALLS 0", flush=True)
        if args.physical:
            print("Acquiring shared X-57 lock. If busy, let the current trial finish first.", flush=True)
            with locked(Path("D:/RA-LSBO/.x57-formal320.lock")):
                qualification(out, plan, problem, checks)
            print("VERIFIED_PAYLOAD_QUALIFICATION 50", flush=True)
        print("Output", out, flush=True)
        if not args.no_push:
            publish(out, code, args.physical)


if __name__ == "__main__":
    main()
