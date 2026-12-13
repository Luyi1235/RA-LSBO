"""Case A low-speed audit. One mission per archived point, two extra low-speed probes."""
import os
import sys
from pathlib import Path

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parents[2]))
from experiments.x57_case_c_payload.run import (
    ROOT, PHYSICAL, HERE, verify_base, write, read, now, require, git, digest, X57LiveProblem,
)
import argparse
import gzip
import hashlib
import importlib
import json
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import numpy as np

SOURCE = "d6472083d4b6463e653b6a0b6723f3c5de7e91ab"
GRIDS = (48, 40, 56)
DEFAULT_MESHES = tuple((n, 5) for n in GRIDS)
CONFIG = HERE / "config.json"  # Identical JSON to the Case A archived mission. No payload changes.


def tasks(problem):
    refs = read(ENTRY.with_name("points.json"))
    require([r["i"] for r in refs] == [17, 18, 19], "Unexpected roster")
    for r in refs:
        c = r["candidate"]
        require(problem.canonical(c) == c and
                problem.space.key(problem.candidate_class(**c)) == r["candidate_id"]
                and all(v <= 0 for v in problem.precheck(c).values()), "Invalid reference")
    return refs


def measure(a, b, solution):
    """Read-only audit of the actual matrix and the native solution."""
    from scipy.linalg.lapack import dgetrf, dgecon
    a = np.asarray(a)
    mat = a.reshape(-1, *a.shape[-2:])[0].astype(float)
    n = len(mat)
    rhs = np.asarray(b, float).reshape(-1, n, 1)[0]
    x = np.asarray(solution, float).reshape(-1, n, 1)[0]
    norm = np.linalg.norm
    lu, piv, status = dgetrf(mat.copy())
    rc, code = dgecon(lu, norm(mat, 1))
    scale = norm(mat, 1)*norm(x, 1)+norm(rhs, 1)
    return dict(shape=list(a.shape), n=n, dtype=str(a.dtype), factor_status=int(status),
                condition_status=int(code), matrix_sha256=hashlib.sha256(mat.tobytes()).hexdigest(),
                rcond1=float(rc), backward_error=float(norm(mat@x-rhs, 1)/max(scale, 1e-300)))


def instrument(module, lift, proxy, trace, meshes=DEFAULT_MESHES):
    native = lift.calculate

    def calculate(candidate, evaluator, diagnostics, settings, report):
        require(settings["spanwise_panels"] == 48 and settings["chordwise_panels"] == 5,
                "Unexpected low-speed settings")
        original = module.np
        dry = candidate.summary.cl_max_3d, candidate.summary.stall_speed

        def one(mesh, target):
            span, chord = mesh
            rec = dict(span=span, chord=chord, systems=[])
            trace.append(rec)

            def solve(a, b):
                result = original.linalg.solve(a, b)
                try:
                    rec["systems"].append(measure(a, b, result))
                except Exception as error:
                    rec["instrument_error"] = repr(error)
                return result

            module.np = proxy(original, linalg=proxy(original.linalg, solve=solve))
            try:
                native(candidate, evaluator, diagnostics, dict(settings, spanwise_panels=span, chordwise_panels=chord), target)
                for k in ("paired", "delta_cl", "rpm_ratio", "equivalent_stall_speed_mps",
                          "dry_stall_speed_mps", "powered_stall_constraint", "status"):
                    rec[k] = target.get(k)
            finally:
                module.np = original

        require(meshes[0] == (48, 5), "First mesh must reproduce original")
        one(meshes[0], report)
        nominal = candidate.summary.cl_max_3d, candidate.summary.stall_speed
        try:
            for grid in meshes[1:]:
                candidate.summary.cl_max_3d, candidate.summary.stall_speed = dry
                try:
                    one(grid, {})
                except Exception as error:
                    trace[-1]["probe_error"] = repr(error)
        finally:
            candidate.summary.cl_max_3d, candidate.summary.stall_speed = nominal

    lift.calculate = calculate


def worker(folder, meshes=DEFAULT_MESHES):
    from experiments.x57_five_method_paper.durable import locked
    verify_base()
    require(Path.cwd().resolve() == PHYSICAL.resolve(), "Wrong physical directory")
    sys.path.insert(0, str(PHYSICAL.resolve()))
    from problems.x57 import simplified_powered_lift as lift
    from problems.x57.mission_slipstream import _NamespaceProxy
    import run_x57_energy_stop_worker as physical
    vlm = importlib.import_module("RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM")
    trace = []
    instrument(vlm, lift, _NamespaceProxy, trace, meshes)
    mass_audit = None
    mode = read(folder/"request.json").get("validation_load")
    if mode is not None:
        from experiments.x57_case_c_payload import mass
        require(mode in ("normal", "heavy"), "Unknown mass mode")
        mass_audit = dict(segments=[])
        mass.install(mode, mass_audit)
    with locked(folder/"worker.lock"):
        req = folder/"request.json"
        resp = folder/"response.json"
        sys.argv = [physical.__file__, str(req), str(resp)]
        with (folder/"started.json").open("x") as stream:
            json.dump(dict(pid=os.getpid(), start=now(), request_hash=digest(read(req))), stream)
            stream.flush()
            os.fsync(stream.fileno())
        physical.main()
        write(folder/"trace.json", dict(finish=now(), grids=trace, mass_audit=mass_audit,
                                       response_sha256=hashlib.sha256(resp.read_bytes()).hexdigest()))


def run_one(out, ref, entry=ENTRY, meshes=DEFAULT_MESHES):
    from experiments.x57_five_method_paper.durable import locked
    folder = out/str(ref["i"])
    folder.mkdir(exist_ok=True)
    req = dict(config=read(CONFIG), candidate=ref["candidate"])
    if ref.get("group") == "payload":
        req["validation_load"] = ref["arm"]
    if not (folder/"started.json").exists():
        require(not (folder/"response.json").exists(), "Orphan response")
        write(folder/"request.json", req)
        with (folder/"worker.log").open("ab") as log:
            subprocess.run([sys.executable, "-B", "-u", str(entry), "--worker", str(folder)],
                           check=True, cwd=PHYSICAL, timeout=req["config"]["runtime"]["timeout_seconds"],
                           stdout=log, stderr=subprocess.STDOUT)
    with locked(folder/"worker.lock"):
        start = read(folder/"started.json")
        audit = read(folder/"trace.json")
        raw = (folder/"response.json").read_bytes()
        require(start["request_hash"] == digest(req) == digest(read(folder/"request.json"))
                and audit["response_sha256"] == hashlib.sha256(raw).hexdigest(), "Receipt mismatch")
        result = json.loads(raw)
        rows = audit["grids"]
        nominal = result.get("metrics", {}).get("simplified_powered_lift", {})
        match = (result.get("objective") is not None and abs(result["objective"]-ref["Wh"]) < .01
                 and abs(nominal.get("delta_cl", -999)-ref["delta"]) < 1e-5
                 and abs(nominal.get("equivalent_stall_speed_mps", -999)-ref["speed"]) < 1e-5)
        grids = [r["systems"] for r in rows]
        valid = ([(r["span"], r["chord"]) for r in rows] == list(meshes)
                 and all(r.get("paired") and len(r["systems"]) == 2 for r in rows)
                 and all(pair[0]["matrix_sha256"] == pair[1]["matrix_sha256"] for pair in grids)
                 and len({pair[0]["n"] for pair in grids}) == len(meshes))
        return dict(i=ref["i"], reference_match=match, grids_verified=valid, status=result.get("status"),
                    receipt=start, **audit)


def publish(out, code, indices=(17, 18, 19)):
    name = out.name
    dst = "refs/heads/results/"+name
    receipt = out/"commit.json"
    if not receipt.exists():
        env = dict(os.environ, GIT_INDEX_FILE=str(out/("idx-"+uuid.uuid4().hex)))
        git("read-tree", code, env=env)
        with gzip.GzipFile(filename=str(out/"evidence.jsonl.gz"), mode="wb", mtime=0) as stream:
            for i in indices:
                for key in ("request", "started", "response", "trace"):
                    data = (out/str(i)/(key+".json")).read_bytes().decode()
                    stream.write((json.dumps([i, key, data])+"\n").encode())
        for f in ("plan.json", "report.json", "evidence.jsonl.gz"):
            blob = git("hash-object", "-w", "--stdin", data=(out/f).read_bytes())
            git("update-index", "--add", "--cacheinfo", "100644", blob, "results/"+name+"/"+f, env=env)
        tree = git("write-tree", env=env)
        sha = git("commit-tree", tree, "-p", code, "-m", "Archive "+name)
        write(receipt, dict(sha=sha))
    sha = read(receipt)["sha"]
    git("push", "origin", sha+":"+dst)
    require(git("ls-remote", "origin", dst).split()[0] == sha, "Remote SHA mismatch")
    print("PUBLISHED", dst, sha, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    from experiments.x57_five_method_paper.durable import locked
    code = git("rev-parse", "HEAD")
    require(not git("status", "--porcelain", "--untracked-files=no"), "Tracked changes")
    out = Path("D:/RA-LSBO/runs")/("x57-stall-probe-"+code[:10])
    out.mkdir(exist_ok=True, parents=True)
    with locked(out/"coordinator.lock"):
        verify_base()
        refs = tasks(X57LiveProblem(PHYSICAL, CONFIG, out/"unused"))
        plan = dict(source=SOURCE, code=code, seed=1869184315, arm="response_full",
                    refs=refs, grids=list(GRIDS), config=read(CONFIG), max_workers=12)
        if (out/"plan.json").exists():
            require(read(out/"plan.json") == plan, "Plan mismatch")
        else:
            write(out/"plan.json", plan)
        if args.check_only:
            print("CHECKED 3 references, no launches")
            return
        if not (out/"commit.json").exists():
            with locked(Path("D:/RA-LSBO/.x57-formal320.lock")):
                for path in out.glob("*/started.json"):
                    require((path.parent/"trace.json").exists(), "Unresolved dispatch "+str(path))
                print("0/3  Three reference missions, single-thread workers", flush=True)
                rows = []
                with ThreadPoolExecutor(max_workers=12) as pool:
                    pending = {pool.submit(run_one, out, r) for r in refs}
                    while pending:
                        done, pending = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
                        for f in done:
                            rows.append(f.result())
                        print(f"{len(rows)}/3 settled", flush=True)
                verify_base()
                ok = all(r["reference_match"] and r["grids_verified"] for r in rows)
                write(out/"report.json", dict(verified=ok, calls=len(rows), results=sorted(rows,key=lambda r:r["i"])))
        publish(out, code)
        require(read(out/"report.json")["verified"], "Evidence uploaded but reference/grid check inconclusive")
        print("VERIFIED_STALL_PROBE 3 missions, 9 low-speed pairs")


if __name__ == "__main__":
    main()
