"""X-57 formal transport experiment. Default is a fresh campaign or exact resume."""
import os
import sys
from pathlib import Path

ENTRY = Path(__file__).resolve()
ROOT = ENTRY.parents[2]
sys.path.insert(0, str(ROOT))
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "NUMBA_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(PYTHONIOENCODING="utf-8", PYTHONHASHSEED="0")

from experiments.x57_case_b_formal.model import (Problem, ARMS, DIRECT, EXTERNAL, SEEDS, TOTAL, INITIAL,
                                                  END, NODES, BOUNDS, install, record, expected, require)
from experiments.x57_case_b_formal.service import service, serve
from experiments.x57_case_c_payload import run as base
from experiments.x57_case_b_transport.run import validate

if __name__ == "__main__" and sys.argv[1:2] == ["--service"]:
    serve()
    raise SystemExit(0)
if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    base.worker(Path(sys.argv[2]), install=install)
    raise SystemExit(0)

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from threading import Lock, Event
from time import monotonic
from ra_lsbo.x57_cold_sampling import freeze_roster
from ra_lsbo.x57_cold_worker import sha256
from experiments.x57_case_b_formal.results import summarize, export, publish

HOME = Path("D:/RA-LSBO")
EXE = HOME/"x57-baseline-py311/Scripts/python.exe"


def pin(path, value):
    if path.exists():
        require(base.digest(base.read(path)) == base.digest(value), f"Changed input at {path}")
    else:
        base.write(path,value)


def startup(out, problem, code, external, workers):
    rosters = {}
    for seed in SEEDS:
        points, coverage = freeze_roster(problem.problem, seed)
        require(len(points)==INITIAL and len({problem.space.key(p) for p in points})==INITIAL,"Initial roster")
        rosters[str(seed)] = dict(points=[p.to_dict() for p in points], coverage=coverage)
    first = rosters[str(SEEDS[0])]["points"]
    identity = {}
    print("Zero-call check: five methods, including Direct with no feasible initial design",flush=True)
    for arm, exe in ((EXTERNAL[0],external),(DIRECT,sys.executable)):
        print("Checking",arm,"via",exe,"log",out/f"check-{arm}.log",flush=True)
        with service(ENTRY,exe,out/f"check-{arm}.log",
                     dict(arm=arm,physical=str(problem.base),schema_id=problem.schema_id,probe=first)) as receive:
            identity[arm] = receive()
    return dict(code=code, physical=str(problem.base), contract=problem.contract_id,
                schema_id=problem.schema_id, config=problem.config, workers=workers, rosters=rosters,
                optimizer_checks=identity, initial=INITIAL, total_budget=END, checkpoints=NODES,
                expected_calls=TOTAL, seeds=SEEDS, arms=ARMS, history_reused=0, payload_bounds=BOUNDS,
                objective="maximize payload kg per stored kWh", loss="negative kg/kWh",
                lsbo_files={p.name:sha256(p) for p in sorted((problem.base/"lsbo").glob("*.py"))})


class Campaign:
    def __init__(self, out, plan, p):
        self.out, self.plan, self.p = out, plan, p
        self.stop, self.guard = Event(), Lock()
        self.start = monotonic()
        self.tasks = out/"tasks"
        self.initial = {}
        self.done = {str(f.parent.relative_to(self.tasks)).replace(chr(92),"/")
                     for f in self.tasks.glob("*/*/*/row.json")}
        self.before = len(self.done)
        self.active = set()

    def progress(self):
        with self.guard:
            n = len(self.done)
            elapsed = monotonic()-self.start
            rate = (n-self.before)/max(elapsed,.001)
            eta = round((TOTAL-n)/rate/3600,2) if rate > 0 else None
            remaining = f"{eta}h" if eta is not None else "pending"
            base.write(self.out/"progress.json",dict(settled=n,expected=TOTAL,active=sorted(self.active),
                                                     elapsed_s=elapsed,eta_h=eta))
            print(f"{n}/{TOTAL} ({n/TOTAL:.2%}) | active {len(self.active)}/{self.plan['workers']} "
                  f"| elapsed {elapsed/3600:.2f}h | ETA {remaining} | {', '.join(sorted(self.active))}",flush=True)

    def evaluate(self, seed, arm, pos, proposal):
        require(not self.stop.is_set(),"Campaign paused")
        task = self.p.request(proposal,self.plan["code"],seed,arm,pos)
        key = task["key"]
        root = self.tasks/str(seed)/arm
        folder = root/task["task"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/"selection.json"
        if path.exists():
            old = base.read(path)
            require(old["candidate"]==proposal["candidate"] and old["phase"]==proposal["phase"],
                    "Replay diverged before dispatch at "+key)
            proposal = old
        else:
            base.write(path,proposal)
        receipt = base.evaluate(root,task,self.p.required_constraints,expected(self.p.base,task),
                                self.stop,entry=ENTRY,validator=validate)
        require(receipt is not None,"Missing settlement")
        row = record(task,proposal,receipt,base.read(folder/"response.json"),folder)
        row["response_sha256"] = sha256(folder/"response.json")
        pin(folder/"row.json",row)
        with self.guard:
            fresh = key not in self.done
            self.done.add(key)
            if fresh:
                print(f"{len(self.done)}/{TOTAL} | {key} | {row['feedback']['outcome']} "
                      f"| payload {row['payload_kg']:.3f} | kg/kWh {row['kg_per_kWh']}",flush=True)
        return row

    def trajectory(self,seed,arm):
        name = f"{seed}/{arm}"
        path = self.tasks/name
        path.mkdir(parents=True,exist_ok=True)
        initial = self.initial[seed]
        if all(f"{name}/{i:03d}" in self.done for i in range(INITIAL+1,END+1)):
            return
        init = dict(physical=str(self.p.base),schema_id=self.p.schema_id,arm=arm,seed=seed,initial=initial)
        exe = self.plan["optimizer_checks"][EXTERNAL[0] if arm in EXTERNAL else DIRECT]["executable"]
        history, last = list(initial), None
        with service(ENTRY,exe,path/"optimizer.log",init) as step:
            for pos in range(INITIAL+1, END+1):
                require(not self.stop.is_set(),"Paused")
                pick = step(last)
                last = self.evaluate(seed,arm,pos,pick)
                history.append(last)
                if pos in NODES:
                    base.write(path/f"checkpoint_{pos}.json",summarize(history,seed,arm))
            step(last,False)

    def jobs(self, jobs):
        def run(name, fn, args):
            if self.stop.is_set():
                return
            with self.guard:
                self.active.add(name)
            try:
                fn(*args)
            except BaseException:
                self.stop.set()
                raise
            finally:
                with self.guard:
                    self.active.remove(name)
        with ThreadPoolExecutor(max_workers=self.plan["workers"]) as pool:
            pending = {pool.submit(run,*job) for job in jobs}
            try:
                while pending:
                    done,pending = wait(pending,timeout=30,return_when=FIRST_COMPLETED)
                    for f in done:
                        f.result()
                    self.progress()
            except BaseException:
                self.stop.set()
                raise

    def run(self):
        from experiments.x57_five_method_paper.durable import locked
        for claim in self.tasks.glob("*/*/*/started.json"):
            with locked(claim.parent/"worker.lock"):
                require(all((claim.parent/n).exists() for n in ("mass.json","response.json")),
                        "Inspect interrupted physical task without redispatch: "+str(claim))
        def initialize(seed,pos):
            a = self.plan["rosters"][str(seed)]["points"][pos-1]
            self.evaluate(seed,"shared",pos,dict(candidate=a,phase="initial",proposal={}))
        self.jobs([(f"{s}/shared/{i}",initialize,(s,i)) for i in range(1,INITIAL+1) for s in SEEDS])
        for s in SEEDS:
            self.initial[s]=[base.read(self.tasks/str(s)/"shared"/f"{i:03d}"/"row.json")
                             for i in range(1,INITIAL+1)]
        # Longest trajectories first. One optimizer or one physical worker per slot.
        self.jobs([(f"{s}/{a}",self.trajectory,(s,a)) for a in ARMS for s in SEEDS])
        require(len(self.done)==TOTAL,"Wrong final budget")
        base.verify_base()
        export(self.out,self.plan,self.p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=range(1,13),default=12)
    parser.add_argument("--external-python",type=Path,default=EXE)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--no-push",action="store_true")
    args = parser.parse_args()
    from experiments.x57_five_method_paper.durable import locked
    code = base.git("rev-parse","HEAD")
    require(not base.git("status","--porcelain","--untracked-files=no"),"Tracked changes")
    out = HOME/"runs"/("x57-case-b-formal320-"+code[:10])
    out.mkdir(parents=True,exist_ok=True)
    print(f"X57 Case B | {code} | {out} | {args.workers} slots",flush=True)
    with locked(out/"coordinator.lock"):
        base.verify_base()
        p = Problem(base.PHYSICAL,out/"unused")
        plan = startup(out,p,code,args.external_python,args.workers)
        pin(out/"plan.json",plan)
        print(f"VERIFIED_CASE_B_PLAN {TOTAL} | no RCAIDE calls during preparation",flush=True)
        if args.prepare_only:
            return
        with locked(HOME/".x57-formal320.lock"):
            Campaign(out,plan,p).run()
        print("VERIFIED_CASE_B_FORMAL320",TOTAL,flush=True)
        if not args.no_push:
            publish(out,code)


if __name__=="__main__":
    main()
