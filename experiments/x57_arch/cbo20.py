"""Two external methods on the frozen R9 cohort. No solver call unless --run."""
import argparse
import gzip
import json
import os
from pathlib import Path
from queue import Queue
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.x57_arch import archsbo40 as z, cbo_interface as bridge
from experiments.x57_arch.archsbo40 import x, run, base, core, NODES, END, SEEDS, OLD, NEW, require, sha256
from experiments.x57_arch.cbo_interface import ARMS, TIMEOUT, MAX_ASKS
from experiments.x57_arch.ablation14 import core_id

SOURCES = json.loads((HERE/"cbo_sources.json").read_bytes())
ALL = (*x.ARMS[:-1], *ARMS)
ENTRY = HERE/"cbo_native.py"
COUNT = len(ARMS)*len(SEEDS)*2


def calls(n):
    return len(ARMS)*len(SEEDS)*(n-8)


def make_plan(physical, case, code, source, jobs):
    # First match the entire old protocol, including its original timeout.
    p, plan = z.make_plan(physical, case, code, Path(sys.executable), source)
    for k in ("archsbo", "external_python"):
        del plan[k]
    require(p.config["runtime"] == {"timeout_seconds":1800}, "Unexpected reference timeout")
    p.config = dict(p.config, runtime={"timeout_seconds":TIMEOUT})
    p.contract_id = z.digest([p.contract_id,p.config["runtime"]])
    plan.update(contract=p.contract_id,arms=ARMS, external_controls=ARMS, new_arms={str(s):ARMS for s in SEEDS},
                comparison_arms=ALL, config=p.config, workers=jobs, expected_calls=calls(END),
                calls_by_checkpoint={str(n):calls(n) for n in NODES}, upstream=SOURCES,
                reference_timeout_seconds=1800, solver_timeout_seconds=TIMEOUT,
                native_ask_timeout_seconds=TIMEOUT, native_limit=MAX_ASKS,
                labels=bridge.LABELS, representation="unit box, equal discrete bins in declaration order",
                gate="first eligible output only; no feedback on rejection",
                cbob_variant="GPy EICB_CDF beta=2, exact and sign-only channels",
                becbo_variant="gp/de; per-output observed rows")
    require(plan["dispatch_cap_Wh"]==47000 and plan["initial"]==8 and plan["total_budget"]==64
            and (case=="A" or x.r4.valid_study(plan)), "R9 mismatch")
    return p, plan


def audit(p, seed, arm, history, pick):
    q = pick["proposal"]
    n = len(history)+1
    data = [bridge.observation(p,r) for r in history]
    key = p.space.key(p.candidate_class(**pick["candidate"]))
    require(arm in ARMS and pick["phase"]==q["arm"]==arm and q["charged_before"]==n-1
            and q["inputs"]==z.digest(data) and q["candidate_id"]==key
            and key not in {r["candidate_id"] for r in history}, "Invalid proposal history")
    reason = bridge.cold_reason(arm,data)
    refused = len(q["refused"])
    if refused==MAX_ASKS and not reason:
        reason="native_limit"
    require(reason==q["fallback_reason"] and 0<=refused<=MAX_ASKS
            and q["native_asks"]==(refused if reason else refused+1)
            and bool(reason)==bool(q["fallback"]), "Gate protocol mismatch")
    random_ids = q["internal_random"]
    require(random_ids==sorted(set(random_ids)) and
            all(arm=="becbo" and 1<=k<=q["native_asks"] for k in random_ids),
            "Bad native random audit")
    seen = {r["candidate_id"] for r in history}
    for item in q["refused"]:
        candidate = bridge.decode(p,item["u"])
        rejected_key = p.space.key(candidate)
        duplicate = rejected_key in seen
        require(item["id"]==rejected_key and item["reason"]==("duplicate" if duplicate else "precheck")
                and (duplicate or max(p.problem.precheck(candidate).values())>0), "Refused eligible proposal")
    if not reason:
        require(bridge.decode(p,q["accepted"]).to_dict()==pick["candidate"]
                and max(p.problem.precheck(p.candidate_class(**pick["candidate"])).values())<=0,
                "Changed native proposal")
    if reason:
        require(q["accepted"] is None, "Fallback replaced native proposal")
        require((refused==0 if reason!="native_limit" else refused==MAX_ASKS)
                and q["fallback"]["stream"]==bridge.fallback_seed(p.case,seed,n), "Wrong fallback")
        expected = bridge.random_draw(p,seed,n,{r["candidate_id"] for r in history})
        require(expected==(pick["candidate"],key,q["fallback"]), "Changed paid random draw")


class Campaign(run.Campaign):
    def __init__(self, out, p, plan, read, engines):
        out.mkdir(parents=True, exist_ok=True)
        super().__init__(out,plan,p,sys.executable,False)
        self.isolate = True
        self.engines = engines
        self.initial, self.old_results = z.history(plan,read)
        self.export_lock, self.exports = Lock(), {}
        core.pin(out/"plan.json",plan)
        require(self.done <= {f"{s}/{a}/{i:03d}" for s in SEEDS for a in ARMS
                              for i in range(9,END+1)}, "Foreign task")

    def evaluate(self,s,a,i,pick):
        require(s in SEEDS and a in ARMS and 9<=i<=END and pick["phase"]==a, "Forbidden call")
        task = run.request_for(self.p,self.plan,s,a,i,pick)
        require(task["config"]["runtime"]["timeout_seconds"]==TIMEOUT, "Physical timeout drift")
        saved = self.tasks/str(s)/a/task["task"]/"selection.json"
        if saved.exists():
            require(base.read(saved)==pick, "Non-deterministic replay at "+str(saved))
        return super().evaluate(s,a,i,pick)

    def trajectory(self,s,a,pool,check,end):
        cpu = pool.get()
        try:
            with z.pin_cpu(cpu):
                self.execute_one(s,a,cpu,check,end)
        finally:
            pool.put(cpu)

    def execute_one(self,s,a,cpu,check,end):
        exe,src = self.engines[a]
        folder = self.out/"optimizers"/str(s)/a
        folder.mkdir(parents=True,exist_ok=True)
        history = list(self.initial[s])
        parent = self.tasks/str(s)/a
        existing = sorted(d for d in parent.glob("*") if d.is_dir())
        for i,d in enumerate(existing,9):
            require(i<=END and d.name==f"{i:03d}", "Noncontiguous physical history")
            if not (d/"row.json").exists():
                require(d==existing[-1], "Unsettled earlier physical claim")
                if not (d/"started.json").exists():
                    require(all(f.name in ("selection.json","request.json") for f in d.iterdir()),
                            "Ambiguous physical claim")
        msg = dict(seed=s,arm=a,source=str(src))
        with z.watch.service(ENTRY,exe,folder/"native.log",msg,None,
                             idle=TIMEOUT,slot=TIMEOUT) as (ready,step):
            require(ready["ref"]==SOURCES[a]["ref"], "Wrong upstream version")
            core.pin(folder/"environment.json",ready)
            for i in range(9, end+1):
                require(not self.stop.is_set(), "Paused")
                start = monotonic()
                times = []
                def exchange(data,index):
                    base.write(folder/"status.json",dict(cpu=cpu,stage="native",n=index,
                               attempt=len(times)+1,elapsed=monotonic()-start))
                    reply=step(data,index)
                    times.append((reply["fit_seconds"],reply["search_seconds"]))
                    return reply
                pick = bridge.choose(self.p,s,a,history,exchange)
                audit(self.p,s,a,history,pick)
                if i==9:
                    core.pin(folder/"preview.json",pick)
                if check:
                    return
                elapsed = monotonic()-start
                if f"{s}/{a}/{i:03d}" not in self.done:
                    timing = folder/f"timing-{i:03d}.json"
                    if not timing.exists():
                        base.write(timing,dict(selection_seconds=elapsed,cpu=cpu,
                                   fit_seconds=sum(t[0] for t in times),
                                   first_search_seconds=times[0][1] if times else 0.,
                                   retry_seconds=sum(t[1] for t in times[1:])))
                base.write(folder/"status.json",dict(cpu=cpu,stage="physical",n=i))
                row = self.evaluate(s,a,i,pick)
                x.audit_row(self.plan,row,s,a,i)
                require(row["proposal"]==pick["proposal"] and row["candidate"]==pick["candidate"],
                        "Receipt mismatch")
                history.append(row)
                if i in NODES:
                    self.checkpoint(i)
        base.write(folder/"status.json",dict(cpu=cpu,stage="complete",n=end))

    def checkpoint(self,n):
        if n not in self.exports and all(x.settled(self,s,a,n) for s in SEEDS for a in ARMS):
            with self.export_lock:
                if n not in self.exports:
                    self.exports[n] = export(self,n)


def export(c,n):
    target = c.out/f"all20-n{n}"
    events, stats, raw, traces, bounds, audit_rows = [],[],[],[],[],[]
    with TemporaryDirectory(dir=c.out) as tmp:
        dest = Path(tmp)
        with gzip.GzipFile(str(dest/"calls.jsonl.gz"),"wb",mtime=0) as ledger:
            for s in SEEDS:
                for a in ALL:
                    history = list(c.initial[s])
                    for i in range(9,n+1):
                        if a not in ARMS:
                            history.append(c.old_results[s,a,i])
                            continue
                        row = run.verified(c.out,c.p,c.plan,s,a,i)
                        x.audit_row(c.plan,row,s,a,i)
                        audit(c.p,s,a,history,row)
                        history.append(row)
                        ledger.write((json.dumps(row,sort_keys=True,allow_nan=False)+"\n").encode())
                        events.extend([(row["started_at_utc"],1),(row["finished_at_utc"],-1)])
                        q = row["proposal"]
                        t = base.read(c.out/"optimizers"/str(s)/a/f"timing-{i:03d}.json")
                        audit_rows.append(dict(seed=s,arm=a,n=i,objectives=q["n_objectives"],
                                           native_asks=q["native_asks"],refused=len(q["refused"]),
                                           internal_random_asks=len(q["internal_random"]),
                                           internal_random_selected=(not q["fallback_reason"] and
                                               q["native_asks"] in q["internal_random"]),
                                           fallback=q["fallback_reason"],**t))
                    x.report_series(c,s,a,history,stats,raw,traces,bounds)
        require(len(audit_rows)==calls(n) and len(traces)==len(SEEDS)*len(ALL)*n, "Missing rows")
        tables = {"external_trajectories":traces,"boundary":bounds,"cbo_audit":audit_rows}
        for prefix, rows in (("external",stats),("raw",raw)):
            if rows:
                tables[prefix+"_checkpoints"] = rows
                for tag, cohort in (("",SEEDS),("_old",OLD),("_new",NEW)):
                    tables[prefix+"_paired"+tag] = run.analysis.pairs(
                        [r for r in rows if r["seed"] in cohort],c.p.case)
        for name,rows in tables.items():
            if rows:
                run.table(dest/(name+".csv"), rows)
        base.write(dest/"plan.json",c.plan)
        base.write(dest/"report.json",dict(case=c.p.case,checkpoint=n,arms=ALL,seeds=SEEDS,
                   new_calls=len(audit_rows),peak=x.peak(events),reference=z.FIVE,
                   paired=tables["external_paired"],wrapper_random={a:sum(bool(t["fallback"])
                   for t in audit_rows if t["arm"]==a) for a in ARMS}))
        sums = "".join(f"{sha256(f)}  {f.name}\n" for f in sorted(dest.iterdir()))
        (dest/"SHA256SUMS.txt").write_bytes(sums.encode())
        if target.exists():
            require({f.name:sha256(f) for f in dest.iterdir()}==
                    {f.name:sha256(f) for f in target.iterdir()}, "Changed checkpoint")
        else:
            dest.rename(target)
    return events


def cpu_list(value):
    ids = [int(i) for i in value.split(",") if i.strip()]
    require(1<=len(ids)<=COUNT and set(ids)<=os.sched_getaffinity(0)
            and len({core_id(i) for i in ids})==len(ids), "Need 1..80 distinct available physical cores")
    return ids


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes=parser.add_mutually_exclusive_group(required=True)
    for mode in ("plan","check","run","summarize"):
        modes.add_argument("--"+mode,action="store_true")
    parser.add_argument("--until",type=int,choices=NODES,default=END)
    args=parser.parse_args()
    print(json.dumps(dict(cases=["A","B"],arms=ARMS,seeds=SEEDS,trajectories=COUNT,
                          shared_rows=320,new_calls=2*calls(args.until),until=args.until,
                          dispatch_cap_Wh=47000,solver_timeout=TIMEOUT)),flush=True)
    if args.plan:
        return
    code=base.git("rev-parse","HEAD")
    require(not base.git("status","--porcelain","--untracked-files=no"),"Tracked changes")
    base.verify_base()
    root=Path(os.environ["CBO_RUNS"]).resolve()/("x57-r9-cbo20-"+code[:10])
    root.mkdir(parents=True,exist_ok=True)
    with x.locked(root/"coordinator.lock"):
        engines={}
        if args.summarize:
            cpus=base.read(root/"cpus.json")
        else:
            cpus=cpu_list(os.environ["CBO_CPUS"])
            for a in ARMS:
                exe=Path(os.environ[a.upper()+"_PYTHON"]).absolute()
                src=Path(os.environ[a.upper()+"_SOURCE"]).resolve()
                require(exe.is_file() and src.is_dir(), "Missing upstream installation: "+a)
                engines[a]=exe,src
            core.pin(root/"cpus.json",cpus)
        read=z.archive(Path(os.environ["CBO_ARCHIVE_REPO"]))
        campaigns=[]
        for tag in "AB":
            source=json.loads(read(f"plans/case{tag}-formal-plan.json"))
            p,plan=make_plan(base.PHYSICAL,tag,code,source,len(cpus))
            campaigns.append(Campaign(root/f"case{tag}",p,plan,read,engines))
        if args.run or args.check:
            pool=Queue()
            for cpu in cpus:
                pool.put(cpu)
            jobs=[(c,s,a,c.trajectory,(s,a,pool,args.check,args.until))
                  for s in SEEDS for c in campaigns for a in ARMS
                  if args.check or not x.settled(c,s,a,args.until)]
            x.server.batch(campaigns,jobs,len(cpus))
            if args.check:
                require(not any(c.blocked for c in campaigns),"Inspect isolated previews")
                print("80 N9 previews checked. No physical calls.",flush=True)
                return
        for n in NODES:
            if n<=args.until:
                for c in campaigns:
                    c.checkpoint(n)
                if all(n in c.exports for c in campaigns):
                    events=campaigns[0].exports[n]+campaigns[1].exports[n]
                    require(len(events)==4*calls(n) and 0<x.peak(events)<=len(cpus),"Concurrency drift")
                    core.pin(root/f"combined-n{n}.json",dict(n=n,peak=x.peak(events),calls=2*calls(n)))
        require(all(args.until in c.exports and not c.blocked for c in campaigns),"Incomplete campaign")


if __name__=="__main__":
    main()
