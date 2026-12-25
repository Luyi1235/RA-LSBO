"""Replacement A3. One paired run, twenty seeds per case. No solver except --run."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.x57_arch import archsbo40 as z, external20 as x
from experiments.x57_arch.archsbo40 import (base, core, run, require, digest, sha256,
                                            NEW, OLD, SEEDS, NODES, END)
from experiments.x57_arch.policies import NO_PROCESS as ARM
from experiments.x57_arch.process_gate import check_decision_trace
from experiments.x57_arch.ablation14 import core_id

WORKERS = 40
METHOD = run.METHOD
JOBS = tuple((case, s, ARM) for case in "AB" for s in SEEDS)
ROOT_NAME = "x57-r9-a3-process20-w40"
TIMEOUT = 3600


def calls(n):
    return len(SEEDS)*(n-8)


def make_plan(physical, case, code, source):
    p, plan = z.make_plan(physical, case, code, Path(sys.executable), source)
    for k in ("archsbo", "external_python", "external_controls", "external_reference"):
        plan.pop(k, None)
    plan.update(stage="ablation", arms=[ARM], ablation=[METHOD, ARM],
                method_labels={METHOD:METHOD, ARM:"A3"}, new_arms={str(s):[ARM] for s in SEEDS},
                seeds=SEEDS, comparison_arms=[METHOD,ARM], workers=WORKERS, case_workers=20,
                optimizer_python=sys.executable, expected_calls=calls(END),
                calls_by_checkpoint={str(n):calls(n) for n in NODES},
                reused_shared=8*len(SEEDS), reused_method=METHOD,
                active_ablation="process_risk_decision_off", solver_wall_seconds=TIMEOUT,
                shadow_models=True, process_risk_used=False)
    require(plan["initial"]==8 and plan["total_budget"]==64 and plan["dispatch_cap_Wh"]==47000
            and (case=="A" or x.r4.valid_study(plan)), "R9 protocol drift")
    return p, plan


def label(case, seed, arm):
    return f"{case}/{seed}/{arm}"


def cpu_list(spec):
    ids=[]
    for token in spec.split(","):
        ends=[int(v) for v in token.strip().split("-")]
        require(1<=len(ends)<=2 and 0<=ends[0]<=ends[-1], "Invalid CPU range")
        ids.extend(range(ends[0],ends[-1]+1))
    require(len(ids)==len(set(ids)), "Repeated logical CPU")
    return ids


def affinity(root, spec, excluded):
    path=root/"affinity.json"
    if spec:
        ids=cpu_list(spec)
        require(len(ids)==WORKERS, "Set A3_CPUS to exactly 40 allowed Linux CPU IDs")
        mapping={label(*job):cpu for job,cpu in zip(JOBS,ids)}
    else:
        require(path.is_file(), "First launch needs A3_CPUS, 20 CPU IDs for A followed by 20 for B")
        mapping=base.read(path)
    allowed=os.sched_getaffinity(0)
    require(set(mapping)=={label(*j) for j in JOBS} and set(mapping.values())<=allowed,
            "Wrong job, or CPU outside the process affinity")
    protected={core_id(cpu) for cpu in cpu_list(excluded)} if excluded else set()
    cores={core_id(cpu) for cpu in mapping.values()}
    require(len(cores)==WORKERS and not cores.intersection(protected),
            "Repeated or excluded physical core (including SMT siblings)")
    if path.exists():
        require(base.read(path)==mapping, "Do not rebind an existing campaign")
    return mapping


def audit(arm, q, i):
    a=q["risk_audit"]
    fit=q["engineering_energy_fit"]
    require(arm==ARM and a["variant"]==ARM and q["r9"]==x.r4.R9
            and q["boundary"]==x.r4.BOUNDARY and not a["branch_only"] and not a["completion_off"]
            and not q["performance_gp_use_learned_mean"] and not a["prior_names"]
            and a["process_risk_used"] is False and q["applied_process_weight"]==1.
            and q["risk_mode"]=="process_forecast_audit_only" and 0<q["risk_training_rows"]<i
            and fit["mode"]=="verified_prefix_gp" and not fit["complete_only"] and not fit["branch_only"]
            and fit["dispatch_cap_Wh"]==47000, "Unexpected A3 decision policy")
    check_decision_trace(a)
    shadow=q["shadow_process_forecast"]
    require(0<shadow["energy"]<=1 and 0<=shadow["projected"]<=1
            and shadow["reach"] is not None and shadow["projected"]<=shadow["reach"]+1e-9
            and q["energy_experts"]["reach_base"] is not None, "Invalid shadow model")


class Campaign(run.Campaign):
    def __init__(self, out, p, plan, read):
        out.mkdir(parents=True, exist_ok=True)
        super().__init__(out, plan, p, sys.executable, False)
        self.isolate = True
        self.supervisor_options = dict(supervisor_timeout=plan["solver_wall_seconds"])
        self.initial, records = z.history(plan, read)
        self.references = {k:v for k,v in records.items() if k[1] == METHOD}
        del records
        require(self.arms==(ARM,) and set(self.initial)==set(SEEDS) and
                len(self.references)==calls(END), "A3 arm or reference mismatch")
        self.export_lock, self.exports = Lock(), set()
        core.pin(out/"plan.json", plan)
        allowed = {f"{s}/{a}/{i:03d}" for s in SEEDS for a in self.arms for i in range(9, END+1)}
        require(self.done <= allowed, "Unexpected physical receipts")

    def evaluate(self, s, arm, i, pick):
        require(s in SEEDS and arm == ARM and 9 <= i <= END, "Forbidden physical call")
        return super().evaluate(s, arm, i, pick)

    def preview_a3(self, s, cpu):
        msg=dict(self.options(s,ARM),protocol=x.r4.PROTOCOL,initial=self.initial[s])
        log=self.out/f"preview-{s}.log"
        with z.pin_cpu(cpu), run.service(run.ENTRY,sys.executable,log,msg) as step:
            pick=step(s,None)
            audit(ARM,pick["proposal"],9)
            task=run.request_for(self.p,self.plan,s,ARM,9,pick)
            require(task["candidate_id"] not in {r["candidate_id"] for r in self.initial[s]},
                    "N9 repeats shared design")
            return task["candidate_id"]

    def trajectory(self, s, arm, cpu, end):
        require((self.p.case, s, arm) in JOBS and end in NODES, "Unexpected job")
        # Never fill a gap ahead of existing physical claims. A started task
        # is settled only by the original durable worker protocol.
        parent = self.tasks/str(s)/arm
        folders = sorted(d for d in parent.glob("*") if d.is_dir())
        for i, folder in enumerate(folders,9):
            require(i<=END and folder.name==f"{i:03d}", "Non-contiguous task history")
            if not (folder/"row.json").exists():
                require(folder==folders[-1], "Unsettled task before later observations")
                if not (folder/"started.json").exists():
                    require(all(f.name in ("selection.json","request.json") for f in folder.iterdir()),
                            "Ambiguous worker claim. Inspect "+str(folder))
        initial = self.initial[s]
        seen = {r["candidate_id"] for r in initial}
        require(len(seen) == 8, "Invalid shared N8")
        print("TRAJECTORY", self.p.case, s, arm, "CPU", cpu, "until", end, flush=True)
        msg = dict(self.options(s,arm), protocol=x.r4.PROTOCOL, initial=initial)
        log = self.out/f"{s}-{arm}.log"
        previous = None
        with z.pin_cpu(cpu), run.service(run.ENTRY, sys.executable, log, msg) as step:
            for i in range(9, end+1):
                require(not self.stop.is_set(), "Campaign paused")
                pick = step(s, previous)
                audit(arm, pick["proposal"], i)
                task = run.request_for(self.p, self.plan, s, arm, i, pick)
                require(task["candidate_id"] not in seen, "Duplicate design before dispatch")
                if i==9:
                    require(base.read(self.out/"n9-preview.json")[str(s)]==task["candidate_id"],
                            "First proposal differs from preflight")
                row = self.evaluate(s, arm, i, pick)
                x.audit_row(self.plan, row, s, arm, i)
                audit(arm, row["proposal"], i)
                require(row["candidate_id"] == task["candidate_id"], "Replay mismatch")
                seen.add(row["candidate_id"])
                previous = row
                if i in NODES:
                    self.checkpoint(i)
            step(s, previous, False)

    def checkpoint(self, n):
        if n not in self.exports and all(x.settled(self,s,a,n) for s in SEEDS for a in self.arms):
            with self.export_lock:
                if n not in self.exports:
                    export(self,n)
                    self.exports.add(n)


def slots(campaigns, mapping, n):
    require(len(campaigns)==2 and [c.p.case for c in campaigns]==["A","B"], "Wrong campaigns")
    return [(c,s,a,c.trajectory,(s,a,mapping[label(c.p.case,s,a)],n))
            for c in campaigns for s in SEEDS for a in c.arms if not x.settled(c,s,a,n)]


def export(c, n):
    """Every receipt is re-validated. Only newly paid calls enter the compressed ledger."""
    seeds = SEEDS
    target = c.out/f"all20-n{n}"
    stats, raw, traces, bounds, events = [], [], [], [], []
    with TemporaryDirectory(dir=c.out) as tmp:
        dest = Path(tmp)
        with gzip.GzipFile(str(dest/"calls.jsonl.gz"), "wb", mtime=0) as ledger:
            for s in seeds:
                prefix = [x.compact(r) for r in c.initial[s]]
                for arm in (METHOD, *c.arms):
                    history = list(prefix)
                    for i in range(9,n+1):
                        if arm == METHOD:
                            r = c.references[s,arm,i]
                        else:
                            row = run.verified(c.out,c.p,c.plan,s,arm,i)
                            x.audit_row(c.plan,row,s,arm,i)
                            audit(arm,row["proposal"],i)
                            ledger.write((json.dumps(row,sort_keys=True,allow_nan=False)+"\n").encode())
                            events.extend([(row["started_at_utc"],1),(row["finished_at_utc"],-1)])
                            r = x.compact(row)
                        history.append(r)
                    x.report_series(c,s,arm,history,stats,raw,traces,bounds)
        require(len(events)==2*calls(n) and len(traces)==len(seeds)*2*n, "Incomplete checkpoint")
        tables = {"trajectories":traces,"boundary":bounds}
        for prefix,rows in (("",stats),("raw_",raw)):
            if rows:
                tables[prefix+"checkpoints"]=rows
                tables[prefix+"paired"]=run.analysis.pairs(rows,c.p.case)
                for key,group in (("new",NEW),("old",OLD)):
                    tables[prefix+"paired_"+key]=run.analysis.pairs(
                            [r for r in rows if r["seed"] in group],c.p.case)
        for name,rows in tables.items():
            if rows:
                run.table(dest/(name+".csv"),rows)
        report = dict(case=c.p.case, code=c.plan["code"], checkpoint=n, seeds=seeds,
                      arms=(METHOD,*c.arms), a3=ARM, new_calls=calls(n), peak=x.peak(events),
                      reference=z.FIVE, process_risk_used=False,
                      paired=tables["paired"], ledger="new control evaluations only")
        require(0<report["peak"]<=20, "Unexpected concurrency")
        base.write(dest/"plan.json",c.plan)
        base.write(dest/"report.json",report)
        manifest = "".join(f"{sha256(f)}  {f.name}\n" for f in sorted(dest.iterdir()))
        (dest/"SHA256SUMS.txt").write_bytes(manifest.encode())
        if target.exists():
            require({p.name:sha256(p) for p in dest.iterdir()} ==
                    {p.name:sha256(p) for p in target.iterdir()}, "Changed checkpoint "+str(target))
        else:
            dest.rename(target)
    print("VERIFIED",target,report["new_calls"],flush=True)


def preflight(campaigns, mapping, root):
    """Audit all forty real N8 histories in disposable policy processes. No physical calls."""
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures={(c.p.case,s):pool.submit(c.preview_a3,s,mapping[label(c.p.case,s,ARM)])
                 for c in campaigns for s in SEEDS}
        previews={}
        for key,job in futures.items():
            try:
                previews[key]=job.result()
            except Exception as e:
                raise RuntimeError(f"N9 preflight failed for {key}, see preview log") from e
    for c in campaigns:
        core.pin(c.out/"n9-preview.json",{str(s):previews[c.p.case,s] for s in SEEDS})
    core.pin(root/"preflight.json",signature(campaigns,mapping))
    print("CHECK PASSED: 40 real N9 proposals, zero new physical calls",flush=True)


def signature(campaigns, mapping):
    return dict(cpus=mapping,plans=[digest(c.plan) for c in campaigns],
                previews=[sha256(c.out/"n9-preview.json") for c in campaigns])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for flag in ("plan","check","run","summarize"):
        mode.add_argument("--"+flag,action="store_true")
    parser.add_argument("--until",type=int,choices=NODES,default=END)
    parser.add_argument("--physical",type=Path)
    parser.add_argument("--runs",type=Path)
    parser.add_argument("--repository",type=Path)
    args=parser.parse_args()
    require(len(set(JOBS))==WORKERS==2*len(SEEDS) and len(OLD)==6 and len(NEW)==14,"Wrong cohort")
    print(json.dumps(dict(arm=ARM,seeds=SEEDS,workers=WORKERS,per_case=20,threads=1,
                          reference=z.FIVE,initial=8,until=args.until,
                          new_calls=2*calls(args.until),dispatch_cap_Wh=47000,
                          solver_wall_seconds=TIMEOUT)),flush=True)
    if args.plan:
        return
    require(args.physical and args.runs and args.repository,"Missing paths")
    code=base.git("rev-parse","HEAD")
    require(not base.git("status","--porcelain","--untracked-files=no"),"Tracked changes")
    if os.getenv("A3_EXPECT_SHA"):
        require(code==os.environ["A3_EXPECT_SHA"],"Unexpected Git commit")
    base.PHYSICAL=args.physical.resolve()
    os.environ["X57_R9_PHYSICAL"]=str(base.PHYSICAL)
    base.verify_base()
    root=args.runs.resolve()/ROOT_NAME
    root.mkdir(parents=True,exist_ok=True)
    with x.locked(root/"coordinator.lock"):
        from importlib.metadata import version
        deps={name:version(name) for name in ("torch","gpytorch","botorch","scipy","numpy","scikit-learn","RCAIDE_LEADS")}
        print("Pinned code",code,"dependencies",deps,flush=True)
        if not args.summarize:
            mapping=affinity(root,os.getenv("A3_CPUS",""),os.getenv("A3_EXCLUDE_CPUS",""))
            print("40 distinct physical cores",mapping,flush=True)
        read=z.archive(args.repository)
        campaigns=[]
        for case in "AB":
            source=json.loads(read(f"plans/case{case}-formal-plan.json"))
            p,plan=make_plan(base.PHYSICAL,case,code,source)
            plan["environment_versions"]=deps
            campaigns.append(Campaign(root/f"case{case}",p,plan,read))
        if not args.summarize:
            core.pin(root/"affinity.json",mapping)
            if args.check or not (root/"preflight.json").exists():
                preflight(campaigns,mapping,root)
            require(base.read(root/"preflight.json")==signature(campaigns,mapping),"Preflight mismatch")
        if args.check:
            return
        if args.run:
            jobs=slots(campaigns,mapping,args.until)
            print("DISPATCH",len(jobs),"jobs in one pool",flush=True)
            x.server.batch(campaigns,jobs,WORKERS)
        for c in campaigns:
            for n in NODES:
                if n<=args.until:
                    c.checkpoint(n)
        require(all(not c.blocked and args.until in c.exports for c in campaigns),
                "Incomplete. Check progress.json and isolated.json for each case.")
        print("COMPLETE",root,args.until,"new online slots",2*calls(args.until),flush=True)


if __name__=="__main__":
    main()
