"""Case B paired ablations. Only the three ablated policies dispatch new calls."""
import sys
from pathlib import Path
ENTRY=Path(__file__).resolve()
sys.path.insert(0,str(ENTRY.parents[2]))
from experiments.x57_case_b_formal import run as runner, results
from experiments.x57_case_b_formal.run_probe import publish, INPUT, PARENT
from experiments.x57_case_b_formal.model import SEEDS, DIRECT, INITIAL, END, NODES, Problem, require
from contextlib import ExitStack, redirect_stdout
from tempfile import TemporaryDirectory
from statistics import mean,median
import gzip
import json
import argparse
from threading import Lock
from experiments.x57_case_b_ablation.adapter import ARMS

base=runner.base
REF="610029bc943da0158a14cff35492686d49ab99aa"
ORIGINAL="98dbe41dd23928407c61f949e873f0796501f1f4"
TOTAL=len(SEEDS)*len(ARMS)*(END-INITIAL)
TARGET=1.25
ARM0="old_cold_gp"


def serve(arm_type=None):
    import torch
    from experiments.x57_case_b_ablation.adapter import Arm
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output=sys.stdout
    with redirect_stdout(sys.stderr), TemporaryDirectory(prefix="b-ablate-") as tmp:
        init=json.loads(sys.stdin.readline())
        p=Problem(init["physical"],Path(tmp)/"unused")
        require(p.schema_id==init["schema_id"],"Optimizer schema mismatch")
        state=(arm_type or Arm)(p,init["arm"],init["seed"],init["initial"],Path(tmp)/"optimizer")
        for line in sys.stdin:
            req=json.loads(line)
            require(req["seed"]==init["seed"],"Cross-seed request")
            if req["previous"] is not None:
                state.tell(req["previous"])
            result=state.ask() if req["ask"] else None
            print(json.dumps(result,allow_nan=False),file=output,flush=True)


def references(problem):
    import csv
    old=base.read(INPUT/"plan.json")
    require(old["code"]==PARENT and old["schema_id"]==problem.schema_id
            and old["contract"]==problem.contract_id,"Physical inputs changed")
    require(old["total_budget"]==END and old["initial"]==INITIAL and tuple(old["seeds"])==SEEDS,"Plan mismatch")
    with (INPUT/"checkpoints.csv").open(newline="") as stream:
        original={(int(r["seed"]),int(r["n"])): r for r in csv.DictReader(stream) if r["arm"]==DIRECT}
    data={}
    for s in SEEDS:
        with gzip.open(ENTRY.parent/"reference"/f"calls_{s}.jsonl.gz") as f:
            rows=[json.loads(line) for line in f]
        with gzip.open(INPUT/f"calls_{s}_shared.jsonl.gz") as f:
            shared=[json.loads(line) for line in f]
        require([dict((k,v) for k,v in r.items() if k!="origin") for r in rows[:INITIAL]]==shared,
                "Shared observations differ")
        require([r["candidate"] for r in shared]==old["rosters"][str(s)]["points"],"Initial design mismatch")
        require(len(rows)==len({r["candidate_id"] for r in rows})==END,"Reference length or duplicate")
        for i,row in enumerate(rows,1):
            arm="shared" if i<=INITIAL else DIRECT
            require((row["seed"],row["evaluation"],row["arm"])==(s,i,arm) and row["charged"],"Reference identity")
            require(problem.request(row,PARENT,s,arm,i)["candidate_id"]==row["candidate_id"],"Design mismatch")
        data[s]=rows
    return data,original


def summary(rows,seed,arm):
    r=results.summarize(rows,seed,arm)
    r["first_target"]=next((x["evaluation"] for x in rows if x["feedback"]["usable"]
                            and x["kg_per_kWh"]>=TARGET),None)
    return r


def paired(records,original,end):
    data={(r["seed"],r["arm"],r["n"]):r for r in records}
    detail,aggregate=[],[]
    for n in NODES:
        if n>end:
            continue
        for arm in (*ARMS,ARM0):
            subset=[]
            for s in SEEDS:
                a=data[s,DIRECT,n]
                if arm==ARM0:
                    old=original[s,n]
                    b=dict(best_kg_per_kWh=float(old["best_kg_per_kWh"]) if old["best_kg_per_kWh"] else None,
                           first_feasible=int(old["first_feasible"]) if old["first_feasible"] else None)
                else:
                    b=data[s,arm,n]
                x,y=a["best_kg_per_kWh"],b["best_kg_per_kWh"]
                common=x is not None and y is not None
                delta=x-y if common else None
                result=("tie" if abs(delta)<=1e-12 else "win" if delta>0 else "loss") if common else (
                    "only_direct" if x is not None else "only_control" if y is not None else "neither")
                cold=a["initial_feasible"]==0
                subset.append(dict(n=n,seed=s,control=arm,direct=x,variant=y,result=result,
                            delta=delta,improvement_pct=100*delta/y if common else None,
                            zero_feasible_init=cold,first_feasible_direct=a["first_feasible"],
                            first_feasible_control=b["first_feasible"],
                            cold_gain=(b["first_feasible"] or n+1)-(a["first_feasible"] or n+1) if cold else None,
                            first_target_direct=a["first_target"],first_target_control=b.get("first_target"),
                            target_gain=(b["first_target"] or n+1)-(a["first_target"] or n+1) if arm!=ARM0 else None))
            detail.extend(subset)
            def avg(field,func=mean):
                values=[r[field] for r in subset if r[field] is not None]
                return func(values) if values else None
            counts={k:sum(r["result"]==k for r in subset) for k in
                    ("win","loss","tie","only_direct","only_control","neither")}
            aggregate.append(dict(n=n,control=arm,paired=sum(counts[k] for k in ("win","loss","tie")),
                        mean_delta=avg("delta"),median_delta=avg("delta",median),
                        mean_improvement_pct=avg("improvement_pct"),mean_cold_gain=avg("cold_gain"),
                        mean_target_gain=avg("target_gain"),**counts))
    return detail,aggregate


class Campaign(runner.Campaign):
    entry = ENTRY
    arms = ARMS
    @property
    def expected_calls(self):
        return TOTAL
    label = "CASE_B_ABLATION"

    def export_stage(self,end):
        base.verify_base()
        folder=self.out/(self.out.name+f"-n{end}")
        folder.mkdir(exist_ok=True)
        runner.pin(folder/"plan.json",self.plan)
        files=[folder/"plan.json"]
        records=[]
        for seed in SEEDS:
            for arm in (DIRECT,*ARMS):
                if arm==DIRECT:
                    rows=self.reference[seed][:end]
                else:
                    rows=list(self.initial[seed])
                    path=folder/f"calls_{seed}_{arm}.jsonl.gz"
                    files.append(path)
                    with gzip.GzipFile(str(path),"wb",mtime=0) as stream:
                        for i in range(INITIAL+1,end+1):
                            task=self.tasks/str(seed)/arm/f"{i:03d}"
                            row=results.verify(task,self.p,self.plan,seed,arm,i)
                            require(row["proposal"]["risk_audit"]["variant"]==arm,"Wrong policy")
                            rows.append(row)
                            stream.write((json.dumps(row,sort_keys=True,allow_nan=False)+"\n").encode())
                require(len({r["candidate_id"] for r in rows})==end,"Duplicate candidate")
                records.extend(summary(rows[:n],seed,arm) for n in NODES if n<=end)
        count=len(SEEDS)*len(ARMS)*(end-INITIAL)
        claims=[f for f in self.tasks.glob("*/*/*/started.json") if int(f.parent.name)<=end]
        require(count==len(claims),"Unaccounted evaluation")
        detail,stats=paired(records,self.original,end)
        for name,values in (("checkpoints",records),("paired",detail),("comparison",stats)):
            path=folder/(name+".csv")
            results.table(path,values)
            files.append(path)
        base.write(folder/"report.json",dict(checkpoint=end,new_calls=count,shared_calls_reused=48,
                   direct_source=REF,development_only=True,comparison=stats))
        files.append(folder/"report.json")
        print("VERIFIED_CASE_B_ABLATION_CHECKPOINT",end,count,flush=True)
        self.pending[end]=(folder,files)
        self.flush_uploads()

    def flush_uploads(self):
        for n,(folder,files) in list(self.pending.items()):
            try:
                publish(folder,self.plan,files)
            except (OSError,base.subprocess.SubprocessError,IndexError) as exc:
                print("UPLOAD PENDING",n,exc,flush=True)
            else:
                del self.pending[n]

    def execute(self,reference,original,check):
        from experiments.x57_five_method_paper.durable import locked
        for claim in self.tasks.glob("*/*/*/started.json"):
            with locked(claim.parent/"worker.lock"):
                require(all((claim.parent/n).exists() for n in ("mass.json","response.json")),
                        "Inspect unfinished call "+str(claim))
        self.reference,self.original=reference,original
        self.initial={s:reference[s][:INITIAL] for s in SEEDS}
        pairs=[(s,a) for a in self.arms for s in SEEDS]
        with ExitStack() as stack:
            self.histories={k:list(self.initial[k[0]]) for k in pairs}
            self.local={}
            first={}
            gate=Lock()
            def setup(s,arm):
                init=dict(arm=arm,seed=s,schema_id=self.p.schema_id,physical=str(self.p.base),
                          initial=self.initial[s])
                with gate:
                    step=stack.enter_context(runner.service(self.entry,sys.executable,self.out/f"{s}-{arm}.log",init))
                first[s,arm]=step(s,None)
                require(first[s,arm]["proposal"]["risk_audit"]["variant"]==arm,"Wrong ablation")
                def resume(seed,last,ask=True):
                    if last is None:
                        return first[seed,arm]
                    return step(seed,last,ask)
                self.live[s,arm]=(resume,Lock())
            self.jobs([(f"check/{s}/{a}",setup,(s,a)) for s,a in pairs])
            runner.pin(self.out/"first.json",{f"{s}/{a}":v["candidate"] for (s,a),v in first.items()})
            print(f"VERIFIED_{self.label}_PRECHECK",len(first),flush=True)
            if check:
                return
            for n in NODES:
                self.jobs([(f"{s}/{a}",self.trajectory,(s,a,n)) for s,a in pairs])
                self.export_stage(n)
        require(len(self.done)==self.expected_calls,"Unexpected final budget")
        self.flush_uploads()
        require(not self.pending,"Retry uploads with the same command")
        print(f"VERIFIED_{self.label}",self.expected_calls,flush=True)


def main():
    from experiments.x57_five_method_paper.durable import locked
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=12,choices=range(1,13))
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    code=base.git("rev-parse","HEAD")
    require(not base.git("status","--porcelain","--untracked-files=no"),"Tracked changes")
    out=runner.HOME/"runs"/("x57-case-b-ablation-"+code[:10])
    out.mkdir(parents=True,exist_ok=True)
    with locked(runner.HOME/".x57-formal320.lock"):
        base.verify_base()
        p=Problem(base.PHYSICAL,out/"unused")
        reference,original=references(p)
        plan=dict(code=code,reference=REF,pre_correction=ORIGINAL,arms=ARMS,seeds=SEEDS,
                  total_budget=END,initial=INITIAL,workers=args.workers,new_calls=TOTAL,
                  checkpoints=NODES,primary=64,secondary_kg_per_kWh=TARGET,development_only=True)
        runner.pin(out/"plan.json",plan)
        runner.TOTAL=TOTAL
        print("Case B ablation",out,flush=True)
        Campaign(out,plan,p).execute(reference,original,args.prepare_only)


if __name__=="__main__":
    if sys.argv[1:2]==["--service"]:
        serve()
    else:
        main()
