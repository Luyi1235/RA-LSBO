"""Reconstruct matched Case B trajectories under a single engineering-margin rule."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from experiments.x57_case_b_formal import run as runner, results
from experiments.x57_case_b_formal.run_probe import SOURCE, PARENT, INPUT, publish
from experiments.x57_case_b_formal.model import SEEDS, DIRECT, ARMS, END, INITIAL, NODES, Problem, require
from contextlib import ExitStack
from threading import Lock
import gzip
import json
import csv
import argparse

base=runner.base
PROBE="436e1c4fdb66f65be36d7966fab1ca067bf1083d"
# Only the data source changes across seeds. Every ask uses exactly the same policy.
CACHED={104729:64,130363:64,155921:32,196613:8,230003:8,262147:32}
TOTAL=sum(END-v for v in CACHED.values())


def load(path):
    with gzip.open(path) as f:
        return [json.loads(line) for line in f]


def inputs(p):
    old=base.read(INPUT/"plan.json")
    require(old["code"]==PARENT and old["schema_id"]==p.schema_id and old["contract"]==p.contract_id,
            "Changed physical model or optimizer inputs")
    require(old["initial"]==INITIAL and old["total_budget"]==END and tuple(old["seeds"])==SEEDS,
            "Wrong protocol")
    cached={}
    for s,n in CACHED.items():
        rows=load(INPUT/f"calls_{s}_shared.jsonl.gz")
        require([r["candidate"] for r in rows]==old["rosters"][str(s)]["points"],"Shared roster")
        if n==END:
            rows.extend(load(INPUT/f"calls_{s}_direct.jsonl.gz"))
            require(all(r["proposal"]["risk_stage"]=="performance" for r in rows[INITIAL:]),
                    "Cold model active in reference")
        elif n==32:
            prior=load(INPUT/f"calls_{s}.jsonl.gz")
            require(prior[:INITIAL]==rows,"Probe initialization")
            rows=prior
        require(len(rows)==n,"Prefix size")
        for i,row in enumerate(rows,1):
            arm="shared" if i<=INITIAL else DIRECT
            require((row["seed"],row["arm"],row["evaluation"])==(s,arm,i) and row["charged"],"Source identity")
            require(p.request(row,PARENT,s,arm,i)["candidate_id"]==row["candidate_id"],"Stored design")
        cached[s]=rows
    return cached


def comparisons(direct,end):
    with (INPUT/"checkpoints.csv").open(newline="") as f:
        baseline=[dict(arm=r["arm"],seed=int(r["seed"]),n=int(r["n"]),
                       first_feasible=int(r["first_feasible"]) if r["first_feasible"] else None,
                       best_kg_per_kWh=float(r["best_kg_per_kWh"]) if r["best_kg_per_kWh"] else None)
                  for r in csv.DictReader(f) if r["arm"]!=DIRECT and int(r["n"])<=end]
    cols=("seed","arm","n","first_feasible","best_kg_per_kWh")
    all_rows=[{k:r[k] for k in cols} for r in direct+baseline]
    keys={(r["seed"],r["arm"],r["n"]) for r in all_rows}
    require(len(keys)==len(all_rows)==len(SEEDS)*len(ARMS)*sum(n<=end for n in NODES),"Unmatched rows")
    return all_rows,results.pairs(all_rows)


class Six(runner.Campaign):
    def progress(self):
        print("RCAIDE",len(self.done),"/",TOTAL,"active",len(self.active),flush=True)

    def evaluate(self,seed,arm,pos,proposal):
        if pos<=CACHED[seed]:
            old=self.cache[seed][pos-1]
            key=self.p.request(proposal,PARENT,seed,arm,pos)["candidate_id"]
            require(key==old["candidate_id"] and proposal["phase"]==old["phase"]
                    and proposal["proposal"]["risk_stage"]==old["proposal"]["risk_stage"],
                    f"Prefix mismatch at {seed}/{pos}. No substitution allowed.")
            return old
        folder=self.tasks/str(seed)/arm/f"{pos:03d}"
        if (folder/"started.json").exists():
            require(all((folder/n).exists() for n in ("response.json","mass.json")),"Inspect interrupted task")
        return super().evaluate(seed,arm,pos,proposal)

    def export_stage(self,end):
        base.verify_base()
        folder=self.out/(self.out.name+f"-n{end}")
        folder.mkdir(exist_ok=True)
        runner.pin(folder/"plan.json",self.plan)
        files=[folder/"plan.json"]
        summary=[]
        count=0
        for s in SEEDS:
            rows=list(self.cache[s][:end])
            for pos in range(CACHED[s]+1,end+1):
                path=self.tasks/str(s)/DIRECT/f"{pos:03d}"
                rows.append(results.verify(path,self.p,self.plan,s,DIRECT,pos))
                count+=1
            require(len(rows)==len(set(r["candidate_id"] for r in rows))==end,"Incomplete or duplicate")
            log=folder/f"calls_{s}.jsonl.gz"
            files.append(log)
            with gzip.GzipFile(str(log),"wb",mtime=0) as f:
                for i,row in enumerate(rows,1):
                    record=dict(row,origin=(SOURCE if i<=INITIAL or CACHED[s]==END or
                                 (CACHED[s]==32 and i==9) else PROBE if i<=CACHED[s] else self.plan["code"]))
                    f.write((json.dumps(record,sort_keys=True,allow_nan=False)+"\n").encode())
            for n in NODES:
                if n<=end:
                    summary.append(results.summarize(rows[:n],s,DIRECT))
        claims=[f for f in self.tasks.glob("*/*/*/started.json") if int(f.parent.name)<=end]
        require(count==len(claims)==sum(max(0,end-v) for v in CACHED.values()),"Call accounting")
        matched,paired=comparisons(summary,end)
        for name,rows in (("checkpoints",summary),("matched",matched),("paired",paired)):
            path=folder/(name+".csv")
            results.table(path,rows)
            files.append(path)
        base.write(folder/"report.json",dict(checkpoint=end,new_calls=count,reused=len(SEEDS)*end-count,
                   development_only=True,direct=summary,paired=paired))
        files.append(folder/"report.json")
        self.pending[end]=(folder,files)
        print("VERIFIED_CASE_B_SIX_CHECKPOINT",end,count,flush=True)
        self.flush_uploads()

    def flush_uploads(self):
        for end,(folder,files) in list(self.pending.items()):
            try:
                publish(folder,self.plan,files)
            except (OSError,base.subprocess.SubprocessError,IndexError) as exc:
                print("UPLOAD PENDING",end,exc,flush=True)
            else:
                del self.pending[end]

    def execute(self,cache,prepare_only):
        self.cache=cache
        self.histories,self.local={},{}
        self.initial={s:cache[s][:INITIAL] for s in SEEDS}
        def group(pairs):
            self.jobs([(str(s),self.trajectory,(s,DIRECT,n)) for s,n in pairs])
        with ExitStack() as stack:
            for s in SEEDS:
                config=dict(arm=DIRECT,schema_id=self.p.schema_id,physical=str(self.p.base),
                            cold_boundary=True,initial={str(s):self.initial[s]})
                step=stack.enter_context(runner.service(runner.ENTRY,sys.executable,self.out/f"{s}.log",config))
                self.live[s,DIRECT]=(step,Lock())
            group([(s,n) for s,n in CACHED.items() if n>INITIAL])
            print("VERIFIED_SIX_PREFIXES",sum(CACHED.values()),flush=True)
            if prepare_only:
                return
            for end in NODES:
                group([(s,end) for s in SEEDS if CACHED[s]<end])
                self.export_stage(end)
        require(len(self.done)==TOTAL,"Final call count")
        self.flush_uploads()
        require(not self.pending,"Run again to retry upload")
        print("VERIFIED_CASE_B_SIX",TOTAL,flush=True)


def main():
    from experiments.x57_five_method_paper.durable import locked
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=12,choices=range(1,13))
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    code=base.git("rev-parse","HEAD")
    require(not base.git("status","--porcelain","--untracked-files=no"),"Tracked changes")
    out=runner.HOME/"runs"/("x57-case-b-six-"+code[:10])
    out.mkdir(parents=True,exist_ok=True)
    with locked(runner.HOME/".x57-formal320.lock"):
        base.verify_base()
        p=Problem(base.PHYSICAL,out/"unused")
        cache=inputs(p)
        plan=dict(code=code,reference=SOURCE,probe=PROBE,method="Direct boundary GP for completion stage",
                  checkpoints=NODES,workers=args.workers,seeds=SEEDS,initial=INITIAL,total_budget=END,
                  prefix={str(s):n for s,n in CACHED.items()},new_calls=TOTAL,development_only=True)
        runner.pin(out/"plan.json",plan)
        print("Development panel",out,"replay first, then",TOTAL,"new calls",flush=True)
        # Parent progress counters refer only to physical calls of this campaign.
        runner.TOTAL=TOTAL
        Six(out,plan,p,upload=True).execute(cache,args.prepare_only)


if __name__=="__main__":
    main()
