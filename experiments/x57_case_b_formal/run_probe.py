"""Case B development fork. Run on the original workstation, no new baseline calls."""
import os
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from experiments.x57_case_b_formal import run as runner, results
from experiments.x57_case_b_formal.model import Policy, Problem, DIRECT, require, INITIAL, END
from experiments.x57_case_b_formal.cold_margin import BoundaryGP
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import json
import gzip
import subprocess
import hashlib
import uuid

base=runner.base
SOURCE="98dbe41dd23928407c61f949e873f0796501f1f4"
PARENT="91e5412eeafb4750c383066822200a55850b1454"
SEEDS=(155921,262147)
STOP=32
INPUT=HERE/"prefix"


def archived(seed,p):
    old=base.read(INPUT/"plan.json")
    require(old["code"]==PARENT and old["schema_id"]==p.schema_id and old["contract"]==p.contract_id,
            "Changed physical model or optimizer inputs")
    require(old["total_budget"]==END and old["initial"]==INITIAL,"Wrong budget")
    rows=[]
    for name,count in (("shared",8),("direct",1)):
        with gzip.open(INPUT/f"calls_{seed}_{name}.jsonl.gz") as f:
            for _ in range(count):
                row=json.loads(next(f))
                i=len(rows)+1
                require(row["seed"]==seed and row["evaluation"]==i and row["arm"]==name
                        and not row["feedback"]["usable"],"Invalid prefix")
                if i<=8:
                    require(row["candidate"]==old["rosters"][str(seed)]["points"][i-1],"Roster mismatch")
                rows.append(row)
    return rows


def fork(p,seed,rows,temp):
    # The first eight calls returned no completed engineering margins.
    # Verify that the unchanged ninth suggestion matches before sharing its observation.
    state=Policy(p,DIRECT,seed,rows[:8],temp/"model")
    state.engine.optimizer.cold_margin_factory=BoundaryGP
    pick=state.ask()
    key=p.request(pick,PARENT,seed,DIRECT,9)["candidate_id"]
    require(key==rows[-1]["candidate_id"] and pick["phase"]==rows[-1]["phase"],"Unmatched ninth proposal")
    state.tell(rows[-1])
    return state


def trajectory(out,seed,check):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p=Problem(base.PHYSICAL,out/"unused")
    plan=base.read(out/"plan.json")
    rows=archived(seed,p)
    job=runner.Campaign(out,plan,p,upload=False)
    with TemporaryDirectory() as tmp:
        state=fork(p,seed,rows,Path(tmp))
        for i in range(10,STOP+1):
            proposal=state.ask()
            if i==10:
                audit=proposal["proposal"]["risk_audit"]["cold"]
                pin=dict(seed=seed,first_new=audit["winner"],joint=audit["joint"],
                         stall_logp=audit["effects"]["stall_speed"]["log_value"])
                require(pin["stall_logp"]> -100 and "stall_speed" in audit["fitted"],"Degenerate diagnostic")
                runner.pin(out/f"preflight_{seed}.json",pin)
                if check:
                    return
            folder=job.tasks/str(seed)/DIRECT/f"{i:03d}"
            (folder.parent).mkdir(parents=True,exist_ok=True)
            if (folder/"started.json").exists():
                require(all((folder/n).exists() for n in ("response.json","mass.json")),"Inspect interrupted worker")
            row=job.evaluate(seed,DIRECT,i,proposal)
            state.tell(row)
            print("PROBE",seed,i,STOP,row["feedback"]["outcome"],flush=True)


def collect(out,p,plan):
    files=[out/"plan.json"]
    summary=[]
    for seed in SEEDS:
        rows=archived(seed,p)
        log=out/f"calls_{seed}.jsonl.gz"
        files.extend([log,out/f"preflight_{seed}.json"])
        for i in range(10,STOP+1):
            folder=out/"tasks"/str(seed)/DIRECT/f"{i:03d}"
            rows.append(results.verify(folder,p,plan,seed,DIRECT,i))
        require(len(set(r["candidate_id"] for r in rows))==STOP,"Duplicate candidate")
        with gzip.GzipFile(str(log),"wb",mtime=0) as f:
            for row in rows:
                f.write((json.dumps(row,sort_keys=True,allow_nan=False)+"\n").encode())
        for i in (16,24,32):
            summary.append(results.summarize(rows[:i],seed,DIRECT))
    count=len(list((out/"tasks").glob("*/*/*/started.json")))
    require(count==len(SEEDS)*(STOP-9),"Unexpected physical calls")
    base.write(out/"report.json",dict(development_only=True,checkpoints=summary,new_calls=count,reused=18))
    results.table(out/"checkpoints.csv",summary)
    files.extend([out/"report.json",out/"checkpoints.csv"])
    return files


def publish(out,plan,files):
    sums=out/"SHA256SUMS.txt"
    sums.write_bytes("".join(f"{runner.sha256(f)}  {f.name}\n" for f in files).encode())
    env=dict(os.environ,GIT_INDEX_FILE=str(out/("index-"+uuid.uuid4().hex)))
    git=base.git
    git("read-tree",plan["code"],env=env)
    for f in files+[sums]:
        blob=git("hash-object","-w","--stdin",data=f.read_bytes())
        git("update-index","--add","--cacheinfo","100644",blob,f"results/{out.name}/{f.name}",env=env)
    tree=git("write-tree",env=env)
    receipt=out/"commit.json"
    if not receipt.exists():
        sha=git("commit-tree",tree,"-p",plan["code"],"-m","Case B cold margin development probe")
        base.write(receipt,dict(tree=tree,sha=sha))
    saved=base.read(receipt)
    require(saved["tree"]==tree,"Changed report")
    ref="refs/heads/results/"+out.name
    git("push","origin",saved["sha"]+":"+ref)
    require(git("ls-remote","origin",ref).split()[0]==saved["sha"],"Remote mismatch")
    print("PUBLISHED",ref,saved["sha"],flush=True)


def main():
    from experiments.x57_five_method_paper.durable import locked
    code=base.git("rev-parse","HEAD")
    require(not base.git("status","--porcelain","--untracked-files=no"),"Tracked changes")
    out=runner.HOME/"runs"/("x57-case-b-cold-margin-"+code[:10])
    out.mkdir(exist_ok=True,parents=True)
    print("Development only |",out,flush=True)
    plan=dict(code=code,source=SOURCE,seeds=SEEDS,workers=2,original_budget=END,stop=STOP,
              reuse_through=9,expected_new=46,method="Direct cold boundary GP until first feasible")
    def job(seed,mode):
        with (out/f"{seed}.log").open("ab") as log:
            child=subprocess.Popen([sys.executable,"-B","-u",str(Path(__file__).resolve()),mode,str(seed)],
                                    stdout=log,stderr=log)
            while True:
                try:
                    result=child.wait(timeout=30)
                    require(result==0,f"Check {out}/{seed}.log")
                    break
                except subprocess.TimeoutExpired:
                    n=len(list((out/"tasks"/str(seed)).glob("*/*/row.json")))
                    print(seed,mode,n,"/23 new settled",flush=True)
    with locked(runner.HOME/".x57-formal320.lock"):
        base.verify_base()
        runner.pin(out/"plan.json",plan)
        for mode in ("check","online"):
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda s:job(s,mode),SEEDS))
            print("VERIFIED",mode,flush=True)
            if "--prepare-only" in sys.argv:
                return
        base.verify_base()
        files=collect(out,Problem(base.PHYSICAL,out/"unused"),plan)
        publish(out,plan,files)
        print("VERIFIED_CASE_B_COLD_MARGIN 46",flush=True)


if __name__=="__main__":
    if sys.argv[1:2] in (["check"],["online"]):
        code=base.git("rev-parse","HEAD")
        trajectory(runner.HOME/"runs"/("x57-case-b-cold-margin-"+code[:10]),int(sys.argv[2]),sys.argv[1]=="check")
    else:
        main()
