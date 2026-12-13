"""Frozen-history ranking on already measured choices. Never evaluate a new aircraft."""
import os
import sys
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
import argparse
import json
import gzip
import math
import csv
import subprocess

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from experiments.x57_stall_sensitivity.analyze import ROOT, SEEDS, SHARED, PILOT


def load(ref, seed, arms):
    proc=subprocess.Popen(["git","show",ref+f"/calls_{seed}.jsonl.gz"],cwd=ROOT,stdout=subprocess.PIPE)
    records={a:{} for a in arms}
    with gzip.GzipFile(fileobj=proc.stdout) as f:
        for r in map(json.loads,f):
            if r["event"]=="settled" and r["arm"] in records and r["evaluation"]<=64:
                records[r["arm"]][r["evaluation"]]=r
    assert proc.wait()==0
    return records


def run(job):
    seed,lo,hi=job
    import torch
    torch.set_num_threads(1)
    from ra_lsbo.x57_live import X57LiveProblem
    from experiments.x57_response_risk_pilot.adapter import ResponseNative
    from experiments.x57_case_c_payload.prepare import FROZEN, frozen_equations, wing_model
    mass=frozen_equations(FROZEN)
    def dry(c):
        x=c.continuous
        cl=2*(x["thickness_to_chord"]/.12)**.15
        cl3=cl/(1+cl/(math.pi*x["aspect_ratio"]*.8))
        return math.sqrt(2*(1156+mass(wing_model(x)))*9.81/(1.225*x["wing_area"]*cl3))-31.4
    a=load(SHARED,seed,["shared","n8_interval"])
    b=load(PILOT,seed,["response_full","response_masked"])
    init=[a["shared"][i] for i in range(1,9)]
    rows=[]
    with TemporaryDirectory() as d, open(os.devnull,"w") as sink,redirect_stdout(sink):
        prob=X57LiveProblem(FROZEN,HERE.parent/"x57_case_c_payload/config.json",Path(d)/"unused")
        from lsbo.surrogate import Surrogate, fit_gp
        algo=ResponseNative(prob,seed,init,Path(d)/"lsbo",mode="response_full",hierarchy=True)
        opt=algo.optimizer
        rep=opt.representation
        def rescore(phase,refine_surrogate):
            raw=Surrogate(opt.observations,rep,opt.problem.required_constraints,seed+i-1,45,i<33,
                          analytical_constraints=opt.problem.analytical_constraints)
            rank=refine_surrogate(raw,rep)
            assert algo.energy_fallback is None and hasattr(rank,"completion")
            train=[o for o in opt.observations if o.result.solver_success and o.result.constraints.get("stall_speed") is not None]
            fit=[o.candidate for o in train]
            target=torch.tensor([o.result.constraints["stall_speed"]-dry(o.candidate) for o in train],dtype=torch.double)
            sd=target.std().clamp_min(1e-6)
            xx=(rep.features(fit)-raw.offset)/raw.scale
            residual=fit_gp(xx,((target-target.mean())/sd).unsqueeze(-1),45,name="stall_residual")
            with torch.no_grad():
                g=rep.features(points)
                u=((g-raw.offset)/raw.scale).unsqueeze(-2)
                original,th=raw.constraints["stall_speed"]
                old=original.posterior(u)
                old_lp=torch.special.log_ndtr((th-old.mean)/old.variance.clamp_min(1e-12).sqrt()).flatten()
                alt=residual.posterior(u)
                prior=torch.tensor([dry(c) for c in points],dtype=torch.double)
                new_lp=torch.special.log_ndtr(-(prior+target.mean()+sd*alt.mean.flatten())/
                                                (sd*alt.variance.flatten().clamp_min(1e-12).sqrt()))
                ei=raw.improvement(u).flatten()
                energy=rank.native.energy.log_probability(g).flatten()
                scores=rank.score(g)
                err=abs(float(scores[0])-r['proposal']['score'])
                assert err<1e-3,(seed,i,err)
                best=min(o["feedback"]["objective_Wh"] for o in algo.history if o["feedback"]["usable"])
                for j,m in enumerate(options):
                    f=m["feedback"]
                    gain=max(best-f["objective_Wh"],0) if f["usable"] else 0.
                    rows.append(dict(seed=seed,i=i,arm=m["arm"],key=m["candidate_id"],best=best,
                                     outcome=f["outcome"],feasible=f["usable"],gain=gain,EI=ei[j].item(),
                                     energy=energy[j].item(),stall=old_lp[j].item(),residual=new_lp[j].item(),
                                     native=float(scores[j]),revised=float(scores[j]-old_lp[j].item()+new_lp[j].item()),
                                     reproduction_error=err))
            return points[0],{}
        opt.propose=rescore
        for i in range(9,hi+1):
            r=b["response_full"][i]
            if i%8==1:
                rep.fit(opt.observations,60 if i==9 else 20)
                opt.last_representation_update=i-1
            if i>=lo and (r["proposal"].get("prediction") or {}).get("log_expected_improvement") is not None:
                seen={o["candidate_id"] for o in algo.history}
                options=[]
                for m in [r,b["response_masked"][i],a["n8_interval"][i]]:
                    if m["candidate_id"] not in seen:
                        options.append(m)
                        seen.add(m["candidate_id"])
                assert options[0] is r
                if len(options)>1:
                    points=[prob.candidate_class(**m["candidate"]) for m in options]
                    opt.settings.use_prior=i<33
                    algo.energy_fallback=None
                    algo.ask()
            algo.pending=r["candidate_id"],r["phase"]
            algo.tell(dict(r,arm=algo.arm))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=12,choices=range(1,13))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False)
    jobs=[(s,lo,hi) for lo,hi in [(33,64),(9,32)] for s in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(run,j) for j in jobs]
        for j,f in zip(jobs,fs):
            rows=f.result()
            print(j,len(rows),flush=True)
            with (args.out/f"{j[0]}-{j[1]}.csv").open("w",newline="") as out:
                w=csv.DictWriter(out,list(rows[0]))
                w.writeheader()
                w.writerows(rows)
