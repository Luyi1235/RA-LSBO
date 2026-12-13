"""Rescreen the archived constraints without changing wing aerodynamics or calling RCAIDE."""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORMAL = "fca0e5748b498bf40863374bd5318846ae784a13:results/x57-formal320-fresh-20261130-140519"
PILOT = "d6472083d4b6463e653b6a0b6723f3c5de7e91ab:results/x57-response-risk-fixed-20261212-210217"
SHARED = "ce3b3cfc380b7c925dc8108a36e79c59783f4b2e:results/x57-cold-nested-four-fresh-20261211-210347"
C = "215dc1b4c280a0d60fda1bd0072a6a05154a02aa:results/x57-case-c-mass-qualification-5aade73bea"
SEEDS = [501936311,181639355,1869184315,797180914,1232260920,1724765496]
LIMITS = (31.4,31.5,31.6,32.,32.5,33.,34.,None)


def read(ref):
    return subprocess.check_output(["git","show",ref],cwd=ROOT)


def rows(ref, seed, arm=None, end=320):
    p = subprocess.Popen(["git","show",ref+f"/calls_{seed}.jsonl.gz"],stdout=subprocess.PIPE,cwd=ROOT)
    out = []
    with gzip.GzipFile(fileobj=p.stdout) as file:
        for r in map(json.loads,file):
            if r["event"]!="settled" or (arm and r["arm"]!=arm) or r["evaluation"]>end:
                continue
            f=r["feedback"]
            if f["completion"]:
                lift=r["worker_result"]["metrics"]["simplified_powered_lift"]
                assert abs(lift["equivalent_stall_speed_mps"]-31.4-f["constraints"]["stall_speed"])<1e-6
            out.append(dict(i=r["evaluation"],seed=seed,arm=r["arm"],**f))
    assert p.wait()==0
    return out


def usable(r,limit):
    if not r["completion"]:
        return False
    g=r["constraints"]
    assert all(v is not None for v in g.values())
    return (limit is None or g["stall_speed"]+31.4<=limit) and all(v<=0 for k,v in g.items() if k!="stall_speed")


def summary(a,limit):
    passed=[r for r in a if usable(r,limit)]
    n=sum(bool(r["completion"]) for r in a)
    energy=sum(r["outcome"]=="engineering_energy_stop" or
               (bool(r["completion"]) and r["constraints"]["usable_energy"]>0) for r in a)
    return dict(count=len(a),complete=n,pass_count=len(passed),energy_fail=energy,
                stall_only=sum(usable(r,None) for r in a)-len(passed),
                meet_target=sum(r["objective_Wh"]<=47500 for r in passed),
                zero_usable_seeds=len({r["seed"] for r in a}-{r["seed"] for r in passed}))


def main():
    with ThreadPoolExecutor(max_workers=8) as pool:
        shared=[pool.submit(rows,SHARED,s,"shared",8) for s in SEEDS]
        full=[pool.submit(rows,PILOT,s,"response_full") for s in SEEDS]
        prior=[pool.submit(rows,FORMAL,s) for s in [104729,130363,155921,196613,230003,262147]]
        init,trial,formal=([r for job in group for r in job.result()] for group in (shared,full,prior))
    assert (len(init),len(trial),len(formal))==(48,336,8832)
    records=json.loads(read(C+"/report.json"))["records"]
    pairs={}
    for r in records:
        if r["mode"]!="control":
            pairs.setdefault(r["design"],{})[r["mode"]]=r["feedback"]
    assert len(pairs)==24
    assert all(usable(r,31.4)==r["usable"] for r in init+trial+formal+[f for v in pairs.values() for f in v.values()])
    sets={"initial8":init,"formal32":[r for r in formal if r["arm"]=="shared"],
          "formal_all":formal,"online":trial,"early":[r for r in trial if r["i"]<=32],
          "late":[r for r in trial if r["i"]>32],
          "late_other5":[r for r in trial if r["i"]>32 and r["seed"]!=1869184315],
          "late_1869184315":[r for r in trial if r["i"]>32 and r["seed"]==1869184315]}
    with (Path(__file__).resolve().parents[1]/"x57_stall_validation/replay.csv").open() as f:
        examples=[r for r in csv.DictReader(f) if 19<=int(r["i"])<=23]
    assert len(examples)==5
    dist=statistics.NormalDist()
    report=[]
    for v in LIMITS:
        normal={k for k,p in pairs.items() if usable(p["normal"],v)}
        heavy={k for k,p in pairs.items() if usable(p["heavy"],v)}
        shifted=None
        if v is not None:
            shifted={g:statistics.mean(dist.cdf(dist.inv_cdf(float(r["prob_"+g]))+
                    (v-31.4)/float(r["sd_"+g])) for r in examples) for g in ("48","40","56")}
            shifted["satisfied"]=sum(float(r["observed_g"])+31.4<=v for r in examples)
        report.append(dict(limit=v,shift_19_23=shifted,case_c=dict(normal=len(normal),heavy=len(heavy),joint=len(heavy & normal),
                         lost=len(normal-heavy)),**{key:summary(a,v) for key,a in sets.items()}))
    return dict(sources=[FORMAL,PILOT,SHARED,C],new_calls=0,analysis=report)


if __name__=="__main__":
    print(json.dumps(main(),indent=2))
