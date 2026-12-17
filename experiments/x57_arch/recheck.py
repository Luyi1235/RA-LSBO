"""P0 voltage correction. Only the four dual-family probes have changed physics."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
from .domain import DUAL, mass
from ra_lsbo.budget import digest

SOURCE="8edf511ed8d3dbbf12ae4e26b1e3136fab55b7bf"
SOURCE_CODE="3c5895e55928085e38a724f0631c2de41a7e1a9d"
FOLDER="x57-arch-b-qualify-3c5895e559-n12"
LEDGER="8892fa05b5b0a764494b636d65ce73711eb4f4201ef6a5076e99d6be21932a14"
REDO=(3,6,9,12)
require=mass.require


def load(home):
    path=Path(home)/"runs"/FOLDER[:-4]/FOLDER/"calls.jsonl.gz"
    if path.exists():
        return path.read_bytes()
    # A separate checkout can use the pinned result commit fetched into the same repository.
    return subprocess.check_output(["git","-C",str(Path(__file__).resolve().parents[2]),
        "cat-file","blob",SOURCE+":results/"+FOLDER+"/calls.jsonl.gz"])


def same_masses(left,right):
    if isinstance(left,dict):
        return (isinstance(right,dict) and left.keys()==right.keys() and
                all(same_masses(v,right[k]) for k,v in left.items()))
    # Platform-level differences in summation of wire lengths only.
    return math.isclose(left,right,rel_tol=0.,abs_tol=1.e-10)


def check_source(plan,p,data):
    require(plan["case"]==p.case=="B" and plan["stage"]=="qualify","Only B qualification can reuse P0")
    settings={k:plan[k] for k in ("config","section_tc","assumptions")}
    settings["assumptions"]=dict(settings["assumptions"])
    require(settings["assumptions"].pop("auxiliary_control",None)=="motor_nominal_voltage_fraction_v1"
            and digest(settings)=="f2ed8fb5dab95fc6a67d1b925dad098805ef5e02361fe2c36af0c3723054040d",
            "Non-control physics differ from P0")
    require(hashlib.sha256(data).hexdigest()==LEDGER,"P0 compressed ledger SHA256 mismatch")
    historical=[json.loads(line) for line in gzip.decompress(data).splitlines()]
    require(len(historical)==12,"Expected the entire P0 ledger")
    for i,r in enumerate(historical,1):
        x=plan["rosters"]["0"]["points"][i-1]
        req=p.request(dict(candidate=x),SOURCE_CODE,0,"shared",i)
        require(r["candidate"]==x and r["candidate_id"]==req["candidate_id"] and
                r["call_id"]==req["key"] and r["evaluation"]==i and r["seed"]==0 and
                r["precheck"]==req["precheck"] and r["payload_kg"]==req["payload_kg"] and
                same_masses(r["hardware"]["mass"],req["installed"]) and
                r["worker_result"]["metrics"]["mission_profile"]==plan["config"]["mission"],
                f"Changed historical design or task {i}")
        require((x["discrete"]["prop_layout"]==DUAL)==(i in REDO),"Wrong layout in P0")
        if i not in REDO:
            require(r["feedback"]["completion"] is True and not r["hardware"]["phases"],
                    "Unverified P0 control")
    return historical


def attach(plan,p,data):
    rows=check_source(plan,p,data)
    plan.update(expected_calls=4,prior=dict(commit=SOURCE,code=SOURCE_CODE,ledger_sha256=LEDGER,
                reexecute=list(REDO),reuse=[i for i in range(1,13) if i not in REDO]))
    return rows


def diagnostics(rows):
    phases=[]
    trials=[]
    for row in rows:
        if row["candidate"]["discrete"]["prop_layout"]!=DUAL:
            continue
        n=row["evaluation"]
        hw=row["hardware"]
        for seg in row["worker_result"]["metrics"].get("mission_solver_segments",[]):
            key=seg["segment"]
            first=hw.get("drive_attempts",{}).get(key,{})
            trial=seg.get("best_evaluable_trial",{})
            trials.append(dict(i=n,segment=key,converged=seg.get("converged"),
                         evaluations=seg.get("evaluations"),rejections=seg.get("rejected_domain_trials"),
                         best_residual=trial.get("residual_inf"),first_voltage_V=first.get("target_V"),
                         first_duty=first.get("duty"),input_V=first.get("input_V"),
                         rated_V=first.get("nominal_V"),last_domain_error=seg.get("last_domain_error"),
                         failure=seg.get("failure")))
        for item in hw["phases"]:
            for drive in item["drives"]:
                phases.append(dict(i=n,segment=item["segment"],command=item["command"],
                            group_mean_W=item["mean_auxiliary_W"],CdA_m2=item["residual_CdA_m2"],**drive))
    return {"segment_trials.csv":trials,"auxiliary_drives.csv":phases}
