"""Policy adapters share the same conditional grammar, feedback and engineering screens."""
import sys
import json
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from pathlib import Path
from .domain import Problem, DUAL, model, expected, mass
from experiments.x57_case_b_transport.run import validate as original
from .physics import phase_command
from ra_lsbo.budget import digest

require=mass.require
ARMS=("direct","no_partial_energy","local_risk","no_risk_head")
EXTERNAL=model.ARMS[1:]


def validate(task,raw,audit,constraints,checks):
    row=original(task,raw,audit,constraints,checks)
    d=task["point"]["discrete"]
    require(audit["realized_sections"]==task["stations"] or all(
        abs(x[k]-y[k])<1e-7 for x,y in zip(audit["realized_sections"],task["stations"]) for k in x),
        "Realized wing mismatch")
    require(len(audit["realized_sections"])==4,"Missing realized sections")
    row["layout"]=d["prop_layout"]
    phases=audit.get("phases",[])
    if d["prop_layout"]==DUAL:
        require([r["segment"] for r in phases]==[s["tag"] for s in audit["segments"]],"Group schedule incomplete")
        for r in phases:
            cmd=phase_command(r["segment"],task["point"]["continuous"])
            require(r["command"]==cmd and ((r["mean_auxiliary_W"]>0 and not r["residual_CdA_m2"])
                    if cmd else (r["mean_auxiliary_W"]==0 and r["residual_CdA_m2"]>0)),"Bad group power or drag")
    else:
        require(not phases,"Unexpected lift group")
    row["hardware"]=dict(phases=phases,sections=audit["realized_sections"],rotors=audit["rotor_centres_m"],
                         mass=task["installed"])
    return row


def record(task,proposal,receipt,raw,folder):
    require(task["point"]==proposal["candidate"],"Point mismatch")
    old=dict(proposal,candidate=dict(task["candidate"],continuous=dict(task["candidate"]["continuous"],
                                                                     payload_kg=task["payload_kg"])))
    row=model.record(task,old,receipt,raw,folder)
    row.update(candidate=task["point"],hardware=receipt["hardware"])
    energy=row["feedback"]["objective_Wh"]
    if task["mode"]=="arch_A":
        row["feedback"]["optimization_loss"]=energy
    row["score"]=None if energy is None else -row["feedback"]["optimization_loss"]
    return row


def policy(p,arm,seed,initial,folder):
    if arm=="local_risk":
        from experiments.x57_case_b_sharing.adapter import Arm
        return Arm(p,arm,seed,initial,folder)
    if arm in ARMS[1:]:
        from experiments.x57_case_b_ablation.adapter import Arm
        return Arm(p,arm,seed,initial,folder)
    state=model.Policy(p,arm,seed,initial,folder)
    if arm=="direct":
        from experiments.x57_case_b_formal.cold_margin import BoundaryGP
        state.engine.optimizer.cold_margin_factory=BoundaryGP
    return state


def fixture(p,seed,arm,pos,pick,cold):
    from experiments.x57_case_b_formal.check import synthetic
    from .domain import layout
    from .physics import phase_command
    task=p.request(pick,"synthetic",seed,arm,pos)
    raw=synthetic(task,pos%4==0,cold or pos%3==0)
    checks=expected(p.base,task)[task["design"]]
    ledger=checks[task["mode"]]
    m=ledger["mission_kg"]
    g,aux,_=layout(task["point"],p.config["geometry"])
    audit=dict(mass=ledger,request_hash=digest(task),segments=[],realized_sections=task["stations"],
               rotor_centres_m=g["y_positions_m"]+aux,phases=[])
    for seg in raw["metrics"]["mission_solver_segments"]:
        tag=seg["segment"]
        audit["segments"].append(dict(tag=tag,minimum_kg=m,maximum_kg=m))
        if aux:
            cmd=phase_command(tag,task["point"]["continuous"])
            audit["phases"].append(dict(segment=tag,command=cmd,mean_auxiliary_W=cmd*1000,residual_CdA_m2=0. if cmd else .01))
    result=validate(task,raw,audit,p.required_constraints,checks)
    result.update(start="0",finish="1",pid=1)
    return record(task,pick,result,raw,"synthetic")


def smoke(p,points,arm,cold,tmp):
    seed=model.SEEDS[0]
    rows=[fixture(p,seed,"shared",i,dict(candidate=x,phase="initial",proposal={}),cold)
          for i,x in enumerate(points,1)]
    state=policy(p,arm,seed,rows,Path(tmp)/("cold" if cold else "warm"))
    keys=[]
    for pos in (9,10):
        pick=state.ask()
        row=fixture(p,seed,arm,pos,pick,cold)
        keys.append(row["candidate_id"])
        state.tell(row)
    require(len(set(keys))==2 and not set(keys)&{x["candidate_id"] for x in rows},"Duplicate proposal")
    return keys


def serve():
    output=sys.stdout
    with redirect_stdout(sys.stderr),TemporaryDirectory(prefix="x57-mda-") as tmp:
        msg=json.loads(sys.stdin.readline())
        arm,seed=msg["arm"],msg["seed"]
        if arm in (*ARMS,*model.EXTERNAL):
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        p=Problem(msg["physical"],Path(tmp)/"unused",msg["case"])
        require(p.schema_id==msg["schema_id"],"Worker schema mismatch")
        if "probe" in msg:
            result={k:smoke(p,msg["probe"],arm,k=="cold",tmp) for k in ("cold","warm")}
            print(json.dumps(result),file=output,flush=True)
            return
        state=policy(p,arm,seed,msg["initial"],Path(tmp)/"online")
        for line in sys.stdin:
            q=json.loads(line)
            require(q["seed"]==seed,"Wrong seed")
            if q["previous"] is not None:
                state.tell(q["previous"])
            print(json.dumps(state.ask() if q["ask"] else None,allow_nan=False),file=output,flush=True)
