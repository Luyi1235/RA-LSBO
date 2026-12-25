"""Policy adapters share the same conditional grammar, feedback and engineering screens."""
import sys
import json
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from pathlib import Path
from .domain import Problem, R3, R3_PAYLOAD, DUAL, model, expected, mass, stopped_area
from experiments.x57_case_b_transport.run import validate as original
from .physics import phase_command
import math
from ra_lsbo.budget import digest
from ra_lsbo.x57_energy_stop import acceptance_cap

require=mass.require
METHOD="RA-LSBO"
CRUISE_COMMON=("wing_area","aspect_ratio","payload_kg")
ARMS=(METHOD,"no_partial_energy","local_risk","no_risk_head")
EXTERNAL=model.ARMS[1:]
COMPLETE="complete_observations_only"
# Historical ARMS[3] remains replayable. Do not expand old run manifests.
NO_PROCESS="no_process_risk_decision"


def validate(task,raw,audit,constraints,checks,*,isolate=False):
    if isolate and raw.get("status")=="evaluation_error:ValueError":
        from .failures import power_receipt
        row=power_receipt(task,raw,audit,constraints,checks)
    else:
        row=original(task,raw,audit,constraints,checks)
    if task.get("study_revision")==R3:
        from ra_lsbo.x57_energy_stop import CAP_WH, first_crossing, dispatch_cap
        cap=acceptance_cap(task)
        m=raw["metrics"]
        f=row["feedback"]
        if f["completion"]:
            require(m["usable_terminal_energy_Wh"]==CAP_WH and
                    not first_crossing(m["mission_solver_segments"],dispatch_cap(task)),
                    "Dispatch evidence mismatch")
            energy=m["terminal_energy_Wh"]
            require(math.isclose(energy/CAP_WH-1,f["constraints"]["usable_energy"],abs_tol=1e-9),
                    "Physical terminal constraint mismatch")
            f["constraints"]["usable_energy"]=energy/cap-1
            if energy>cap and not f.get("stall_quarantine"):
                f.update(usable=False,outcome="completed_constraint_violation")
            row.update(outcome=f["outcome"],usable=f["usable"])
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
            drives=r["drives"]
            require(len(drives)==d["lift_count"] and len({v["tag"] for v in drives})==len(drives),
                    "Missing auxiliary drive records")
            for v in drives:
                target=cmd*v["nominal_V"]
                require(v["nominal_V"]>0 and v["dc_min_V"]>0 and v["dc_max_V"]>=v["dc_min_V"] and
                        0<=v["duty_min"]<=v["duty_max"]<=1 and
                        math.isclose(v["duty_min"]*v["dc_max_V"],target,abs_tol=1e-6) and
                        math.isclose(v["duty_max"]*v["dc_min_V"],target,abs_tol=1e-6) and
                        math.isclose(v["actual_mean_V"],target,abs_tol=1e-6) and
                        ((v["rpm_mean"]>0 and v["input_mean_W"]>0) if cmd else
                         v["rpm_mean"]==v["input_mean_W"]==0),"Invalid drive telemetry")
            require(math.isclose(sum(v["input_mean_W"] for v in drives),r["mean_auxiliary_W"],abs_tol=1e-6),
                    "Power sum mismatch")
            power,drag=r["mean_auxiliary_W"],r["residual_CdA_m2"]
            valid_drag=drag>0
            if "hardware_probe" in task:
                valid_drag=math.isclose(drag,task["hardware_probe"]["folded_m2"],rel_tol=0.,abs_tol=1e-10)
            if "cost_probe" in task:
                expected_drag=stopped_area(task["point"])*task["cost_probe"]["retain_drag"]
                valid_drag=math.isclose(drag,expected_drag,rel_tol=0.,abs_tol=1e-10)
            require(r["command"]==cmd and ((power>0 and drag==0) if cmd else (power==0 and valid_drag)),
                    "Bad group power or drag")
    else:
        require(not phases,"Unexpected lift group")
    if "installed_drag" in task:
        from . import integration
        integration.verify(task,phases)
    row["hardware"]=dict(phases=phases,drive_attempts=audit.get("drive_attempts",{}),sections=audit["realized_sections"],rotors=audit["rotor_centres_m"],
                         mass=task["installed"])
    return row


def record(task,proposal,receipt,raw,folder):
    require(task["point"]==proposal["candidate"],"Point mismatch")
    old=dict(proposal,candidate=dict(task["candidate"],continuous=dict(task["candidate"]["continuous"],
                                                                     payload_kg=task["payload_kg"])))
    row=model.record(task,old,receipt,raw,folder,
                     bounds=R3_PAYLOAD if task.get("study_revision")==R3 else model.BOUNDS)
    row.update(candidate=task["point"],hardware=receipt["hardware"])
    if "power_chain_failure" in receipt:
        row["power_chain_failure"]=receipt["power_chain_failure"]
    if task.get("study_revision")==R3:
        cap=acceptance_cap(task)
        row.update(dispatch_cap_Wh=cap)
        if row["feedback"]["completion"]:
            # Raw native result stays on disk. The learning view consistently
            # uses dispatch energy, including the Current stall recheck.
            g=row["feedback"]["constraints"]["usable_energy"]
            require(math.isclose(g,raw["metrics"]["terminal_energy_Wh"]/cap-1,abs_tol=1e-10),
                    "Lost dispatch margin")
            row["worker_result"]=dict(raw,constraints=dict(raw["constraints"],usable_energy=g),
                                      status="constraint_violation" if g>0 else raw["status"])
    if "case_b_installation" in task:
        row.update(case_b_installation=task["case_b_installation"], hardware_probe=task["hardware_probe"])
    if task.get("current_probe") or task.get("survey_probe"):
        row.update(diagnostic_only=True,score=None)
        if task.get("current_probe"):
            row["current_probe"]=True
        if task.get("survey_probe"):
            row["survey_probe"]=True
        if "atlas_probe" in task:
            row["atlas_probe"]=task["atlas_probe"]
        if "validation_probe" in task:
            row["validation_probe"]=task["validation_probe"]
        if "hardware_probe" in task:
            row["hardware_probe"]=task["hardware_probe"]
        row["feedback"]["optimization_loss"]=None
        return row
    if "cost_probe" in task:
        row.update(cost_probe=task["cost_probe"],diagnostic_only=True,score=None)
        if "nacelle_probe" in task:
            row["nacelle_probe"]=task["nacelle_probe"]
        row["feedback"]["optimization_loss"]=None
        return row
    energy=row["feedback"]["objective_Wh"]
    if task["mode"]=="arch_A":
        if task.get("case_a_r9"):
            row["dispatch_cap_Wh"]=acceptance_cap(task)
        row["feedback"]["optimization_loss"]=energy
    row["score"]=None if energy is None else -row["feedback"]["optimization_loss"]
    return row


class RALSBO(model.Policy):
    """Translate the public method name only at the frozen policy interface."""
    def __init__(self,p,seed,initial,folder):
        from experiments.x57_case_b_formal.cold_margin import BoundaryGP
        super().__init__(p,model.DIRECT,seed,initial,folder)
        self.engine.optimizer.cold_margin_factory=BoundaryGP

    def tell(self,row):
        require(row["arm"]==METHOD,"Wrong RA-LSBO trajectory")
        super().tell(dict(row,arm=model.DIRECT))


def _policy(p,arm,seed,initial,folder):
    if arm=="local_risk":
        from experiments.x57_case_b_sharing.adapter import Arm
        return Arm(p,arm,seed,initial,folder)
    if arm in ARMS[1:]:
        from experiments.x57_case_b_ablation.adapter import Arm
        return Arm(p,arm,seed,initial,folder)
    if arm==METHOD:
        return RALSBO(p,seed,initial,folder)
    return model.Policy(p,arm,seed,initial,folder)


def policy(p,arm,seed,initial,folder):
    if arm == NO_PROCESS:
        require(getattr(p,"r4",False) and getattr(p,"r9",False) and getattr(p,"boundary",False)
                and not getattr(p,"joint_improvement",False) and not getattr(p,"cbob",False),
                "Process decision ablation requires the frozen R9 policy")
    if getattr(p,"r4",False) and arm in (*ARMS,COMPLETE,NO_PROCESS):
        if arm==COMPLETE:
            require(p.case=="A" and getattr(p,"r9",False),"Complete-only control requires Case A R9")
            from .r4_policy import CompleteArm as Arm
        elif getattr(p,"joint_improvement",False):
            from .r6_policy import Arm
        else:
            from .r4_policy import Arm
        from ra_lsbo.support_search import SupportSearch
        state=Arm(p,arm,seed,initial,folder)
        state.engine.optimizer.support_search=SupportSearch(state.engine.history,axial_escape=True)
        return state
    state=_policy(p,arm,seed,initial,folder)
    if p.revision and arm in ARMS:
        from ra_lsbo.support_search import SupportSearch
        engine=state.engine
        engine.optimizer.support_search=SupportSearch(engine.history)
        engine.optimizer.representation.cruise_axes=len(p.space.continuous)
        if p.revision==R3:
            engine.optimizer.transport_prior=True
            names=[v.name for v in p.space.continuous]
            engine.optimizer.representation.cruise_subspace=tuple(names.index(k) for k in CRUISE_COMMON)
    return state


def synthetic_phase(tag,cmd,count):
    drives=[dict(tag=f"lift_prop_{i}",nominal_V=268.8,dc_min_V=537.6,dc_max_V=537.6,
                 duty_min=cmd/2,duty_max=cmd/2,actual_mean_V=cmd*268.8,rpm_mean=cmd*5200,
                 input_mean_W=cmd*1000/count) for i in range(count)]
    return dict(segment=tag,command=cmd,drives=drives,mean_auxiliary_W=cmd*1000,
                residual_CdA_m2=0. if cmd else .01)


def fixture(p,seed,arm,pos,pick,cold):
    from experiments.x57_case_b_formal.check import synthetic
    from .domain import layout
    from .physics import phase_command
    task=p.request(pick,"synthetic",seed,arm,pos)
    if p.case=="B":
        from . import hardware
        task=hardware.case_b_task(task)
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
            phase=synthetic_phase(tag,cmd,len(aux))
            if not cmd and "hardware_probe" in task:
                phase["residual_CdA_m2"]=task["hardware_probe"]["folded_m2"]
            audit["phases"].append(phase)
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
        if (p.revision or getattr(p,"r9",False)) and arm in (*ARMS,COMPLETE,NO_PROCESS):
            q=pick["proposal"]
            if arm!="no_risk_head" and not getattr(p,"r4",False):
                require(q["engineering_energy_fit"]["cruise_axes"]==len(p.space.continuous),
                        "Missing additive cruise component")
            if getattr(p,"r4",False):
                from . import r4
                require(q["protocol"]==r4.PROTOCOL and q["performance_prior"]==r4.study(getattr(p,"r9",False))["performance_prior"]
                        and q["engineering_energy_fit"]["axes"]==len(p.space.continuous)
                        and q["engineering_energy_fit"]["mode"]=="verified_prefix_gp"
                        and q["engineering_energy_fit"]["dispatch_cap_Wh"]==p.dispatch_cap_Wh,"Wrong R5 settings")
                if getattr(p,"r9",False):
                    require(q.get("r9")==r4.R9 and not q["performance_gp_use_learned_mean"]
                            and (r4.decision_fields(q)["objective_log_shift"] is None)==cold,"Wrong R9 objective")
                if getattr(p,"boundary",False):
                    require(q.get("boundary")==r4.BOUNDARY and "joint_forecast" not in q and "cbob" not in q
                            and (r4.decision_fields(q)["boundary_log_gain"] is None)==cold,
                            "Wrong R8 acquisition")
                if getattr(p,"cbob",False):
                    require(q.get("cbob")==r4.CBOB and "joint_forecast" not in q
                            and (r4.decision_fields(q)["cbob_log_gain"] is None)==cold,
                            "Wrong CBOB stage")
                if getattr(p,"joint_improvement",False):
                    require((q["joint_forecast"] is None)==cold,"Wrong refinement stage")
            elif p.revision==R3:
                require(q.get("performance_prior")=="payload_over_observed_median_kWh","Missing trend")
                if arm!="no_risk_head":
                    fit=q["engineering_energy_fit"]
                    require(len(fit["cruise_subspace"])==3 and fit["dispatch_cap_Wh"]==p.dispatch_cap_Wh,
                            "Wrong response geometry or cap")
            if arm == NO_PROCESS:
                from .process_gate import check_decision_trace
                check_decision_trace(q["risk_audit"])
                require(q["risk_audit"]["process_risk_used"] is False and
                        q["risk_training_rows"] > 0 and not q["risk_audit"]["completion_off"]
                        and q["applied_process_weight"] == 1.0, "R9 A3 gate not active")
            if arm==COMPLETE:
                require(q["training_rows"]==pos-3 and q["charged_before"]==pos-1
                        and q["risk_training_rows"]==pos-3 and not q["engineering_energy_fit"]["n_prefix"],
                        "Incomplete evaluations leaked into A1")
            if not cold and pos==10 and arm!=COMPLETE:
                require(q["support_search"]["mode"]=="bounded","Recovery smoke check failed")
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
        if arm in (*ARMS,COMPLETE,NO_PROCESS,*model.EXTERNAL):
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        p=Problem(msg["physical"],Path(tmp)/"unused",msg["case"],revision=msg.get("revision"))
        if msg.get("protocol"):
            from . import r4
            require(msg["protocol"]==r4.PROTOCOL,"Unknown policy protocol")
            require(msg.get("joint") in (None,r4.JOINT),"Unknown refinement")
            require(msg.get("cbob") in (None,r4.CBOB),"Unknown margin weights")
            require(msg.get("boundary") in (None,r4.BOUNDARY),"Unknown R8 weights")
            require(msg.get("r9") is None or (msg["r9"]==r4.R9 and msg.get("boundary")==r4.BOUNDARY),
                    "Unknown R9 objective or missing weights")
            r4.enable(p,joint=msg.get("joint") is not None,cbob=msg.get("cbob") is not None,
                      boundary=msg.get("boundary") is not None,r9=msg.get("r9") is not None)
        if p.case=="B":
            from . import hardware
            hardware.enable_motor_screen(p)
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
