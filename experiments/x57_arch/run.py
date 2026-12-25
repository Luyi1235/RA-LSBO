"""X-57 architecture study. PyCharm default is a four-flight Case B voltage recheck."""
import os
import sys
from pathlib import Path
ENTRY=Path(__file__).resolve()
sys.path.insert(0,str(ENTRY.parents[2]))
from experiments.x57_case_b_formal import run as core
from experiments.x57_arch import current_feedback, physics, analysis, recheck, allocation, cost, nacelle, current, hardware, survey, validation, atlas, exposure, refinement, liftmap, area_trade, r3_panel, r3_start
from experiments.x57_arch.domain import Problem, LAYOUTS, ASSUMPTIONS, expected, roster, TC, R2, R3, paired_roster, stations
from experiments.x57_arch import r4, integration, r5_panel
from experiments.x57_arch.policies import METHOD, ARMS, EXTERNAL, CRUISE_COMMON, validate, record, serve
from experiments.x57_case_b_formal.results import table
from experiments.x57_case_b_formal.model import SEEDS, INITIAL, NODES, END, require
from experiments.x57_case_b_formal.service import service
from ra_lsbo.x57_cold_worker import sha256
from ra_lsbo.budget import digest
from contextlib import ExitStack
from functools import partial
from threading import Event
import traceback
from time import monotonic
from experiments.x57_case_b_formal.model import EXTERNAL as GP_METHODS
import argparse
import gzip
import json
import uuid

base=core.base
if "X57_R9_PHYSICAL" in os.environ:
    base.PHYSICAL=Path(os.environ["X57_R9_PHYSICAL"]).resolve()
MAX_WORKERS=12  # Concurrent jobs. Each worker keeps its numerical libraries single-threaded.
if __name__=="__main__" and sys.argv[1:2]==["--worker"]:
    def setup(request,audit):
        physics.install(request,audit)
        if "case_b_installation" in request:
            from problems.x57 import component_scaling
            nacelle.install_wetted(component_scaling, request["point"]["discrete"]["lift_count"],
                                   exposure.FRACTION, verify_loft=True, include_main=True)
            current.install(audit)
            return
        if request.get("allocation_probe"):
            allocation.install()
        if request.get("atlas_probe", {}).get("area_trade"):
            area_trade.install(request, audit)
            return
        if request.get("atlas_probe", {}).get("liftmap"):
            liftmap.install(request, audit)
            return
        if request.get("atlas_probe", {}).get("refinement"):
            refinement.install(request, audit)
            return
        if request.get("current_probe"):
            current.install(audit)
        elif request.get("survey_probe"):
            survey.install()
        if "nacelle_probe" in request:
            nacelle.install(request)
        if "aux_exposed_fraction" in request.get("atlas_probe",{}):
            exposure.install(request)
    base.worker(Path(sys.argv[2]),install=setup)
    raise SystemExit(0)
if __name__=="__main__" and sys.argv[1:2]==["--service"]:
    serve()
    raise SystemExit(0)


def probes(p):
    """Common geometry at three area levels plus a fourth, matched winglet-on configuration."""
    points=[]
    r2=p.revision in (R2,R3)
    areas=(10.75,11.5,12.25) if r2 else (12.0,10.25,14.0,12.0)
    if p.revision==R3:
        areas=(10.75,11.,11.5)
    for j,area in enumerate(areas):
        for k,family in enumerate((*LAYOUTS,LAYOUTS[2]) if r2 else LAYOUTS):
            d=dict(prop_layout=family,propeller_count=6,lift_count=8,
                   wing_airfoil="NACA_65_215",
                   has_winglet="yes" if j==3 else "no")
            c=dict(wing_area=area,aspect_ratio=10.,quarter_chord_sweep=1.8,prop_span_spacing=.75,
                   root_twist=3.,tip_twist=-1.,dihedral=2.,lift_diameter=.52,lift_spread=.97)
            if r2:
                # Three matched wings. The two DUALs differ only in total thrust.
                c.update(payload_kg=55.,lift_total_N=420. if k==2 else 630.)
                d["lift_count"]=8 if j==1 else 4
            if p.revision==R3:
                # Test compact wings, the small-diameter main and both 2/6-main competitors.
                c.update(payload_kg=61.5 if j==0 else 82.,aspect_ratio=9.2 if j==0 else 9.5,tip_prop_diameter=1.44,
                         tip_prop_rpm=2850.,prop_diameter_ratio=1.44/1.72)
                d.update(propeller_count=(2,6,2)[j],lift_count=(8,4,4)[j])
            point=p.space.canonical(p.candidate_class(c,d)).to_dict()
            require(max(p.precheck(point).values())<=0,"Probe does not fit")
            points.append(point)
    return points


def matched_diagnostics(rows):
    """All outcomes retained. A missing feasible competitor is not a win."""
    blocks=[]
    for start in range(0,12,4):
        group=rows[start:start+4]
        require(tuple(r["candidate"]["discrete"]["prop_layout"] for r in group)==(*LAYOUTS,LAYOUTS[2])
                and len({r["payload_kg"] for r in group})==1
                and all(stations(r["candidate"])==stations(group[0]["candidate"]) for r in group),"Unmatched R3 block")
        scores=[r["kg_per_kWh"] if r["feedback"]["usable"] else None for r in group]
        dual=max((v for v in scores[2:] if v is not None),default=None)
        dep=scores[1]
        gap=None if dual is None or dep is None else 100.*(dual/dep-1.)
        blocks.append(dict(wing_area=group[0]["candidate"]["continuous"]["wing_area"],
            payload_kg=group[0]["payload_kg"],tip=scores[0],dep=dep,dual420=scores[2],
            dual630=scores[3],dual_minus_dep_pct=gap,within_3pct=gap is not None and gap>=-3.))
    return blocks


def plan_for(p,code,stage,workers):
    if (getattr(p,"cbob",False) or getattr(p,"boundary",False)) and not (
            stage=="external" and p.case=="B" and getattr(p,"r9",False)):
        require(stage=="ablation","Dynamic weights require the paired ablation")
    arms=ARMS if stage=="ablation" else EXTERNAL if stage=="external" else ()
    plan=dict(case=p.case,stage=stage,code=code,schema_id=p.schema_id,contract=p.contract_id,
              config=p.config,assumptions=ASSUMPTIONS,section_tc=TC,workers=workers,
              physical=str(p.base),variables=[v.__dict__ for v in p.space.variables],
              units="kg/kWh" if p.case=="B" else "Wh",direction="max" if p.case=="B" else "min",
              seeds=SEEDS,arms=arms,initial=INITIAL,total_budget=END,checkpoints=NODES,
              expected_calls=len(SEEDS)*((INITIAL if stage=="ablation" else 0)+len(arms)*(END-INITIAL)),
              lsbo={f.name:sha256(f) for f in sorted((p.base/"lsbo").glob("*.py"))})
    if p.case=="B" and stage in ("qualify","ablation","external",r3_panel.STAGE,r5_panel.STAGE):
        require(p.config["component_scaling"]["leading_edge_exposed_fraction"]==exposure.FRACTION
                and p.config["simplified_powered_lift"]["reference_alpha_deg"]==8.,
                "Unexpected Case B physics")
        plan["case_b_installation"]=hardware.CASE_B
        plan["low_speed"]=current_feedback.SPEC
        if p.revision in (R2,R3):
            from ra_lsbo.support_search import SEARCH
            plan.update(revision=p.revision, case_b_installation=hardware.installation_rule(p.revision),
                        low_speed=dict(current_feedback.SPEC,reuse_source=None),
                        search=SEARCH, roster_design="matched_thrust" if stage=="qualify" else "one_matched_triad_plus_five")
            hardware.enable_motor_screen(p)
            if p.revision==R3:
                from ra_lsbo.x57_energy_stop import CAP_WH
                from experiments.x57_arch.domain import R3_SPAN
                plan.update(cruise_subspace=CRUISE_COMMON,performance_prior="payload_over_observed_median_kWh",
                            dispatch_cap_Wh=p.dispatch_cap_Wh, battery_cap_Wh=CAP_WH, min_span_m=R3_SPAN,
                            roster_design="matched_reference_and_full_load" if stage=="qualify" else "matched_mid_high_independent")
    if stage=="ablation":
        plan["method_labels"]=dict(zip(ARMS,(METHOD,"A1","A2","A3")))
        plan["calls_by_checkpoint"]={str(n):len(SEEDS)*(INITIAL+len(arms)*(n-INITIAL)) for n in NODES}
    if stage in ("cost","nacelle"):
        points=cost.matrix(plan,p,probes(p)[5])
        plan.update(seeds=[0],initial=0,total_budget=12,expected_calls=12,checkpoints=[12],
                    rosters={"0":dict(points=points)},units="Wh",direction="diagnostic")
        plan[stage]=cost.SPEC if stage=="cost" else nacelle.SPEC
    elif stage == "area":
        area_trade.build(plan, p, core.HOME)
    elif stage == "liftmap":
        liftmap.build(plan, p, core.HOME)
    elif stage == "refinement":
        refinement.build(plan, p, core.HOME)
    elif stage in exposure.STAGES:
        exposure.build(plan,p,core.HOME)
    elif stage=="atlas":
        atlas.build(plan,p,probes(p)[3:6])
    elif stage=="validation":
        points=validation.matrix(plan,p,probes(p)[3:6])
        plan.update(seeds=[0],initial=0,total_budget=len(points),expected_calls=len(points),
                    checkpoints=[len(points)],rosters={"0":dict(points=points)},
                    validation=validation.SPEC,direction="diagnostic")
    elif stage=="survey":
        points=survey.matrix(plan,p,probes(p)[3:6])
        plan.update(seeds=[0],initial=0,total_budget=len(points),expected_calls=len(survey.FRESH),
                    checkpoints=[len(points)],rosters={"0":dict(points=points)},survey=survey.SPEC,
                    direction="diagnostic")
    elif stage in ("current","hardware"):
        points=(current.matrix(p,probes(p)[5]) if stage=="current"
                else hardware.matrix(plan,p,probes(p)[5]))
        plan.update(seeds=[0],initial=0,total_budget=12,expected_calls=12,checkpoints=[12],
                    rosters={"0":dict(points=points)},current=current.SPEC,units="Wh",direction="diagnostic")
        if stage=="hardware":
            plan["hardware"]=hardware.SPEC
    elif stage=="allocation":
        points=allocation.matrix(p,probes(p)[5])
        plan.update(seeds=[0],initial=0,total_budget=12,expected_calls=12,checkpoints=[12],
                    rosters={"0":dict(points=points)},allocation=allocation.SPEC)
    elif stage==r5_panel.STAGE:
        require(getattr(p,"r4",False),"Missing R5 protocol")
        points,slots=r5_panel.build(p,core.HOME)
        n=r5_panel.COUNT
        plan.update(seeds=[0],initial=0,total_budget=n,expected_calls=n,checkpoints=[n],
                    rosters={"0":dict(points=points)},roster_design="paired_dual_controls",
                    slots=slots,panel=r5_panel.SPEC,direction="diagnostic",protocol=r4.PROTOCOL,study=r4.SPEC)
        for unused in ("search","performance_prior","cruise_subspace"):
            plan.pop(unused)
    elif stage==r3_panel.STAGE:
        points,slots,screen=r3_panel.build(p,core.HOME)
        n=r3_panel.COUNT
        plan.update(seeds=[0],initial=0,total_budget=n,expected_calls=n,checkpoints=[n],
                    rosters={"0":dict(points=points)},roster_design="diameter_and_wing_controls",
                    slots=slots,load_screen=screen,panel=r3_panel.SPEC,direction="diagnostic")
        for unused in ("search","performance_prior","cruise_subspace"):
            plan.pop(unused)
    elif stage=="qualify":
        plan.update(seeds=[0],initial=0,total_budget=12,expected_calls=12,checkpoints=[12],
                    rosters={"0":dict(points=probes(p))})
    else:
        sample=paired_roster if p.revision in (R2,R3) else roster
        if p.revision==R3 and stage in ("ablation","external"):
            sample=r3_start.roster
            plan.update(shared_start=r3_start.SPEC,roster_design="matched_main_disks_plus_five")
            if getattr(p,"r4",False):
                sample=r4.roster
                if getattr(p,"boundary",False):
                    plan["boundary"]=r4.BOUNDARY
                if getattr(p,"cbob",False):
                    plan["cbob"]=r4.CBOB
                if getattr(p,"joint_improvement",False):
                    require(stage=="ablation","Joint refinement requires paired arms")
                    plan["joint"]=r4.JOINT
                if getattr(p,"r9",False):
                    plan["r9"]=r4.R9
                study=r4.study("r9" in plan)
                plan.update(protocol=r4.PROTOCOL,study=study,search=r4.SEARCH_RULE,
                            roster_design=r4.SPEC["roster"],performance_prior=study["performance_prior"],
                            cruise_subspace=r4.SPEC["cruise_subspace"],units="transport_utility",raw_units="kg/kWh")
        plan.update(rosters={str(s):dict(points=sample(p,s,i)) for i,s in enumerate(SEEDS)})
    for s,data in plan["rosters"].items():
        keys=[p.request(dict(candidate=c),code,int(s),"shared",i)["candidate_id"]
              for i,c in enumerate(data["points"],1)]
        if stage in ("atlas","refinement","liftmap","area",*exposure.STAGES):
            keys=[slot["physical_id"] for slot in plan["slots"]]
        if stage=="validation":
            keys=[(key,validation.variant(i)) for i,key in enumerate(keys,1)]
        if stage=="cost":
            keys=[(key,m,d) for key,(_,m,d) in zip(keys,cost.CELLS)]
        if stage=="nacelle":
            require(len(keys)==len(nacelle.CELLS),"Unexpected probe count")
            keys=[(key,name) for key,(_,name) in zip(keys,nacelle.CELLS)]
        if stage=="hardware":
            require(len(keys)==len(hardware.CELLS),"Hardware matrix size")
            keys=[(key,mode) for key,(_,mode) in zip(keys,hardware.CELLS)]
        require(len(keys)==len(set(keys)),"Repeated design in roster")
    return plan


def publish(folder,plan,files):
    git=base.git
    sums=folder/"SHA256SUMS.txt"
    sums.write_bytes("".join(f"{sha256(f)}  {f.name}\n" for f in files).encode())
    env=dict(os.environ,GIT_INDEX_FILE=str(folder/("index-"+uuid.uuid4().hex)))
    git("read-tree",plan["code"],env=env)
    for f in files+[sums]:
        require(f.stat().st_size<95*1024**2,"Split large result before uploading")
        blob=git("hash-object","-w","--stdin",data=f.read_bytes())
        git("update-index","--add","--cacheinfo","100644",blob,f"results/{folder.name}/{f.name}",env=env)
    tree=git("write-tree",env=env)
    receipt=folder/"commit.json"
    if not receipt.exists():
        sha=git("commit-tree",tree,"-p",plan["code"],"-m","Archive "+folder.name)
        base.write(receipt,dict(tree=tree,sha=sha))
    saved=base.read(receipt)
    require(saved["tree"]==tree,"Committed evidence differs")
    ref="refs/heads/results/"+folder.name
    remote=git("ls-remote","origin",ref)
    if not remote:
        git("push","origin",saved["sha"]+":"+ref)
    require(git("ls-remote","origin",ref).split()[0]==saved["sha"],"Archive ref mismatch")
    print("PUBLISHED",ref,saved["sha"],flush=True)


def request_for(p,plan,s,arm,i,pick):
    task=p.request(pick,plan["code"],s,arm,i)
    if "case_b_installation" in plan:
        rule=hardware.installation_rule(p.revision)
        require(plan["case_b_installation"]==rule and plan.get("revision")==p.revision,
                "Changed Case B installation")
        if plan["stage"]==r3_panel.STAGE:
            require(p.revision==R3 and s==0 and arm=="shared" and 1<=i<=r3_panel.COUNT
                    and task["point"]==plan["rosters"]["0"]["points"][i-1],"Unexpected panel task")
            task["r3_tail_diagnostic"]=True
        if plan["stage"]==r5_panel.STAGE:
            require(plan.get("protocol")==r4.PROTOCOL and plan["panel"]==r5_panel.SPEC
                    and s==0 and arm=="shared" and 1<=i<=r5_panel.COUNT and
                    task["point"]==plan["rosters"]["0"]["points"][i-1],"Unexpected paired request")
        if plan.get("protocol")==r4.PROTOCOL:
            require(r4.valid_study(plan) and ("r9" in plan)==getattr(p,"r9",False),"Invalid R5 contract")
            if "r9" in plan:
                require(task.get("dispatch_cap_Wh")==plan["dispatch_cap_Wh"],"R9 dispatch mismatch")
        task=hardware.case_b_task(task)
        return integration.attach(task) if plan.get("protocol")==r4.PROTOCOL else task
    if plan["stage"]=="allocation":
        task["allocation_probe"]=True
    elif plan["stage"] in ("atlas","refinement","liftmap","area",*exposure.STAGES):
        task=atlas.task_for(task,plan,i)
    elif plan["stage"]=="validation":
        task=validation.task_for(task,i)
    elif plan["stage"]=="survey":
        task=survey.task_for(task,i)
    elif plan["stage"]=="hardware":
        task=hardware.task_for(task,i)
    elif plan["stage"]=="current":
        task["current_probe"]=True
    elif plan["stage"]=="cost":
        task=cost.task_for(task,i)
    elif plan["stage"]=="nacelle":
        task=nacelle.task_for(task,i)
    return task


def checked_record(plan, task, pick, receipt, raw, folder):
    row=record(task,pick,receipt,raw,folder)
    if "case_b_installation" in plan:
        refinement.installation(row)
        spec=current_feedback.SPEC
        if plan.get("revision") in (R2,R3):
            spec=dict(spec,reuse_source=None)
        require(plan["low_speed"]==spec,"Changed Case B feedback")
        row=current_feedback.apply(row)
        require(not row.get("diagnostic_only") and row["score"]==row["kg_per_kWh"],
                "Case B feedback lost")
        if plan["stage"]==r5_panel.STAGE:
            require(plan["panel"]==r5_panel.SPEC and task["installed_drag"]==integration.SPEC
                    and plan["protocol"]==r4.PROTOCOL,"Missing drag treatment")
            row.update(diagnostic_only=True,score=None)
            row["feedback"]["optimization_loss"]=None
        elif plan.get("protocol")==r4.PROTOCOL:
            require(r4.valid_study(plan) and plan["stage"] in ("ablation","external")
                    and row["dispatch_cap_Wh"]==plan["dispatch_cap_Wh"],
                    "Wrong R5 scoring contract")
            row=r4.objective(row)
        if plan["stage"]==r3_panel.STAGE:
            require(task.get("r3_tail_diagnostic") is True,"Missing diagnostic marker")
            row.update(diagnostic_only=True,score=None)
            row["feedback"]["optimization_loss"]=None
    return row


def reuse_observation(root,p,plan,task,pick,folder):
    """Read-only replay of the same physical slot. Never import a policy or a label."""
    marker=folder/"reused.json"
    if plan.get("revision") in (R2,R3):
        require(not marker.exists(),"Previous-study replay forbidden")
        return None
    if not marker.exists() and ((folder/"request.json").exists() or (folder/"started.json").exists()
                                or (folder/"row.json").exists()):
        return None
    if "low_speed" not in plan or plan["stage"] not in ("qualify","ablation"):
        return None
    code=current_feedback.SOURCE
    source=root.parent/f"x57-arch-b-{plan['stage']}-{code[:10]}"/"tasks"/task["key"]
    names=("request","started","mass","response")
    if not all((source/(name+".json")).is_file() for name in names):
        require(not marker.exists(),"Missing source for replay "+str(source))
        return None
    old=base.read(source/"request.json")
    if old["point"]!=task["point"]:
        require(not marker.exists(),"Replayed candidate changed")
        return None
    # Only the coordinator feedback policy changed. Verify all physical inputs,
    # model dependencies, geometry, key and installation against the parent commit.
    expected_old=dict(task,code=code)
    if "case_b_installation" in task:
        expected_old["case_b_installation"]=dict(hardware.CASE_B,official="common",current="diagnostic_only")
    require(old==expected_old,"Unexpected source request "+str(source))
    start,audit,raw=[base.read(source/(name+".json")) for name in names[1:]]
    checksum=sha256(source/"response.json")
    require(start["request_hash"]==digest(old)==audit["request_hash"] and
            checksum==audit["response_sha256"],"Corrupt replay evidence")
    receipt=validate(old,raw,audit,p.required_constraints,expected(p.base,old)[old["design"]])
    receipt.update(start=start["start"],finish=audit["finish"],pid=start["pid"])
    if (source/"settled.json").exists():
        require(receipt==base.read(source/"settled.json"),"Changed native receipt")
    evidence=dict(code=code,key=task["key"],request_hash=digest(old),audit_hash=digest(audit),
                  response_sha256=checksum)
    row=checked_record(plan,task,pick,receipt,raw,source)
    row.update(replayed_from=evidence,response_sha256=checksum)
    core.pin(marker,evidence)
    return row


def verified(root,p,plan,s,arm,i):
    f=root/"tasks"/str(s)/arm/f"{i:03d}"
    pick=base.read(f/"selection.json")
    task=request_for(p,plan,s,arm,i,pick)
    if (f/"reused.json").exists():
        source_plan=dict(plan,stage="ablation") if plan["stage"]=="external" else plan
        row=reuse_observation(root,p,source_plan,task,pick,f)
        require(row==base.read(f/"row.json"),"Changed replay")
        if arm=="shared":
            require(plan["rosters"][str(s)]["points"][i-1]==row["candidate"],"Roster mismatch")
        return row
    require(base.read(f/"request.json")==task,"Unexpected request")
    audit,start,raw=[base.read(f/(name+".json")) for name in ("mass","started","response")]
    require(audit["response_sha256"]==sha256(f/"response.json") and start["request_hash"]==digest(task),
            "Unverified task identity")
    r=validate(task,raw,audit,p.required_constraints,expected(p.base,task)[task["design"]],
               isolate=plan.get("protocol")==r4.PROTOCOL or bool(plan.get("server_r9")))
    r.update(start=start["start"],finish=audit["finish"],pid=start["pid"])
    row=checked_record(plan,task,pick,r,raw,f)
    row["response_sha256"]=audit["response_sha256"]
    require(row==base.read(f/"row.json") and r==base.read(f/"settled.json"),"Changed row")
    if arm=="shared":
        require(plan["rosters"][str(s)]["points"][i-1]==row["candidate"],"Roster mismatch")
    return row


class Campaign(core.Campaign):
    def __init__(self,out,plan,p,exe,upload):
        super().__init__(out,plan,p,upload=upload)
        self.exe=exe
        self.total=plan["expected_calls"]
        self.stage=plan["stage"]
        self.comparison=out.parent/out.name.replace("-external-","-ablation-")
        self.arms=tuple(plan["arms"])
        self.local={}
        self.histories={}
        self.isolate=plan.get("protocol")==r4.PROTOCOL
        self.blocked={}

    def mark_blocked(self,seed,arm,error):
        key=f"{seed}/{arm}"
        with self.guard:
            if key in self.blocked:
                return
            self.blocked[key]=dict(error=type(error).__name__,message=str(error),
                                   traceback=traceback.format_exc())
            base.write(self.out/"isolated.json",self.blocked)
            print("ISOLATED",key,error,flush=True)

    def independent(self,seed,arm,fn,*args):
        # Keep KeyboardInterrupt and SystemExit at campaign scope. Never invent
        # an observation for a lost worker, an ambiguous receipt or an optimizer error.
        if not self.isolate:
            return fn(*args)
        if f"{seed}/{arm}" in self.blocked or f"{seed}/shared" in self.blocked:
            return
        try:
            return fn(*args)
        except Exception as error:
            self.mark_blocked(seed,arm,error)

    def read_start(self,s):
        self.initial[s]=[verified(self.comparison,self.p,self.plan,s,"shared",i) for i in range(1,9)]

    def read_paid(self,root,s,arm,n):
        return [verified(root,self.p,self.plan,s,arm,i) for i in range(9,n+1)]

    def partial_checkpoint(self,n):
        base.write(self.out/f"incomplete-n{n}.json",
                   dict(code=self.plan["code"],checkpoint=n,complete=False,
                        blocked=sorted(self.blocked),row_files=sorted(self.done)))
        print("INCOMPLETE",n,sorted(self.blocked),"No paired result published.",flush=True)

    def progress(self):
        with self.guard:
            n=len(self.done)
            elapsed=monotonic()-self.start
            eta=(self.total-n)*elapsed/(n-self.before)/3600 if n>self.before else None
            base.write(self.out/"progress.json",dict(settled=n,expected=self.total,active=sorted(self.active),
                                                     isolated=sorted(self.blocked),
                                                     elapsed_s=elapsed,eta_h=eta))
            print(f"{n}/{self.total} ({100*n/self.total:.1f}%) | active {len(self.active)}/{self.plan['workers']} "
                  f"| ETA {round(eta,2) if eta is not None else '-'} h | {', '.join(sorted(self.active))}",flush=True)

    def evaluate(self,s,arm,i,pick):
        require(not self.stop.is_set(),"Paused")
        task=request_for(self.p,self.plan,s,arm,i,pick)
        parent=self.tasks/str(s)/arm
        folder=parent/task["task"]
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/"selection.json"
        if path.exists():
            saved=base.read(path)
            require(saved["candidate"]==pick["candidate"] and saved["phase"]==pick["phase"],
                    "Resume proposal mismatch "+task["key"])
            pick=saved
        else:
            if self.isolate:
                require(not any((folder/f).exists() for f in ("started.json","row.json","response.json")),
                        "Missing original selection "+task["key"])
            base.write(path,pick)
        if self.isolate and (folder/"row.json").exists():
            return verified(self.out,self.p,self.plan,s,arm,i)
        if self.isolate and not (folder/"started.json").exists():
            require(not any((folder/f).exists() for f in ("response.json","mass.json","settled.json")),
                    "Missing worker claim "+task["key"])
        row=reuse_observation(self.out,self.p,self.plan,task,pick,folder)
        if row is None:
            # The legacy dispatcher sets its supplied event on any exception.
            # A per-call event keeps such a failure local to the affected history.
            receipt=base.evaluate(parent,task,self.p.required_constraints,expected(self.p.base,task),
                                  Event() if self.isolate else self.stop,entry=ENTRY,
                                  validator=partial(validate,isolate=True) if self.isolate else validate,
                                  **getattr(self, "supervisor_options", {}))
            row=checked_record(self.plan,task,pick,receipt,base.read(folder/"response.json"),folder)
            row["response_sha256"]=sha256(folder/"response.json")
        core.pin(folder/"row.json",row)
        with self.guard:
            self.done.add(task["key"])
            print(len(self.done),"/",self.total,task["key"],row["candidate"]["discrete"]["prop_layout"],
                  "replayed" if "replayed_from" in row else "new",row["feedback"]["outcome"],
                  "stored Wh",row["feedback"]["objective_Wh"],"kg/kWh",row["kg_per_kWh"],flush=True)
        return row

    def init_point(self,s,i):
        point=self.plan["rosters"][str(s)]["points"][i-1]
        return self.evaluate(s,"shared",i,dict(candidate=point,proposal={},phase="initial"))

    def save(self,n,report,rows,files):
        folder=self.out/(self.out.name+"-n"+str(n))
        folder.mkdir(exist_ok=True)
        events=sorted((r[k],d) for r in rows for k,d in (("started_at_utc",1),("finished_at_utc",-1)))
        peak=active=0
        for _,step in events:
            active+=step
            peak=max(peak,active)
        require(0<peak<=self.plan["workers"] and active==0 and len({r["call_id"] for r in rows})==len(rows),
                "Accounting mismatch")
        report.update(code=self.plan["code"],new_calls=len(rows),peak=peak,case=self.p.case,stage=self.stage)
        if self.plan.get("protocol")==r4.PROTOCOL:
            report.update(protocol=r4.PROTOCOL,study=self.plan["study"],raw_unit="kg/kWh")
            if "r9" in self.plan:
                report["r9"]=self.plan["r9"]
            if "boundary" in self.plan:
                report["boundary"]=self.plan["boundary"]
            if "cbob" in self.plan:
                report["cbob"]=self.plan["cbob"]
            if "joint" in self.plan:
                report["joint"]=self.plan["joint"]
            rejected=[r for r in rows if "power_chain_failure" in r]
            report["invalid_propulsion_power"]=len(rejected)
            files["power_rejections.json"]=json.dumps(
                [dict(call_id=r["call_id"],candidate_id=r["candidate_id"],
                      response_sha256=r["response_sha256"],violations=r["power_chain_failure"])
                 for r in rejected],sort_keys=True,indent=2,allow_nan=False)
            if self.stage!=r5_panel.STAGE:
                files["reward_sensitivity.csv"]=r4.sensitivity(rows)
                files["raw_discovery.csv"]=analysis.discovery(r4.raw_view(rows))
        if self.plan.get("revision") in (R2,R3):
            report.update(revision=self.p.revision)
            if self.stage not in (r3_panel.STAGE,r5_panel.STAGE):
                files["discovery.csv"]=analysis.discovery(rows)
                files["search.csv"]=analysis.search_steps(rows)
                if self.plan.get("protocol")==r4.PROTOCOL:
                    for entry,row in zip(files["search.csv"],rows):
                        entry.update(r4.decision_fields(row["proposal"],joint="joint" in self.plan,
                                                        cbob="cbob" in self.plan,
                                                        boundary="boundary" in self.plan,r9="r9" in self.plan),
                                     raw_kg_per_kWh=row["kg_per_kWh"],
                                     credit=row["reward"]["fraction"])
                        entry["partial"]=entry["verified_prefixes"]
        if "low_speed" in self.plan:
            replayed=sum("replayed_from" in r for r in rows)
            report.update(evaluations=len(rows),replayed_calls=replayed,new_calls=len(rows)-replayed,
                          low_speed=self.plan["low_speed"])
            files["low_speed.csv"]=[dict(call_id=r["call_id"],replayed="replayed_from" in r,
                selected=r.get("low_speed",{}).get("selected","common" if r["feedback"]["completion"] else "incomplete"),
                reason=r.get("low_speed",{}).get("reason"),common_g=r.get("low_speed",{}).get("common_g"),
                official_g=r["feedback"]["constraints"]["stall_speed"],usable=r["feedback"]["usable"],
                quarantined=r["feedback"].get("stall_quarantine")) for r in rows]
        for k,v in (("plan",self.plan),("report",report)):
            core.pin(folder/(k+".json"),v)
        with gzip.GzipFile(filename=str(folder/"calls.jsonl.gz"),mode="wb",mtime=0) as out:
            for row in rows:
                out.write((json.dumps(row,sort_keys=True,allow_nan=False)+"\n").encode())
        paths=[folder/f for f in ("plan.json","report.json","calls.jsonl.gz")]
        for name,content in files.items():
            f=folder/name
            if isinstance(content,str):
                f.write_bytes(content.encode())
            elif content:
                table(f,content)
            else:
                f.write_bytes(b"")
            paths.append(f)
        print("VERIFIED_X57_ARCH",self.stage,n,len(rows),flush=True)
        if self.upload:
            self.pending[n]=(folder,paths)
            self.flush_uploads()

    def flush_uploads(self):
        for n,(folder,files) in list(self.pending.items()):
            try:
                publish(folder,self.plan,files)
            except (OSError,base.subprocess.SubprocessError,IndexError) as exc:
                print("UPLOAD PENDING",n,exc,flush=True)
            else:
                del self.pending[n]

    def qualify(self):
        prior=self.plan.get("prior")
        idx=prior["reexecute"] if prior else list(range(1,13))
        if prior:
            require(tuple(idx)==recheck.REDO and len(self.source_rows)==12,"Missing P0 source")
        self.jobs([(f"probe/{i}",self.init_point,(0,i)) for i in idx])
        fresh={i:verified(self.out,self.p,self.plan,0,"shared",i) for i in idx}
        rows=[fresh[i] if i in fresh else self.source_rows[i-1] for i in range(1,13)]
        info=[]
        for r in rows:
            d=r["candidate"]["discrete"]
            f=r["feedback"]
            info.append(dict(i=r["evaluation"],source="replay" if "replayed_from" in r else "new" if r["evaluation"] in fresh else "P0",layout=d["prop_layout"],winglet=d["has_winglet"],
                             wing_area=r["candidate"]["continuous"]["wing_area"],outcome=f["outcome"],
                             usable=f["usable"],kg_per_kWh=r["kg_per_kWh"],
                             stored_Wh=f["objective_Wh"],stall_g=f["constraints"]["stall_speed"],
                             mass_kg=r["mass"]["mission_kg"],payload_kg=r["payload_kg"],
                             delta_prop_kg=r["mass"]["propulsion_delta_kg"],
                             active_segments=sum(q["command"]>0 for q in r["hardware"]["phases"])))
        # Test hardware observability, never the ranking or the sign of any algorithm comparison.
        gate={k:any(r["feedback"]["completion"] and not r["feedback"].get("stall_quarantine")
                    for r in rows if r["candidate"]["discrete"]["prop_layout"]==k) for k in LAYOUTS}
        if self.p.revision in (R2,R3):
            profiles=analysis.thrust_pairs(rows)
            gate["paired_current"]=any(x["both_resolved"] for x in profiles)
        else:
            profiles=analysis.area_profiles(info,self.p.case)
        comparison={}
        files={}
        if self.p.revision==R3:
            blocks=matched_diagnostics(rows)
            comparison["matched_performance"]=blocks
            files["matched_performance.csv"]=blocks
            print("R3 paired feasible values",blocks,flush=True)
        self.save(12,dict(complete_by_layout=gate,qualified=all(gate.values()),probes=info,
                          area_slices=profiles,reused_calls=len(rows)-len(fresh),prior=prior,**comparison),
                  list(fresh.values()),{**files,"probes.csv":info,("thrust_pairs.csv" if self.p.revision else "area_slices.csv"):profiles,
                                        **recheck.diagnostics(rows)})
        print("Completed and resolved by family",gate,flush=True)
        require(all(gate.values()),"See report. At least one architecture needs physical review before optimization.")

    def trajectory(self,seed,arm,end):
        key=(seed,arm)
        history=self.histories.setdefault(key,list(self.initial[seed]))
        if key not in self.live:
            # Start optimizers only as their trajectories enter the bounded job pool.
            msg=dict(self.options(seed,arm),initial=self.initial[seed])
            exe=self.exe if arm in GP_METHODS else sys.executable
            child=ExitStack()
            with self.guard:
                if self.isolate:
                    self.stack.callback(self.close_service,seed,arm,child)
                else:
                    self.stack.enter_context(child)
            self.live[key]=child.enter_context(service(ENTRY,exe,self.out/f"{seed}-{arm}.log",msg))
        step=self.live[key]
        for i in range(len(history)+1,end+1):
            require(not self.stop.is_set(),"Campaign paused")
            pick=step(seed,history[-1] if i>INITIAL+1 else None)
            row=self.evaluate(seed,arm,i,pick)
            history.append(row)
        if end==END:
            step(seed,history[-1],False)

    def close_service(self,seed,arm,child):
        try:
            child.close()
        except Exception as error:
            self.mark_blocked(seed,arm,error)

    def options(self,s,a):
        return dict(arm=a,seed=s,schema_id=self.p.schema_id,case=self.p.case,physical=str(self.p.base),
                    revision=self.p.revision,protocol=self.plan.get("protocol"),joint=self.plan.get("joint"),
                    cbob=self.plan.get("cbob"),boundary=self.plan.get("boundary"),r9=self.plan.get("r9"))

    def check(self,a):
        s=SEEDS[0]
        msg=dict(self.options(s,a),probe=self.plan["rosters"][str(s)]["points"])
        with service(ENTRY,self.exe if a in GP_METHODS else sys.executable,self.out/f"check-{a}.log",msg) as run:
            core.pin(self.out/("check-"+a+".json"),run())

    def preview(self,seed,arm):
        # A throwaway process, no tell, no fabricated outcome and no worker dispatch.
        initial=self.initial[seed]
        msg=dict(self.options(seed,arm),initial=initial)
        with service(ENTRY,sys.executable,self.out/f"preview-{seed}-{arm}.log",msg) as step:
            pick=step(seed,None)
        task=request_for(self.p,self.plan,seed,arm,INITIAL+1,pick)
        require(task["candidate_id"] not in {r["candidate_id"] for r in initial},"Repeated first proposal")
        q=pick["proposal"]
        fit=q.get("engineering_energy_fit") or {}
        pred=q.get("prediction") or {}
        x=task["point"]
        entry=dict(seed=seed,arm=arm,candidate_id=task["candidate_id"],layout=x["discrete"]["prop_layout"],
                   payload_kg=task["payload_kg"],area=x["continuous"]["wing_area"],
                   mode=(q.get("support_search") or {}).get("mode"),risk_stage=q.get("risk_stage"),
                   energy_mode=fit.get("mode"),partial=fit.get("n_prefix",fit.get("partial_cruise")),
                   intervals=(fit.get("remaining") or {}).get("n_interval"),
                   p_energy=pred.get("p_usable_energy"),p_complete=pred.get("p_complete"))
        if self.plan.get("protocol")==r4.PROTOCOL:
            entry.update(r4.decision_fields(q,joint="joint" in self.plan,cbob="cbob" in self.plan,
                                            boundary="boundary" in self.plan,r9="r9" in self.plan))
        with self.guard:
            self.previews[seed,arm]=entry

    def export_start(self):
        self.previews={}
        self.jobs([(f"preview/{s}/{a}",self.independent,(s,a,self.preview,s,a)) for s in SEEDS for a in self.arms])
        if self.blocked:
            self.partial_checkpoint(INITIAL)
            return
        previews=[self.previews[s,a] for s in SEEDS for a in self.arms]
        rows=[r for s in SEEDS for r in self.initial[s]]
        audit=r3_start.evidence(self.p,self.plan,core.HOME)
        report=r3_start.inspect_start(self.plan,rows,previews,audit)
        self.save(INITIAL,report,rows,{"initial.csv":report["profile"],"preview.csv":previews,
                  "panel_grids.csv":audit["grids"],**recheck.diagnostics(rows)})
        print("VERIFIED_SHARED_ONLY",len(rows),"worker calls,",len(previews),"unflown previews",flush=True)

    def export(self,n):
        rows=[]
        stats=[]
        raw_stats=[]
        adjusted=self.plan.get("protocol")==r4.PROTOCOL
        dist=[]
        branches=[]
        traces=[]
        files={}
        for s in SEEDS:
            self.independent(s,"shared",self.read_start,s)
            if self.blocked:
                return self.partial_checkpoint(n)
            shared=self.initial[s]
            if self.stage=="ablation":
                rows+=shared
            for a in (self.arms if self.stage=="ablation" else (METHOD,*self.arms)):
                owner=self.comparison if a==METHOD else self.out
                paid=self.independent(s,a,self.read_paid,owner,s,a,n)
                if self.blocked:
                    return self.partial_checkpoint(n)
                if a in self.arms:
                    rows+=paid
                history=shared+paid
                require(len({r["candidate_id"] for r in history})==n,"Duplicate design in trajectory")
                for k in NODES:
                    if k<=n:
                        report,fields=analysis.summary(self.p,history[:k],s,a)
                        stats.append(report)
                        if adjusted:
                            raw_stats.append(analysis.summary(self.p,r4.raw_view(history[:k]),s,a)[0])
                        dist.extend(fields)
                branches.extend(analysis.branch_summary(self.p,history))
                for j,r in enumerate(history):
                    top=analysis.best(history[:j+1])
                    traces.append(dict(seed=s,arm=a,evaluation=j+1,layout=r["candidate"]["discrete"]["prop_layout"],
                                       outcome=r["feedback"]["outcome"],best=abs(top["score"]) if top else None,
                                       value=abs(r["score"]) if r["score"] is not None else None))
                if a==METHOD:
                    left=analysis.best(shared)
                    right=analysis.best(history)
                    files[f"seed-{s}.svg"]=analysis.drawing(self.p,[
                        (("Initial best feasible",left["candidate"]) if left else
                         ("Reference geometry (not evaluated)",self.p.space.default().to_dict())),
                        (f"{METHOD} best feasible at {n}",right and right["candidate"])])
        require(len(rows)==len(SEEDS)*((8 if self.stage=="ablation" else 0)+len(self.arms)*(n-8)),
                "Wrong worker count")
        paired=analysis.pairs(stats,self.p.case)
        files.update({"checkpoints.csv":stats,"paired.csv":paired,"boundary.csv":dist,
                      "branches.csv":branches,"trajectories.csv":traces})
        if adjusted:
            files["raw_checkpoints.csv"]=raw_stats
            files["raw_paired.csv"]=analysis.pairs(raw_stats,self.p.case)
        if self.stage=="ablation" and "shared_start" in self.plan:
            # The pre-existing reference and speed field names describe physical efficiency.
            timing=r3_start.speed(r4.raw_view(rows) if adjusted else rows,n)
            files["speed.json"]=json.dumps(timing,allow_nan=False,indent=2,sort_keys=True)
        self.save(n,dict(checkpoint=n,summary=stats,paired=paired,
                         ra_lsbo_source=self.comparison.name,unit=self.plan["units"]),rows,files)

    def run(self,stop):
        if stop==INITIAL:
            require(self.stage=="ablation" and self.plan.get("shared_start")==r3_start.SPEC
                    and all("/shared/" in key for key in self.done),"Not a fresh R3 shared start")
            r3_start.evidence(self.p,self.plan,core.HOME)
        if self.stage not in (r3_panel.STAGE,r5_panel.STAGE,"qualify","allocation","cost","nacelle","current","hardware","survey","validation","atlas","refinement","liftmap","area",*exposure.STAGES):
            target=len(SEEDS)*((INITIAL if self.stage=="ablation" else 0)+len(self.arms)*(stop-INITIAL))
            self.total=max(target,self.before)
            print("Stage target",target,"through",stop,"of",END,flush=True)
        from experiments.x57_five_method_paper.durable import locked
        for claim in self.tasks.glob("*/*/*/started.json"):
            if self.isolate:
                # Reading this slot is scoped to its owner. The dispatcher
                # never launches a worker for a pre-existing started.json.
                continue
            with locked(claim.parent/"worker.lock"):
                require(all((claim.parent/n).exists() for n in ("mass.json","response.json")),
                        "Inspect interrupted worker, do not redispatch "+str(claim))
        if self.stage==r5_panel.STAGE:
            n=r5_panel.COUNT
            self.jobs([(f"panel/{i}",self.independent,(0,str(i),self.init_point,0,i)) for i in range(1,n+1)])
            if not self.blocked:
                rows=[verified(self.out,self.p,self.plan,0,"shared",i) for i in range(1,n+1)]
                report,files=r5_panel.summarize(self.plan,rows,core.HOME)
                self.save(n,report,rows,files)
                print("VERIFIED_R5_PANEL_ONLY",report["checks"],flush=True)
        elif self.stage==r3_panel.STAGE:
            n=r3_panel.COUNT
            prior=r3_panel.archive("r3",core.HOME)
            self.jobs([(f"panel/{i}",self.init_point,(0,i)) for i in range(1,n+1)])
            rows=[verified(self.out,self.p,self.plan,0,"shared",i) for i in range(1,n+1)]
            report,files=r3_panel.summarize(self.plan,rows,prior)
            self.save(n,report,rows,{**files,**recheck.diagnostics(rows)})
            print("VERIFIED_R3_PANEL_ONLY",report["full"],"complete",report["usable"],"usable",flush=True)
        elif self.stage=="nacelle":
            require(len(self.source_rows)==2 and all(set(v)==set(cost.ANCHORS) for v in self.source_rows),
                    "Missing nacelle controls")
            self.jobs([(f"nacelle/{i}",self.init_point,(0,i)) for i in range(1,13)])
            rows=[verified(self.out,self.p,self.plan,0,"shared",i) for i in range(1,13)]
            report,files=nacelle.summarize(self.source_rows,rows)
            self.save(12,report,rows,{**files,**recheck.diagnostics(rows)})
            print("P0.4 completed",report["completed"],"of 12. Reference unknown / mismatch",
                  report["reference_unknown"],report["reference_mismatch"],flush=True)
        elif self.stage=="cost":
            require(set(self.source_rows)==set(cost.ANCHORS),"Missing paired controls")
            self.jobs([(f"cost/{i}",self.init_point,(0,i)) for i in range(1,13)])
            rows=[verified(self.out,self.p,self.plan,0,"shared",i) for i in range(1,13)]
            report,files=cost.summarize(self.source_rows,rows)
            self.save(12,report,rows,{**files,**recheck.diagnostics(rows)})
            print("Complete mass/drag blocks:",report["complete_blocks"],"/ 4",flush=True)
        elif self.stage == "area":
            area_trade.launch(self, verified)
        elif self.stage == "liftmap":
            liftmap.launch(self, verified)
        elif self.stage == "refinement":
            n=refinement.COUNT
            self.jobs([(f"refinement/{i}",self.init_point,(0,i)) for i in range(1,n+1)])
            rows=[verified(self.out,self.p,self.plan,0,"shared",i) for i in range(1,n+1)]
            report,files=refinement.summarize(self.plan,self.p,self.source_rows,rows)
            self.save(n,report,rows,{**files,**recheck.diagnostics(rows)})
            print("P0.13",report,flush=True)
            require(not report["errors"],"Review refinement errors before interpreting results")
        elif self.stage in exposure.STAGES:
            n=exposure.count(self.stage)
            self.jobs([(f"{self.stage}/{i}",self.init_point,(0,i)) for i in range(1,n+1)])
            rows=[verified(self.out,self.p,self.plan,0,"shared",i) for i in range(1,n+1)]
            report,files=exposure.summarize(self.plan,self.p,self.source_rows,rows)
            self.save(n,report,rows,{**files,**recheck.diagnostics(rows)})
            print(exposure.STAGES[self.stage],report["dual_before"],report["dual_after"],flush=True)
            require(not report["errors"],"Inspect exposure diagnostics")
        elif self.stage=="atlas":
            atlas.launch(self,verified,core.pin)
        elif self.stage=="validation":
            n=len(validation.SLOTS)
            validation.check_lock(self.plan)
            self.jobs([(f"validation/{i}",self.init_point,(0,i)) for i in range(1,n+1)])
            rows=[verified(self.out,self.p,self.plan,0,"shared",i) for i in range(1,n+1)]
            report,files=validation.summarize(self.plan,self.p,rows)
            self.save(n,report,rows,{**files,**recheck.diagnostics(rows)})
            print("P0.8 validation",report["families"],report["gate_results"],flush=True)
            require(not report["errors"],"Inspect validation diagnostics")
        elif self.stage=="survey":
            require(set(self.source_rows)==set(survey.REUSE),"Missing P0.6 controls")
            self.jobs([(f"survey/{i}",self.init_point,(0,i)) for i in survey.FRESH])
            rows=[verified(self.out,self.p,self.plan,0,"shared",i) for i in survey.FRESH]
            report,files=survey.summarize(self.plan,self.p,self.source_rows,rows)
            self.save(len(survey.SLOTS),report,rows,{**files,**recheck.diagnostics(rows)})
            print("P0.7 layout screens",report["families"],flush=True)
            require(not report["errors"],"Inspect survey diagnostics")
        elif self.stage=="hardware":
            require(set(self.source_rows)==set(hardware.ANCHORS),"Missing P0.5 controls")
            self.jobs([(f"hardware/{i}",self.init_point,(0,i)) for i in range(1,13)])
            rows=[verified(self.out,self.p,self.plan,0,"shared",i) for i in range(1,13)]
            report,files=hardware.summarize(self.source_rows,rows)
            self.save(12,report,rows,{**files,**recheck.diagnostics(rows)})
            print("P0.6 completed",report["completed"],"of 12. Status",report["statuses"],flush=True)
            require(not report["errors"],"Current diagnostic needs review")
        elif self.stage=="current":
            self.jobs([(f"current/{i}",self.init_point,(0,i)) for i in range(1,13)])
            rows=[verified(self.out,self.p,self.plan,0,"shared",i) for i in range(1,13)]
            report,files=current.summarize(rows)
            self.save(12,report,rows,{**files,**recheck.diagnostics(rows)})
            print("P0.5 diagnostic status",report["statuses"],flush=True)
            require(not report["errors"],"Current diagnostic needs review")
        elif self.stage=="allocation":
            self.jobs([(f"allocation/{i}",self.init_point,(0,i)) for i in range(1,13)])
            rows=[verified(self.out,self.p,self.plan,0,"shared",i) for i in range(1,13)]
            report,files=allocation.summarize(rows)
            self.save(12,report,rows,{**files,**recheck.diagnostics(rows)})
            print("P0.1 anchor reproduced:",report["anchor_reproduced"],
                  "shadow errors:",report["errors"],flush=True)
            require(report["anchor_reproduced"] and not report["errors"],"Diagnostic needs review")
        elif self.stage=="qualify":
            self.qualify()
        else:
            self.jobs([(f"smoke/{a}",self.check,(a,)) for a in self.arms])
            if self.stage=="ablation":
                self.jobs([(f"{s}/shared/{i}",self.independent,(s,"shared",self.init_point,s,i))
                           for i in range(1,9) for s in SEEDS])
            for s in SEEDS:
                self.independent(s,"shared",self.read_start,s)
            if stop==INITIAL:
                self.export_start()
            with ExitStack() as stack:
                self.stack=stack
                for n in NODES:
                    if n>stop:
                        break
                    if not all(f"{s}/{a}/{i:03d}" in self.done for s in SEEDS for a in self.arms for i in range(9,n+1)):
                        self.jobs([(f"{s}/{a}",self.independent,(s,a,self.trajectory,s,a,n))
                                   for a in self.arms for s in SEEDS])
                    if self.blocked:
                        self.partial_checkpoint(n)
                    else:
                        self.export(n)
        if self.pending:
            self.flush_uploads()
        require(not self.pending,"Unpublished results. Run the same command to retry.")
        if self.isolate:
            base.write(self.out/"isolated.json",self.blocked)
            require(not self.blocked,"Healthy work completed. Review isolated.json before resuming incomplete tracks.")


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=range(1,MAX_WORKERS+1),default=MAX_WORKERS,
                        help="Maximum concurrent jobs (default: %(default)s)")
    parser.add_argument("--case",choices=("A","B"),default="B")
    parser.add_argument("--stage",choices=(r3_panel.STAGE,r5_panel.STAGE,"qualify","allocation","cost","nacelle","current","hardware","survey","validation","atlas","refinement","liftmap","area",*exposure.STAGES,"ablation","external"),default="qualify")
    parser.add_argument("--until",type=int,choices=NODES,default=64)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--shared-only",action="store_true",
                        help="Case B ablation: evaluate the shared starts and preview only")
    parser.add_argument("--legacy-r3",action="store_true",help="Legacy R3 ablations only, in an isolated study")
    acquisition=parser.add_mutually_exclusive_group()
    acquisition.add_argument("--r9",action="store_true",help="R9 regularised objective and bounded improvement")
    acquisition.add_argument("--boundary",action="store_true",help="R8 grouped boundary weighting")
    acquisition.add_argument("--cbob",action="store_true",help="R7 dynamic weights on fitted engineering margins")
    acquisition.add_argument("--r6-acquisition",action="store_true",dest="joint_improvement",
                        help="R6 cold novelty and joint improvement with R5 physics")
    parser.add_argument("--no-push",action="store_true")
    parser.add_argument("--external-python",type=Path,default=core.EXE)
    return parser.parse_args(argv)


def main():
    args=parse_args()
    if args.shared_only:
        require(args.case=="B" and args.stage=="ablation","--shared-only needs Case B ablation")
    from experiments.x57_five_method_paper.durable import locked
    code=base.git("rev-parse","HEAD")
    require(not base.git("status","--porcelain","--untracked-files=no"),"Tracked changes")
    base.verify_base()
    out=core.HOME/"runs"/f"x57-arch-{args.case.lower()}-{args.stage}-{code[:10]}"
    if args.boundary or args.r9:
        require(args.case=="B" and args.stage=="ablation" and not args.legacy_r3,"R8 needs R5 ablation")
        out=out.with_name(out.name+("-r9" if args.r9 else "-boundary"))
    if args.cbob:
        require(args.case=="B" and args.stage=="ablation" and not args.legacy_r3,"CBOB needs R5 ablation")
        out=out.with_name(out.name+"-cbob")
    if args.joint_improvement:
        require(args.case=="B" and args.stage=="ablation" and not args.legacy_r3,"Joint mode needs R5 ablation")
        out=out.with_name(out.name+"-joint")
    if args.legacy_r3:
        require(args.case=="B" and args.stage in ("ablation","external"),"Legacy R3 only")
        out=out.with_name(out.name+"-legacy")
    out.mkdir(parents=True,exist_ok=True)
    print("X57",args.case,args.stage,code,out,flush=True)
    with locked(out/"coordinator.lock"):
        revision=R3 if args.case=="B" and args.stage in ("ablation","qualify","external",r3_panel.STAGE,r5_panel.STAGE) else None
        p=Problem(base.PHYSICAL,out/"unused",args.case,revision=revision)
        if args.case=="B" and args.stage in ("ablation","external",r5_panel.STAGE) and not args.legacy_r3:
            r4.enable(p,joint=args.joint_improvement,cbob=args.cbob,boundary=args.boundary,r9=args.r9)
        plan=plan_for(p,code,args.stage,args.workers)
        if "case_b_installation" in plan:
            if not p.revision:
                hardware.enable_motor_screen(p)
            for s,data in plan["rosters"].items():
                for i,x in enumerate(data["points"],1):
                    request_for(p,plan,int(s),"shared",i,dict(candidate=x))
        reused=None
        if args.stage == "area":
            reused=area_trade.controls(plan,p,core.HOME)
            print("P0.15 verified P0.14, reuse",len(reused),"new",plan["expected_calls"],flush=True)
        if args.stage == "liftmap":
            reused=liftmap.controls(plan,p,core.HOME)
            print("P0.14 paired lift diagnostics including P0.13",plan["expected_calls"],flush=True)
        if args.stage == "refinement":
            reused=refinement.controls(plan,p,core.HOME)
            print("P0.9 and P0.12 verified. 36 grid rechecks and 24 hardware trials.",flush=True)
        if args.stage in exposure.STAGES:
            reused=exposure.controls(plan,p,core.HOME)
            print("P0.9 verified.",plan["expected_calls"],"paired dual calls.",plan["exposure"],flush=True)
        if args.stage=="validation":
            old=plan_for(p,validation.CODE,"survey",12)
            validation.attach(plan,p,old,survey.load(core.HOME),validation.load(core.HOME))
            print("P0.7 predictions locked. 36 nominal and 12 exposure calls.",flush=True)
        if args.stage=="survey":
            reused=survey.controls(plan,p,survey.load(core.HOME))
            print("P0.6 verified. Reuse 2 controls. 34 new calls in 12 matched blocks.",flush=True)
        if args.stage=="hardware":
            reused=hardware.controls(plan,p,hardware.load(core.HOME))
            print("P0.5 verified. Reuse 4 controls. 12 new hardware calls.",flush=True)
        if args.stage=="nacelle":
            reused=nacelle.controls(plan,p,cost.load(core.HOME),nacelle.load(core.HOME))
            print("P0.2 and P0.3 verified. Reuse 8 controls. 12 new nacelle calls.",flush=True)
        if args.stage=="cost":
            reused=cost.controls(plan,p,cost.load(core.HOME))
            print("P0.2 verified. Reuse 001, 002, 007, 008. 12 new sensitivity calls.",flush=True)
        if args.stage=="qualify" and args.case=="B" and not p.revision:
            reused=recheck.attach(plan,p,recheck.load(core.HOME))
            print("P0 verified. Reuse 8 controls. Revalidate 003, 006, 009, 012 with Current.",flush=True)
        if "shared_start" in plan:
            r3_start.evidence(p,plan,core.HOME)
        core.pin(out/"plan.json",plan)
        print("VERIFIED_X57_ARCH_PLAN",plan["expected_calls"],flush=True)
        if args.prepare_only:
            if args.stage=="ablation" and args.case=="B":
                dry=Campaign(out,plan,p,args.external_python,False)
                dry.jobs([(f"smoke/{a}",dry.check,(a,)) for a in dry.arms])
                print("VERIFIED_CASE_B_POLICIES", *dry.arms, flush=True)
            return
        if "shared_start" in plan:
            if not args.shared_only:
                name=out.name.replace("-external-","-ablation-")
                root=out.parent/name
                start=base.read(root/(name+"-n8")/"report.json")
                require(start["code"]==code and start["initial_only"] and start["instrumentation_ready"]
                        and start.get("protocol")==plan.get("protocol") and start.get("joint")==plan.get("joint")
                        and start.get("cbob")==plan.get("cbob")
                        and start.get("boundary")==plan.get("boundary") and start.get("r9")==plan.get("r9")
                        and start["stage"]=="ablation" and start["revision"]==R3
                        and start["new_calls"]==48 and start["autonomous_evaluations"]==0
                        and start["panel_audit"]["panel_commit"]==r3_start.COMMIT,
                        "Review the independent shared starts before autonomous runs")
                # Fail closed if a previously charged physical evaluation is missing.
                # R4 verifies each start in its own seed before scheduling any
                # dependent trajectory. Older protocols retain the global gate.
                if plan.get("protocol")!=r4.PROTOCOL:
                    for s in SEEDS:
                        for i in range(1,INITIAL+1):
                            verified(root,p,plan,s,"shared",i)
        elif args.stage not in (r3_panel.STAGE,r5_panel.STAGE,"qualify","allocation","cost","nacelle","current","hardware","survey","validation","atlas","refinement","liftmap","area",*exposure.STAGES):
            name=out.name.replace("-"+args.stage+"-","-qualify-")
            gate=base.read(out.parent/name/(name+"-n12")/"report.json")
            require(gate["code"]==code and gate["qualified"] and gate["case"]==args.case
                    and gate.get("revision")==p.revision
                    and gate["stage"]=="qualify" and gate.get("low_speed")==plan.get("low_speed"),
                    "Physical qualification missing")
        if args.stage=="external":
            name=out.name.replace("-external-","-ablation-")
            finished=base.read(out.parent/name/(name+"-n64")/"report.json")
            require(finished["code"]==code and finished["checkpoint"]==64,"Finish ablations first")
        campaign=Campaign(out,plan,p,args.external_python,not args.no_push)
        campaign.source_rows=reused
        with locked(core.HOME/".x57-formal320.lock"):
            campaign.run(INITIAL if args.shared_only else args.until)


if __name__=="__main__":
    main()
