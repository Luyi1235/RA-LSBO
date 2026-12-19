"""Deterministic software fixtures only. These are never used as training data in a run."""
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.x57_case_b_formal.model import (INITIAL, SEEDS, KEY, DIRECT, EXTERNAL, Policy,
                                                  expected, record, require)
from ra_lsbo.x57_energy_stop import MISSION_SEGMENTS, stopped_metrics, dispatch_cap
from ra_lsbo.budget import digest


def synthetic(task, stop=False, violation=False):
    p = task[KEY]
    e = 42500. + 25*p + task["candidate"]["continuous"]["wing_area"]*85
    terminal = e*.945
    segments = []
    soc = 1.
    for i, name in enumerate(MISSION_SEGMENTS):
        w = (48000./8 if stop else terminal * (.16 if i < 5 else .2/6))
        segments.append(dict(segment=name, converged=True, electrical_summary=[dict(
            bus="bus", terminal_energy_Wh=w, duration_s=360., minimum_terminal_power_W=w*9,
            maximum_terminal_power_W=w*11, initial_charge_soc=soc, final_charge_soc=soc-.07)]))
        soc -= .07
        if stop and i==7:
            return dict(status="engineering_energy_stop", solver_success=False, objective=None,
                        constraints={}, metrics=stopped_metrics(segments,task["config"]["mission"],dispatch_cap(task)))
    g = dict(soc=-.08, structure=-.35, battery_current=-.4, battery_voltage=-.21,
             stall_speed=1.2 if violation else -.1-.01*p, usable_energy=terminal/47000-1,
             **task["precheck"])
    speed = 31.4+g["stall_speed"]
    m = dict(mission_profile=task["config"]["mission"], energy_audit_status="passed",
             terminal_energy_Wh=terminal, final_soc=soc, stall_speed_mps=speed,
             simplified_powered_lift=dict(equivalent_stall_speed_mps=speed), mda_evaluated=True,
             usable_terminal_energy_Wh=47000.,mission_solver_segments=segments)
    return dict(status="constraint_violation" if violation else "ok", objective=e,
                metrics=m,solver_success=True,constraints=g)


def fake_row(problem, proposal, pos, arm="shared", cold=False):
    from experiments.x57_case_b_transport.run import validate
    t = problem.request(proposal,"test",SEEDS[0],arm,pos)
    raw = synthetic(t, pos%4==0, cold or pos%3==0)
    checks = expected(problem.base,t)[t["design"]]
    ledger = checks["transport"]
    m = ledger["mission_kg"]
    audit = dict(mass=ledger,request_hash=digest(t),segments=[
        dict(tag=s["segment"],minimum_kg=m,maximum_kg=m) for s in raw["metrics"]["mission_solver_segments"]])
    receipt = validate(t,raw,audit,problem.required_constraints,checks)
    receipt.update(start="0",finish="1",pid=1)
    return record(t,proposal,receipt,raw,"synthetic")


def smoke(problem, candidates, arms, cold=False):
    init = [fake_row(problem,dict(candidate=a,phase="initial",proposal={}),i,cold=cold)
            for i,a in enumerate(candidates,1)]
    require(len(init)==INITIAL and init[3]["kg_per_kWh"] is None, "Synthetic prefix")
    checks = {}
    with TemporaryDirectory() as d:
        for arm in arms:
            state = Policy(problem,arm,SEEDS[0],init,Path(d)/arm)
            if arm==DIRECT:
                require(state.engine.optimizer.observations[0].result.objective==-init[0]["kg_per_kWh"],
                        "Direct objective mismatch")
            if arm in EXTERNAL:
                require(state.engine.records[0].observation.objective.value==-init[0]["kg_per_kWh"],
                        "External objective mismatch")
            keys=[]
            for pos in (INITIAL+1,INITIAL+2):
                pick=state.ask()
                row=fake_row(problem,pick,pos,arm,cold=cold)
                state.tell(row)
                keys.append(row["candidate_id"])
            require(len(set(keys))==2, "Mock proposal repeated")
            checks[arm]=keys
    return checks
