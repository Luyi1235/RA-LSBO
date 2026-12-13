"""Use the observed prefix through 18. Only rescore the archived candidates for step 19."""
from copy import deepcopy
from replay import history, SEED, INIT, PILOT, HERE, FROZEN, X57LiveProblem
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import sys
import torch
from experiments.x57_response_risk_pilot.adapter import ResponseNative
from ra_lsbo.x57_native_slot import acquisition_parts


def run(work):
    problem = X57LiveProblem(FROZEN, HERE.parent/"x57_case_c_payload/config.json",work/"unused")
    from lsbo.surrogate import Surrogate
    init = history(INIT,"shared")[:8]
    original = history(PILOT,"response_full")
    target = original[10]
    assert target["evaluation"] == 19
    candidates = [target["candidate"]] + [e["candidate"] for e in target["proposal"]["local_optimization_events"]
                                          if e["outcome"] == "accepted"]
    points = {problem.space.key(problem.candidate_class(**x)):problem.candidate_class(**x) for x in candidates}
    trace = json.loads((HERE/"probe.json").read_text())["results"][1]
    output = {}
    for grid in trace["grids"]:
        span = grid["span"]
        algo = ResponseNative(problem,SEED,init,work/str(span),mode="response_full",hierarchy=True)
        opt = algo.optimizer
        rep = opt.representation
        for r in deepcopy(original[:10]):
            i = r["evaluation"]
            if i in (9,17):
                rep.fit(opt.observations,60 if i == 9 else 20)
                opt.last_representation_update = i-1
            if i == 18 and span != 48:
                g = grid["powered_stall_constraint"]
                assert g>0 and r["feedback"]["usable"]
                r["feedback"]["constraints"]["stall_speed"] = g
                r["feedback"]["usable"] = False
                r["feedback"]["outcome"] = "completed_constraint_violation"
                r["worker_result"]["constraints"]["stall_speed"] = g
                r["worker_result"]["status"] = "constraint_violation"
                r["worker_result"]["metrics"]["stall_speed_mps"] = grid["equivalent_stall_speed_mps"]
            algo.pending = r["candidate_id"],r["phase"]
            algo.tell(dict(r,arm=algo.arm))
        def fixed(phase,refine_surrogate):
            raw = Surrogate(opt.observations,rep,opt.problem.required_constraints,SEED+18,45,True,
                            analytical_constraints=opt.problem.analytical_constraints)
            rank = refine_surrogate(raw,rep)
            vals = acquisition_parts(rank,rep.features(list(points.values())),problem.analytical_constraints)
            output[span] = dict(best_Wh=min(r["feedback"]["objective_Wh"] for r in algo.history
                                            if r["feedback"]["usable"]), candidates=dict(zip(points,vals)))
            if span==48:
                assert abs(vals[0]["joint_log_score"]-target["proposal"]["score"])<1e-5
            return next(iter(points.values())),{}
        opt.propose = fixed
        algo.ask()
    return dict(selected=target["candidate_id"],scores=output)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as work:
        records = run(Path(work))
    with Path(sys.argv[1]).open("x") as dest:
        json.dump(records,dest,indent=2,allow_nan=False)
