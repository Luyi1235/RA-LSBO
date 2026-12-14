"""Recreate the original optimizer up to the fork, then change only the stall prior."""
from pathlib import Path
import torch

from experiments.x57_multirisk.adapter import MultiRisk
from ra_lsbo.x57_live import X57LiveProblem
from ra_lsbo.x57_residual import RiskPolicy, screened

FORK = 32
PATHS = {"rd": ("residual", "direct"), "dr": ("direct", "residual")}


def initialize(base, config, seed, shared, temp, arm, exclusions, contract):
    global state, route
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    problem = X57LiveProblem(base, config, Path(temp)/"unused")
    if problem.contract_id != contract:
        raise RuntimeError("Physical contract mismatch")
    route = PATHS[arm]
    state = MultiRisk(problem, seed, shared, Path(temp)/"native", route[0], set(exclusions))


def step(pos, previous):
    if previous is not None:
        state.tell(dict(screened(previous), arm=state.arm))
    if pos is None:
        return
    if len(state.history)+1 != pos:
        raise RuntimeError("Wrong sequence")
    if pos == FORK+1:
        state.optimizer.risk_policy = RiskPolicy(state.problem.space, route[1]=="residual",
                                                 state.optimizer.settings.local_branches)
    selected = state.suggest(pos)
    expected = route[int(pos > FORK)]
    priors = selected["proposal"]["risk_audit"]["prior_names"]
    if priors != (["stall_speed"] if expected=="residual" else []):
        raise RuntimeError("Incorrect risk policy")
    if pos > FORK:
        selected["proposal"]["stall_model"] = expected
    return selected
