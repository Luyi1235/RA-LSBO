"""Isolate the optimizer and its random state in one process per seed and arm."""
from pathlib import Path
import torch

from experiments.x57_response_risk_pilot.adapter import ResponseNative
from ra_lsbo.x57_live import X57LiveProblem
from ra_lsbo.x57_residual import screened
from ra_lsbo.x57_lookahead import ARMS, PlanningPolicy

END = 64


class Lookahead(ResponseNative):
    def __init__(self, problem, seed, initial, folder, arm, excluded):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(problem, seed, list(map(screened, initial)), folder, mode="response_full", hierarchy=True)
        self.optimizer.risk_policy = PlanningPolicy(problem.space, self.optimizer.settings.local_branches, arm)
        accepted = self.optimizer.accepted
        self.optimizer.accepted = lambda c: problem.space.key(c) not in excluded and accepted(c)

    def suggest(self, pos):
        policy = self.optimizer.risk_policy
        policy.audit = {}
        policy.remaining = END + 1 - pos
        selected = self.response_ask(pos)
        info = selected["proposal"]
        trace = policy.audit
        key = self.pending[0]
        fit = info.get("engineering_energy_fit") or {}
        if (info.get("risk_fallback") or info.get("engineering_fallback") or self.energy_fallback
                or fit.get("mode") != "common_stage_response" or fit["mask_stop"]
                or not fit["hierarchical_cruise"] or info.get("completion_fallback") == "invalid_completion_posterior"):
            raise RuntimeError(f"Aborted before evaluation, missing joint risk model {key}: {info}")
        end = trace.get("cold") or trace.get("final")
        if not end or end["winner"] != key or ("final" in trace and "raw" not in trace):
            raise ValueError("Final acquisition audit failed")
        info["selection_criterion"] = end.get("mode", "joint_feasibility")
        if end.get("mode") in ARMS:
            info["score_units"] = "log_two_step_standardized_reward"
        trace["prior_names"] = sorted(policy.priors)
        trace["unknown_stall_count"] = sum(bool(r["feedback"].get("stall_quarantine")) for r in self.history)
        info["risk_audit"] = trace
        return selected


def initialize(base, config, seed, shared, temp, arm, exclusions, contract):
    global state
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    problem = X57LiveProblem(base, config, Path(temp)/"unused")
    if problem.contract_id != contract:
        raise ValueError("Optimizer contract differs from worker")
    state = Lookahead(problem, seed, shared, Path(temp)/"native", arm, set(exclusions))


def step(pos, previous):
    if previous is not None:
        state.tell(dict(screened(previous), arm=state.arm))
    if pos is not None:
        if len(state.history)+1 != pos:
            raise RuntimeError("Sequence mismatch")
        return state.suggest(pos)
