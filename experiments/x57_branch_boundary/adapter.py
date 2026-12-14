"""Isolate the optimizer and its random state in one process per seed and arm."""
from pathlib import Path
import torch

from experiments.x57_multirisk.adapter import MultiRisk
from ra_lsbo.x57_live import X57LiveProblem
from ra_lsbo.x57_residual import screened
from ra_lsbo.x57_branch_boundary import BranchPolicy

ARMS = ("boundary", "profile")


class Branch(MultiRisk):
    def __init__(self, problem, seed, initial, folder, arm, excluded):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(problem, seed, initial, folder, "residual", excluded)
        self.optimizer.risk_policy = BranchPolicy(problem.space, self.optimizer.settings.local_branches,
                                                  optimistic=arm == "boundary")


    def suggest(self, pos):
        data = super().suggest(pos)
        info = data["proposal"]
        audit = info["risk_audit"]
        end = audit.get("final", {})
        if "selected" in end:
            sel = end["selected"]
            mode = end["mode"]
            score = sel["log_without_stall"] if mode == "optimistic" else sel["log_joint"]
            if not abs(info["score"] - score) < 1.e-7:
                raise ValueError("Proposal ranking differs from final policy")
            info["selection_criterion"] = "branch_" + mode
            info["solver_risk_screen"] = {"mode": "branch_" + mode}
        return data


def initialize(base, config, seed, shared, temp, arm, exclusions, contract):
    global state
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    problem = X57LiveProblem(base, config, Path(temp)/"unused")
    if problem.contract_id != contract:
        raise ValueError("Optimizer contract differs from worker")
    state = Branch(problem, seed, shared, Path(temp)/"native", arm, set(exclusions))


def step(pos, previous):
    if previous is not None:
        state.tell(dict(screened(previous), arm=state.arm))
    if pos is not None:
        if len(state.history)+1 != pos:
            raise RuntimeError("Sequence mismatch")
        return state.suggest(pos)
