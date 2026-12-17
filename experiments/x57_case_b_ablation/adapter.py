"""One Direct ablation trajectory per process. Only the evidence/kernel flags differ."""
from experiments.x57_case_b_formal.cold_margin import BoundaryGP
from experiments.x57_case_b_formal.model import END,INITIAL

import torch

from experiments.x57_multirisk.adapter import MultiRisk
from ra_lsbo.risk_core.observations import OutputObservation, finite
from ra_lsbo.x57_energy_surrogate import EnergyPosterior
from ra_lsbo.x57_residual import screened
from ra_lsbo.x57_response_energy import ResponseEnergyPosterior

ARMS = ("no_partial_energy", "no_cross_branch", "no_risk_head")


class Neutral:
    """Exactly zero log weight. No completion fit or native solver penalty."""
    @staticmethod
    def log_probability(features):
        return features.new_zeros(features.shape[:-1])


class ExactTerminal(EnergyPosterior):
    def audit(self):
        return dict(mode="exact_terminal", n_exact=len(self.exact), n_interval=len(self.intervals),
                    partial_cruise=0, remaining={"n_interval": 0})


class Ablation(MultiRisk):
    def __init__(self, problem, seed, initial, folder, arm, excluded):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(problem, seed, initial, folder, "direct", excluded, budget=END)
        self.optimizer.cold_margin_factory=BoundaryGP
        self.variant = arm
        policy = self.optimizer.risk_policy
        policy.completion_off = arm == "no_risk_head"
        policy.branch_only = arm == "no_cross_branch"
        policy.neutral = Neutral()

    def _fit_energy(self, rep, bounds):
        candidates = [o.candidate for o in self.optimizer.observations]
        if self.variant == "no_risk_head":
            # Use the same complete-record terminal GP as the earlier engineering control.
            evidence = []
            for row in self.history:
                fb = row["feedback"]
                g = fb["constraints"].get("usable_energy")
                label = f"{row['evaluation']}:{row['candidate_id']}"
                evidence.append(OutputObservation("exact", label, value=g)
                                if fb["completion"] is True and finite(g) else
                                OutputObservation("missing", label, reason="no_exact_terminal"))
            return ExactTerminal(rep, candidates, evidence, self.seed, bounds)
        return ResponseEnergyPosterior(rep, candidates, self.history, self.seed, bounds,
                                       complete_only=self.variant=="no_partial_energy",
                                       branch_only=self.variant=="no_cross_branch")

    def suggest(self, pos):
        policy = self.optimizer.risk_policy
        policy.audit = {}
        selected = self.response_ask(pos)
        info = selected["proposal"]
        trace = policy.audit
        end = trace.get("cold") or trace.get("final")
        fit = info.get("engineering_energy_fit") or {}
        if (not end or end["winner"] != self.pending[0] or policy.priors or
                ("final" in trace and "raw" not in trace) or
                info.get("completion_fallback") not in (None,"no_supported_completion_feedback") or
                any(info.get(k) for k in ("risk_fallback", "engineering_fallback", "response_energy_fallback",
                                          "prediction_audit_error"))):
            raise RuntimeError(f"Direct ablation identity mismatch at {pos}: {info}")
        if policy.completion_off:
            if (fit["mode"] != "exact_terminal" or fit["n_interval"] or info["risk_training_rows"]
                    or info.get("risk_mode") != "engineering_only"
                    or any(stage["effects"]["completion"]["log_value"] != 0.
                           for k,stage in trace.items() if k in ("cold","cold_raw","raw","final"))):
                raise ValueError("Risk term remained in engineering control")
            if info.get("prediction"):
                info["prediction"]["p_complete"] = None
        elif fit["mode"] != "common_stage_response" or not fit["hierarchical_cruise"]:
            raise ValueError("Stage response mismatch")
        if self.variant != "no_cross_branch" and (fit["partial_cruise"] or fit["remaining"]["n_interval"]):
            raise ValueError("Masked energy evidence leaked")
        trace.update(variant=self.variant, branch_only=policy.branch_only, completion_off=policy.completion_off,
                     prior_names=[], unknown_stall_count=sum(bool(r["feedback"].get("stall_quarantine"))
                                                             for r in self.history))
        info["risk_audit"] = trace
        return selected


class Arm:
    implementation = Ablation

    def __init__(self,p,arm,seed,initial,folder):
        self.engine=self.implementation(p,seed,initial,folder,arm,set())
        self.arm=arm
        self.pos=INITIAL
        if self.engine.optimizer.settings.budget!=END:
            raise ValueError("Wrong schedule")

    def ask(self):
        self.pos+=1
        return self.engine.suggest(self.pos)

    def tell(self,row):
        if row["arm"]!=self.arm or row["evaluation"]!=self.pos:
            raise ValueError("Wrong arm or evaluation")
        self.engine.tell(dict(row,arm=self.engine.arm))
