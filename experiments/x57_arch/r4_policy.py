"""One paired implementation. Disable exactly one source of risk information per control."""
from types import SimpleNamespace
import math

import torch

from experiments.x57_case_b_ablation.adapter import Arm as BaseArm, Neutral
from experiments.x57_case_b_formal.cold_margin import BoundaryGP
from experiments.x57_case_b_formal.model import END
from experiments.x57_case_b_sharing.adapter import BranchMap, MARGINS
from experiments.x57_multirisk.adapter import MultiRisk
from ra_lsbo.risk_core.cbob import log_weight
from ra_lsbo.risk_core.boundary import log_bonus
from ra_lsbo.risk_core.objective import fit_objective, log_improvement
from ra_lsbo.risk_core.completion_refinement import LOG_MIN_COMPLETION, RiskWeightedRefinement
from ra_lsbo.risk_core.observations import OutputObservation, finite
from ra_lsbo.x57_cold_risk import CompletionPosterior
from ra_lsbo.x57_energy_stop import verified_stop, STATUS
from ra_lsbo.x57_residual import RiskPolicy, STALL
from ra_lsbo.risk_core.staged import EPS, intercept, shifted
from .staged_energy import Energy
from .policies import ARMS, COMPLETE, NO_PROCESS, require
from .process_gate import ShadowEnergyMixin, ShadowReachMixin, check_decision_trace
from . import r4


def terminal_observation(row, _use_interval=False):
    # Observable event: did the evaluator reach the terminal measurement?
    # An engineering cut is *not* evidence of a failed physical solver.
    f=row["feedback"]
    if f["completion"] is True:
        return OutputObservation("interval",row["call_id"],upper=0.,upper_inclusive=False)
    if f["outcome"]==STATUS:
        if not verified_stop(row["worker_result"]):
            raise ValueError("Unverified dispatch stop")
        return OutputObservation("interval",row["call_id"],lower=0.)
    return None


class Reach(CompletionPosterior):
    """Log correction replaces the arrival term already present in resource risk."""
    energy=None

    def bind_energy(self,energy):
        self.energy=energy

    def _log_probability(self,augmented):
        logp=super()._log_probability(augmented).clamp(math.log(EPS),math.log1p(-EPS))
        if self.energy is None:
            return logp
        joint,_,base,_=self.energy.joint(augmented[...,:-3],logp)
        return joint-base

    def log_arrival_probability(self,features):
        correction=self.log_probability(features)
        if self.energy is None:
            return correction
        _,implied,bias,_,_=self.energy.forecast(features)
        return (correction+shifted(implied,bias)).clamp_max(0.)

    def raw(self,candidates):
        return super()._log_probability(self.features(candidates)).exp().clamp(EPS,1.-EPS)


class ShadowEnergy(ShadowEnergyMixin, Energy):
    pass


class ShadowReach(ShadowReachMixin, Reach):
    pass


class Margin:
    """Keep canonical branches separate for A2, including all scaling and label checks."""
    def __init__(self,x,y,ids,router,space,name,cold,steps):
        self.router=router
        self.models={}
        self.counts={}
        self.diagnostics={}
        if router is not None:
            self.n=router.n
        for key in ids.unique().tolist():
            mask=ids==key
            xx,yy=x[mask],y[mask]
            if router is not None:
                xx=xx[:,:self.n]
            self.counts[key]=len(yy)
            threshold=0.
            if cold and (yy<=0.).all():
                # Constant factor until first contrary observation. Hard checks still apply.
                self.diagnostics[key]=dict(mode="inactive",n=len(yy))
                continue
            elif cold or len(yy)<3:
                model,mode=BoundaryGP(xx,yy),"boundary"
            else:
                from lsbo.surrogate import fit_gp
                center,sd=yy.mean(),yy.std().clamp_min(1.e-6)
                model=fit_gp(xx,((yy-center)/sd).unsqueeze(-1),steps,name=name)
                threshold,mode=float(-center/sd),"native"
            self.models[key]=(model,threshold)
            self.diagnostics[key]=dict(mode=mode,n=len(yy),fit=getattr(model,"fit_diagnostics",{}))

    def posterior(self,x):
        flat=x.reshape(-1,x.shape[-1])
        ids=self.router.index(flat) if self.router is not None else flat.new_zeros(len(flat),dtype=torch.long)
        mean=flat[:,:1]*0.
        var=torch.ones_like(mean)
        supported=torch.zeros_like(mean,dtype=torch.bool)
        for key in ids.unique().tolist():
            if key not in self.models:
                continue
            ix=torch.nonzero(ids==key,as_tuple=True)[0]
            model,threshold=self.models[key]
            post=model.posterior(flat[ix,:self.n] if self.router is not None else flat[ix])
            mean=mean.index_copy(0,ix,post.mean-threshold)
            var=var.index_copy(0,ix,post.variance)
            supported[ix]=True
        shape=(*x.shape[:-1],1)
        return SimpleNamespace(mean=mean.reshape(shape),variance=var.reshape(shape),
                               supported=supported.reshape(shape))


class BalancedRefinement(RiskWeightedRefinement):
    """R7 uses dynamic weights only for fitted terminal engineering margins."""

    @staticmethod
    def margin_weight(name, z, post):
        if name in MARGINS:
            return log_weight(z, supported=post.supported)
        return torch.special.log_ndtr(z)

    boundary_bonus = None
    objective_score = None

    def log_acquisition(self, features):
        raw = self.native.native
        require(raw.improvement is not None and raw.domain_model is None and raw.success_model is None,
                "Expected the warm R5 objective without native solver heuristics")
        x = (features - raw.offset) / raw.scale
        value = raw.improvement(x) if self.objective_score is None else self.objective_score(raw,x)
        fitted = torch.zeros_like(value) if self.boundary_bonus else None
        for name in raw.required_constraints:
            if name not in raw.constraints:
                value = value - math.log(2.)
                continue
            model, threshold = raw.constraints[name]
            post = model.posterior(x)
            z = (threshold - post.mean) / post.variance.clamp_min(1.e-12).sqrt()
            if self.boundary_bonus:
                term = torch.special.log_ndtr(z)
                fitted = fitted + torch.where(post.supported, term, 0.).squeeze(-1).squeeze(-1)
            else:
                term = self.margin_weight(name, z, post)
            value = value + term.squeeze(-1).squeeze(-1)
        energy = self.native.energy.log_probability(features).squeeze(-1)
        reach = self.completion.log_probability(features).squeeze(-1).clamp_min(LOG_MIN_COMPLETION)
        resource = energy + reach
        if self.boundary_bonus:
            support = self.native.energy.supported(features).squeeze(-1)
            value = value + self.boundary_bonus(fitted)
            value = value + self.boundary_bonus(torch.where(support, resource, 0.))
        return value + resource


class BoundaryRefinement(BalancedRefinement):
    """R8. Each fitted event group receives one smooth ranking adjustment."""
    margin_weight = None
    boundary_bonus = staticmethod(log_bonus)


class StandardizedRefinement(BoundaryRefinement):
    """R9. Change the objective term only, at all three ranking stages."""
    objective_score = staticmethod(log_improvement)


class Policy(RiskPolicy):
    # Tell the native surrogate to defer these factors to apply(), preserving feasibility labels.
    local_margins=MARGINS
    completion_observation=staticmethod(terminal_observation)
    reach=None

    def completion_factory(self,*args,**kwargs):
        factory = ShadowReach if self.shadow_process else Reach
        self.reach=factory(*args,**kwargs)
        return self.reach

    def __init__(self,space,quota,arm):
        super().__init__(space,False,quota)
        self.branch_only=arm==ARMS[2]
        self.completion_off=arm==ARMS[3]
        self.shadow_process=arm==NO_PROCESS
        self.neutral=Neutral()

    def apply(self,native,rep,bounds,models,diagnostics=None):
        require(not set(models).intersection(MARGINS),"Duplicated engineering margin")
        obs=[o for o in native.observations if o.result.solver_success]
        self.router=BranchMap(rep,bounds) if self.branch_only else None
        self.audit["margin_models"]={}
        if not obs:
            return
        x=(rep.features([o.candidate for o in obs])-bounds[0])/bounds[1]
        ids=self.router.index(x) if self.router is not None else torch.zeros(len(x),dtype=torch.long)
        if self.router is not None:
            require(ids.tolist()==[self.router.ids[self.space.branch_key(o.candidate.discrete)] for o in obs],
                    "Training branch mismatch")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(native.settings.seed+len(native.observations))
            for k in MARGINS:
                ix=[i for i,o in enumerate(obs) if finite(o.result.constraints.get(k))]
                if not ix:
                    continue
                y=x.new_tensor([obs[i].result.constraints[k] for i in ix])
                model=Margin(x[ix],y,ids[ix],self.router,self.space,k,diagnostics is None,native.settings.gp_steps)
                models[k]=(model,0.)
                self.audit["margin_models"][k]={str(b):v for b,v in model.diagnostics.items()}


class Engine(MultiRisk):
    def __init__(self,problem,seed,initial,folder,arm,excluded):
        super().__init__(problem,seed,initial,folder,"direct",excluded,budget=END)
        self.variant=arm
        self.optimizer.risk_policy=Policy(problem.space,self.optimizer.settings.local_branches,arm)
        if getattr(problem,"cbob",False):
            self.optimizer.risk_policy.refinement=BalancedRefinement
        if getattr(problem,"boundary",False):
            self.optimizer.risk_policy.refinement=BoundaryRefinement
        if getattr(problem,"r9",False):
            self.optimizer.risk_policy.fit_objective=fit_objective
            self.optimizer.risk_policy.refinement=StandardizedRefinement
        self.optimizer.transport_prior=False
        self.accepted=self.optimizer.accepted

    def _fit_energy(self,rep,bounds):
        factory = ShadowEnergy if getattr(self.optimizer.risk_policy,"shadow_process",False) else Energy
        self.energy=factory(rep,[o.candidate for o in self.optimizer.observations],
                           self.history,self.seed,bounds,self.variant)
        return self.energy

    def suggest(self,pos):
        policy=self.optimizer.risk_policy
        policy.audit={}
        policy.reach=None
        novel=r4.novelty_check(self.problem.space,self.optimizer.observations)
        self.optimizer.accepted=lambda c: novel(c) and self.accepted(c)
        try:
            picked=self.response_ask(pos)
        finally:
            self.optimizer.accepted=self.accepted
        info=picked["proposal"]
        trace=policy.audit
        end=trace.get("cold") or trace.get("final")
        require(end and end["winner"]==self.pending[0] and not policy.priors
                and not self.optimizer.transport_prior and ("final" not in trace or "raw" in trace)
                and info.get("completion_fallback") in (None,"no_supported_completion_feedback")
                and not any(info.get(k) for k in
                ("risk_fallback","engineering_fallback","response_energy_fallback","prediction_audit_error")),
                "R5 acquisition audit failed")
        require((info.get("prediction") or {}).get("p_usable_energy") is not None,"Missing energy prediction")
        c=self.problem.candidate_class(**picked["candidate"])
        require(novel(c),"Numerically repeated design")
        x=self.optimizer.representation.features([c])
        ep=self.energy.record(x)
        fit=info["engineering_energy_fit"]
        require(not policy.completion_off or (not info["risk_training_rows"] and
                all(trace[k]["effects"]["completion"]["log_value"]==0.
                    for k in ("cold_raw","cold","raw","final") if k in trace)),"Reach factor leaked")
        require(fit["mode"]=="verified_prefix_gp" and fit["branch_only"]==policy.branch_only
                and fit["complete_only"]==(self.variant in (ARMS[1],COMPLETE))
                and (policy.reach is None or policy.reach.branch_only==policy.branch_only),
                "Risk arm mismatch")
        require(self.variant not in (ARMS[1],COMPLETE) or not fit["n_prefix"],"Censored magnitudes leaked")
        trace.update(variant=self.variant,branch_only=policy.branch_only,completion_off=policy.completion_off,
                     prior_names=[],unknown_stall_count=sum(bool(r["feedback"].get("stall_quarantine"))
                                                          for r in self.history))
        if policy.router is not None:
            key=policy.router.ids[policy.space.branch_key(c.discrete)]
            trace.update(selected_branch=key,local_margin_counts={k:trace["margin_models"].get(k,{}).get(
                str(key),{}).get("n",0) for k in MARGINS})
        # 'completion' in the additive audit is the incremental log correction only.
        factor=math.exp(end["effects"]["completion"]["log_value"])
        pe=info["prediction"]["p_usable_energy"]
        if policy.shadow_process:
            check_decision_trace(trace)
            require(pe == 1.0 and factor == 1.0 and not policy.completion_off
                    and not policy.branch_only and not fit["complete_only"],"Invalid process gate")
            # '1' is a decision multiplier. Never report it as a forecast.
            trace["process_risk_used"] = False
            info["applied_process_weight"] = 1.0
            info["risk_mode"] = "process_forecast_audit_only"
            with torch.no_grad():
                pe = self.energy.forecast_log_probability(x).exp().item()
            info["prediction"]["p_usable_energy"] = pe
            if "engineering_probabilities" in info["prediction"]:
                info["prediction"]["engineering_probabilities"]["usable_energy"] = pe
            if "p_usable_energy" in info:
                info["p_usable_energy"] = pe
            if "engineering_log_probability" in info:
                info["decision_log_engineering_without_process"] = info["engineering_log_probability"]
        reach=pooled=None
        expected=pe
        if not policy.completion_off and policy.reach is not None:
            with torch.no_grad():
                raw=policy.reach.raw([c])
                ep["reach_base"]=raw.item()
                logp,lr,_,binary=self.energy.joint(x,raw.log())
                expected,pooled,reach=(value.exp().item() for value in (logp,lr,binary))
                require(expected<=pooled+1.e-9,"Inconsistent event order")
        if policy.shadow_process:
            require(0. < pe <= 1. and 0. <= expected <= 1.,"Invalid shadow forecast")
            info["shadow_process_forecast"] = dict(energy=pe, reach=pooled, projected=expected,
                                                   correction=expected/pe)
            # The prediction is counterfactual, while trace effects are applied scores.
            factor = expected/pe
        joint=pe*factor
        require(math.isclose(joint,expected,abs_tol=1.e-7) and joint<=1.+1.e-9,
                "Inconsistent conditional risk")
        info["prediction"].update(p_complete=reach,reach_factor=factor,p_energy_projected=joint,
                                  p_reach_projected=pooled)
        info.update(risk_audit=trace,energy_experts=ep,p_complete=reach,
                    performance_prior=r4.SPEC["performance_prior"],protocol=r4.PROTOCOL)
        if getattr(self.problem,"r9",False):
            info.update(r9=r4.R9,performance_prior=r4.R9["performance_prior"],performance_gp_use_learned_mean=False)
            require(all(("objective_shift" in trace[k]["effects"])==(k in ("raw","final"))
                        for k in ("cold_raw","cold","raw","final") if k in trace),"Wrong R9 stage")
        if getattr(self.problem,"boundary",False):
            info["boundary"]=r4.BOUNDARY
            require(all(("boundary" in trace[k]["effects"])==(k in ("raw","final"))
                        for k in ("cold_raw","cold","raw","final") if k in trace),
                    "Wrong R8 stage")
        if getattr(self.problem,"cbob",False):
            info["cbob"]=r4.CBOB
            require(all(("cbob" in trace[k]["effects"])==(k in ("raw","final"))
                        for k in ("cold_raw","cold","raw","final") if k in trace),
                    "Dynamic weights outside the audited performance stage")
        return picked


class Arm(BaseArm):
    implementation=Engine


class CompleteEngine(Engine):
    """A1. Charge every request, but only send terminal results to native learning."""

    def _accept(self, row, phase):
        if row["feedback"]["completion"] is True:
            return super()._accept(row,phase)
        point=self.problem.candidate_class(**row["candidate"])
        key=self.problem.space.key(point)
        require(row["charged"] is True and row["feedback"]["outcome"]!="infrastructure_error"
                and key==row["candidate_id"] and row["seed"]==self.seed
                and row["evaluation"]==len(self.history)+1 and self.optimizer.accepted(point),
                "Invalid or duplicate incomplete evaluation")
        # Do not update trust radii, latent features, support, calibration or reach.
        self.optimizer.seen.add(key)
        self.history.append(row)
        return row

    def suggest(self,pos):
        ledger=self.history
        require(len(ledger)+1==pos and self.pending is None and pos<=END,"A1 ledger mismatch")
        learning=[r for r in ledger if r["feedback"]["completion"] is True]
        require(len(learning)==len(self.optimizer.observations),"A1 training mismatch")
        visited=[SimpleNamespace(candidate=self.problem.candidate_class(**r["candidate"])) for r in ledger]
        novel=r4.novelty_check(self.problem.space,visited)
        if not learning:
            # The budget still progresses if all shared evaluations were cut.
            from experiments.x57_five_method_paper.baselines import build
            import numpy as np
            rng=np.random.default_rng(np.random.SeedSequence([self.seed, pos, 901]))
            for _ in range(10000):
                point=build(self.problem,rng)
                if novel(point) and self.accepted(point):
                    self.pending=(self.problem.space.key(point),"screened_cold")
                    return dict(candidate=point.to_dict(),phase=self.pending[1],
                                proposal=dict(variant=COMPLETE,training_rows=0,charged_before=len(ledger)))
            raise RuntimeError("No screened A1 design")
        accept=self.accepted
        self.history=self.optimizer.support_search.history=learning
        self.accepted=lambda c: novel(c) and accept(c)
        try:
            pick=super().suggest(pos)
            pick["proposal"].update(training_rows=len(learning),charged_before=len(ledger))
            require(novel(self.problem.candidate_class(**pick["candidate"])),"Repeated A1 point")
            return pick
        finally:
            self.history=self.optimizer.support_search.history=ledger
            self.optimizer.accepted=self.accepted=accept


class CompleteArm(Arm):
    implementation=CompleteEngine
