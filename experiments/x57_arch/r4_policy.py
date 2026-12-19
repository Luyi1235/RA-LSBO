"""One paired implementation. Disable exactly one source of risk information per control."""
from types import SimpleNamespace
import math

import numpy as np
from scipy.special import expit, logit
import torch

from experiments.x57_case_b_ablation.adapter import Arm as BaseArm, Neutral
from experiments.x57_case_b_formal.cold_margin import BoundaryGP
from experiments.x57_case_b_formal.model import END
from experiments.x57_case_b_sharing.adapter import BranchMap, MARGINS
from experiments.x57_multirisk.adapter import MultiRisk
from ra_lsbo.risk_core.observations import OutputObservation, finite
from ra_lsbo.x57_cold_risk import CompletionPosterior
from ra_lsbo.x57_energy_stop import verified_stop, STATUS
from ra_lsbo.x57_residual import RiskPolicy, STALL, LIMIT
from ra_lsbo.x57_response_energy import ResponseEnergyPosterior
from .policies import ARMS, require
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


def intercept(records):
    """Logistic recalibration with a N(0,1) intercept, unit slope and past forecasts only."""
    if not records:
        return 0.
    p,y=np.asarray(records,dtype=float).T
    base=logit(np.clip(p,1.e-6,1.-1.e-6))
    # Strictly concave penalized likelihood. Bracket the score root.
    from scipy.optimize import brentq
    return brentq(lambda b: (y-expit(base+b)).sum()-b,-len(p),len(p))


def shifted(lp,b):
    """Shift log odds directly in log probability space, including near-certain events."""
    return (lp+b-torch.log1p(lp.exp()*torch.expm1(b))).clamp_max(0.)


class Reach(CompletionPosterior):
    """Least-squares projection of two forecasts onto P(energy pass) <= P(terminal)."""
    energy=None

    def bind_energy(self,energy):
        self.energy=energy

    def _log_probability(self,augmented):
        reach=super()._log_probability(augmented).clamp_min(math.log(1.e-6))
        if self.energy is None:
            return reach
        x=augmented[...,:-3]
        # The acquisition adds this log ratio to log P(E). Pool only if forecasts disagree
        # with the event order. No independence assumption on the two uses of a cut.
        log_ratio=self.energy.calibrate_reach(x,reach)-self.energy.log_probability(x)
        return torch.logaddexp(log_ratio.clamp_max(0.),torch.zeros_like(log_ratio))-math.log(2.)

    def raw(self,candidates):
        return super()._log_probability(self.features(candidates)).exp()


class AreaMargin:
    """Fit V*sqrt(S). Recover the original sign against limit*sqrt(S) at the query."""
    def __init__(self,x,y,axis,area):
        self.axis=axis
        self.lo,self.hi=area
        u=(y+LIMIT)*self.root(x)
        self.mean=u.mean()
        # Singletons carry a location but no sample variance.
        spread=LIMIT*(math.sqrt(self.hi)-math.sqrt(self.lo))/math.sqrt(12.)
        self.sd=(u.std() if len(u)>1 else u.new_tensor(spread)).clamp_min(1.e-6)
        self.model=BoundaryGP(x,(u-self.mean)/self.sd)
        # BoundaryGP's RMS scaling is intended for zero-centered physical margins.
        # Undo it for the standardized residual and its variance consistently.
        self.factor=self.model.scale

    def root(self,x):
        return (self.lo+(self.hi-self.lo)*x[...,self.axis]).clamp_min(1.e-12).sqrt()

    def posterior(self,x):
        post=self.model.posterior(x)
        threshold=(LIMIT*self.root(x)-self.mean)/self.sd
        return SimpleNamespace(mean=post.mean*self.factor-threshold.unsqueeze(-1),variance=post.variance)


class Margin:
    """Keep canonical branches separate for A2, including all scaling and label checks."""
    def __init__(self,x,y,ids,router,space,name,cold,steps):
        self.router=router
        self.models={}
        self.counts={}
        self.diagnostics={}
        if router is not None:
            self.n=router.n
        j=next(i for i,v in enumerate(space.continuous) if v.name=="wing_area")
        for key in ids.unique().tolist():
            mask=ids==key
            xx,yy=x[mask],y[mask]
            if router is not None:
                xx=xx[:,:self.n]
            self.counts[key]=len(yy)
            threshold=0.
            if name==STALL:
                mode="area_scaled"
                model=AreaMargin(xx,yy,j,space.continuous[j].bounds)
            elif cold and (yy<=0.).all():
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
        for key in ids.unique().tolist():
            if key not in self.models:
                continue
            ix=torch.nonzero(ids==key,as_tuple=True)[0]
            model,threshold=self.models[key]
            post=model.posterior(flat[ix,:self.n] if self.router is not None else flat[ix])
            mean=mean.index_copy(0,ix,post.mean-threshold)
            var=var.index_copy(0,ix,post.variance)
        shape=(*x.shape[:-1],1)
        return SimpleNamespace(mean=mean.reshape(shape),variance=var.reshape(shape))


class Policy(RiskPolicy):
    # Tell the native surrogate to defer these factors to apply(), preserving feasibility labels.
    local_margins=MARGINS
    completion_observation=staticmethod(terminal_observation)
    reach=None

    def completion_factory(self,*args,**kwargs):
        self.reach=Reach(*args,**kwargs)
        return self.reach

    def __init__(self,space,quota,arm):
        super().__init__(space,False,quota)
        self.branch_only=arm==ARMS[2]
        self.completion_off=arm==ARMS[3]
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


def updates(rows,space,local):
    """Separate expert losses and two calibration targets. Never use optimization scores."""
    gains={}
    energy,reach={},{}
    for r in rows:
        logged=r.get("proposal",{}).get("energy_experts")
        if not logged:
            continue
        f=r["feedback"]
        if terminal_observation(r) is None:
            continue
        key=space.branch_key(r["candidate"]["discrete"]) if local else None
        completed=f["completion"] is True
        if logged["reach_base"] is not None:
            reach.setdefault(key,[]).append((logged["reach_base"],float(completed)))
        g=f["constraints"].get("usable_energy")
        if completed and not finite(g):
            continue
        y=float(completed and g<=0.)
        energy.setdefault(key,[]).append((logged["energy_base"],y))
        if logged["partial"] is not None:
            gains[key]=gains.get(key,0.)+(logged["exact"]-y)**2-(logged["partial"]-y)**2
    return gains,{k:intercept(v) for k,v in energy.items()},{k:intercept(v) for k,v in reach.items()}


class Energy:
    """Hedge between a complete-only and a partial expert using observed one-step losses."""
    def __init__(self,rep,candidates,history,seed,bounds,arm):
        local=arm==ARMS[2]
        self.exact=ResponseEnergyPosterior(rep,candidates,history,seed,bounds,complete_only=True,branch_only=local)
        self.partial=None if arm==ARMS[1] else ResponseEnergyPosterior(
            rep,candidates,history,seed,bounds,branch_only=local)
        self.router=BranchMap(rep,bounds) if local else None
        self.bounds=bounds
        keys=list(self.router.ids) if local else [None]
        self.gains,self.energy_bias,self.reach_bias=(
            torch.tensor([v.get(k,0.) for k in keys],dtype=torch.double)
            for v in updates(history,rep.space,local))

    def lookup(self,x,values):
        if self.router is None:
            return values[0]
        flat=((x-self.bounds[0])/self.bounds[1]).reshape(-1,x.shape[-1])
        return values[self.router.index(flat)].reshape(x.shape[:-1])

    def calibrate_reach(self,x,lp):
        return shifted(lp,self.lookup(x,self.reach_bias))

    def raw_log_probability(self,x):
        a=self.exact.log_probability(x)
        if self.partial is None:
            return a
        w=self.lookup(x,self.gains)
        b=self.partial.log_probability(x)
        return torch.logaddexp(a-torch.nn.functional.softplus(w),b-torch.nn.functional.softplus(-w))

    def log_probability(self,x):
        return shifted(self.raw_log_probability(x),self.lookup(x,self.energy_bias))

    def audit(self):
        return (self.partial or self.exact).audit()

    @torch.no_grad()
    def record(self,x):
        return dict(exact=float(self.exact.log_probability(x).exp().item()),
            partial=float(self.partial.log_probability(x).exp().item()) if self.partial else None,
            partial_weight=float(self.lookup(x,self.gains).sigmoid().item()) if self.partial else 0.,
            energy_base=float(self.raw_log_probability(x).exp().item()),reach_base=None,
            energy_bias=float(self.lookup(x,self.energy_bias).item()),
            reach_bias=float(self.lookup(x,self.reach_bias).item()))


class Engine(MultiRisk):
    def __init__(self,problem,seed,initial,folder,arm,excluded):
        super().__init__(problem,seed,initial,folder,"direct",excluded,budget=END)
        self.variant=arm
        self.optimizer.risk_policy=Policy(problem.space,self.optimizer.settings.local_branches,arm)
        self.optimizer.representation.cruise_axes=len(problem.space.continuous)
        names=[v.name for v in problem.space.continuous]
        self.optimizer.representation.cruise_subspace=tuple(names.index(k) for k in r4.SPEC["cruise_subspace"])
        self.optimizer.transport_prior=False
        self.accepted=self.optimizer.accepted

    def _fit_energy(self,rep,bounds):
        self.energy=Energy(rep,[o.candidate for o in self.optimizer.observations],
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
                "R4 acquisition audit failed")
        require((info.get("prediction") or {}).get("p_usable_energy") is not None,"Missing energy prediction")
        c=self.problem.candidate_class(**picked["candidate"])
        require(novel(c),"Numerically repeated design")
        x=self.optimizer.representation.features([c])
        ep=self.energy.record(x)
        fit=info["engineering_energy_fit"]
        require(not policy.completion_off or (not info["risk_training_rows"] and
                all(trace[k]["effects"]["completion"]["log_value"]==0.
                    for k in ("cold_raw","cold","raw","final") if k in trace)),"Reach factor leaked")
        require(fit["mode"]=="common_stage_response" and fit["hierarchical_cruise"]
                and self.energy.exact.branch_only==policy.branch_only
                and (self.energy.partial is None or self.energy.partial.branch_only==policy.branch_only)
                and (policy.reach is None or policy.reach.branch_only==policy.branch_only),
                "Risk arm mismatch")
        require(self.variant!=ARMS[1] or (not fit["partial_cruise"] and not fit["remaining"]["n_interval"]
                and ep["partial"] is None),"Censored magnitudes leaked")
        trace.update(variant=self.variant,branch_only=policy.branch_only,completion_off=policy.completion_off,
                     prior_names=[],unknown_stall_count=sum(bool(r["feedback"].get("stall_quarantine"))
                                                          for r in self.history))
        if policy.router is not None:
            key=policy.router.ids[policy.space.branch_key(c.discrete)]
            trace.update(selected_branch=key,local_margin_counts={k:trace["margin_models"].get(k,{}).get(
                str(key),{}).get("n",0) for k in MARGINS})
        # 'completion' in the additive audit is the incremental log correction only.
        factor=math.exp(end["effects"]["completion"]["log_value"])
        reach=None
        if not policy.completion_off and policy.reach is not None:
            with torch.no_grad():
                raw=policy.reach.raw([c]).clamp_min(1.e-6)
                ep["reach_base"]=float(raw.item())
                reach=float(self.energy.calibrate_reach(x,raw.log()).exp().item())
        pe=info["prediction"]["p_usable_energy"]
        joint=pe*factor
        require(math.isclose(joint,pe if reach is None else min(pe,(pe+reach)/2.),abs_tol=1.e-7),
                "Inconsistent projected risk")
        info["prediction"].update(p_complete=reach,reach_factor=factor,p_energy_projected=joint,
                                  p_reach_projected=None if reach is None else max(reach,joint))
        info.update(risk_audit=trace,energy_experts=ep,p_complete=reach,
                    performance_prior=r4.SPEC["performance_prior"],protocol=r4.PROTOCOL)
        return picked


class Arm(BaseArm):
    implementation=Engine
