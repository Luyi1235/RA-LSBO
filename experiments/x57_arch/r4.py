"""Case B R5 protocol, preserving the R4 roster and utility for paired diagnostics."""
import math
import numpy as np
from . import domain, integration
from .failures import VERSION as REJECTION_RULE
from ra_lsbo.support_search import SEARCH
from ra_lsbo.risk_core.cbob import BETA
from ra_lsbo.risk_core.objective import NOISE
from ra_lsbo.x57_energy_stop import CAP_WH

PROTOCOL="case_b_r5"
SEARCH_RULE=dict(SEARCH, strategy="alternating_axial_escape_v2",axial_escape=True)
CREDIT_CAP=.02
SPEC=dict(version=PROTOCOL, performance_prior="native_learned_then_constant",
          failure_policy=REJECTION_RULE,
          duplicate_tolerance=float(np.sqrt(np.finfo(float).eps)),
          cruise_subspace=[], installed_drag=integration.SPEC, stall_output="signed_margin", cold_inactive="constant",
          dispatch_event="observed_terminal_vs_verified_dispatch_stop",
          acquisition="conditional_pass_with_pooled_reach", calibration="past_logistic_intercepts_N01",
          energy_model="verified_prefix_gp",reach_weight="prequential_brier_mixture",
          score="transport_utility", dual_credit_cap=CREDIT_CAP,
          credit_source="positive_current_vs_common_speed_ratio_v1",
          roster="balanced_screened_lhs", roster_stream=4, ablations=["partial_energy","risk_sharing","terminal_reach"])


JOINT=dict(version="r6", acquisition="conditional_rank_feasible_improvement",
           evidence="settled_warm_objective_and_pass", prior="uniform_minus_one_one",
           cold="nearest_missing_terminal_margin_conditional_sd")


CBOB=dict(version="r7", acquisition="eicb_signed_margins", beta=BETA,
          cold="unchanged", energy="unchanged", unsupported="unchanged")


BOUNDARY=dict(version="r8", acquisition="grouped_bernoulli_variance",
              groups=["projected_resource","fitted_engineering"], cold="unchanged",
              unsupported="unchanged")


R9=dict(version="r9",dispatch_cap_Wh=CAP_WH,performance_prior="constant_rms_matern52",noise_variance=NOISE,
        acquisition="logistic_standardized_improvement",weights=BOUNDARY["version"],cold="unchanged")


def study(r9=False):
    return dict(SPEC,performance_prior=R9["performance_prior"],acquisition=R9["acquisition"]) if r9 else SPEC


def valid_study(plan):
    if "r9" not in plan:
        return plan["study"]==SPEC
    return (plan["r9"]==R9 and plan["study"]==study(True) and plan.get("boundary")==BOUNDARY
            and plan.get("dispatch_cap_Wh")==R9["dispatch_cap_Wh"]==plan.get("battery_cap_Wh")
            and plan.get("performance_prior")==R9["performance_prior"] and plan["stage"] in ("ablation","external","ablation_new_a1")
            and "cbob" not in plan and "joint" not in plan)


def enable(p, *, joint=False, cbob=False, boundary=False, r9=False):
    boundary=boundary or r9
    modes=(joint or getattr(p,"joint_improvement",False), cbob or getattr(p,"cbob",False),
           boundary or getattr(p,"boundary",False))
    domain.mass.require(sum(modes)<=1,"Choose a single acquisition")
    if p.case=="A" and r9:
        from ra_lsbo.budget import digest
        domain.mass.require(p.revision is None,"Case A uses the fixed payload domain")
        if not getattr(p,"r9",False):
            p.r4=p.r9=p.boundary=True
            p.dispatch_cap_Wh=CAP_WH
            p.schema_id=digest([p.schema_id,"case_a_r9_stored_Wh",SEARCH_RULE,BOUNDARY,R9])
            p.contract_id=digest([p.contract_id,p.schema_id])
        return
    domain.mass.require(p.case=="B" and p.revision==domain.R3,"R5 requires Case B R3 physics")
    if not getattr(p,"r4",False):
        from ra_lsbo.budget import digest
        p.r4=True
        p.schema_id=digest([p.schema_id,SPEC,SEARCH_RULE])
        p.contract_id=digest([p.contract_id,p.schema_id])
    if joint and not getattr(p,"joint_improvement",False):
        from ra_lsbo.budget import digest
        p.joint_improvement=True
        p.schema_id=digest([p.schema_id,JOINT])
        p.contract_id=digest([p.contract_id,p.schema_id])
    if cbob and not getattr(p,"cbob",False):
        from ra_lsbo.budget import digest
        p.cbob=True
        p.schema_id=digest([p.schema_id,CBOB])
        p.contract_id=digest([p.contract_id,p.schema_id])
    if boundary and not getattr(p,"boundary",False):
        from ra_lsbo.budget import digest
        p.boundary=True
        p.schema_id=digest([p.schema_id,BOUNDARY])
        p.contract_id=digest([p.contract_id,p.schema_id])
    if r9 and not getattr(p,"r9",False):
        from ra_lsbo.budget import digest
        p.r9=True
        p.dispatch_cap_Wh=R9["dispatch_cap_Wh"]
        p.schema_id=digest([p.schema_id,R9])
        p.contract_id=digest([p.contract_id,p.schema_id])


def roster(p,seed,index):
    """Independent, predetermined stream for R4. No wing area or payload strata by layout."""
    return domain.roster(p,np.random.SeedSequence([seed,SPEC["roster_stream"]]),index)


def novelty_check(space,observations):
    """Suppress numerical repeats of evaluated points on the same canonical branch."""
    groups={}
    for obs in observations:
        point=obs.candidate
        key=space.branch_key(point.discrete)
        groups.setdefault(key,[]).append(space.unit(point))
    def novel(point):
        prior=groups.get(space.branch_key(point.discrete))
        if not prior:
            return True
        delta=np.abs(np.asarray(prior)-space.unit(point))*space.mask(point.discrete)
        return bool((delta.max(axis=1)>SPEC["duplicate_tolerance"]).all())
    return novel


def credit(row):
    """Bounded utility hypothesis, no retrospective change to constraints or stored energy."""
    f=row["feedback"]
    if (not f["completion"] or f.get("stall_quarantine") or
            row["candidate"]["discrete"]["prop_layout"]!=domain.DUAL or
            row.get("low_speed",{}).get("selected")!="current"):
        return 0.
    m=row["worker_result"]["metrics"]
    common=m["common_powered_lift"]["equivalent_stall_speed_mps"]
    selected=m["simplified_powered_lift"]["equivalent_stall_speed_mps"]
    if not all(math.isfinite(v) and v>0 for v in (common,selected)):
        raise ValueError("Invalid lift evidence")
    return min(CREDIT_CAP,max(0.,common/selected-1.))


def objective(row):
    if row.get("diagnostic_only") or row.get("reward") is not None:
        raise ValueError("Expected a fresh learning row")
    raw=row["kg_per_kWh"]
    if (raw is not None)!=bool(row["feedback"]["completion"]):
        raise ValueError("Missing or fabricated full objective")
    amount=credit(row)
    adjusted=None if raw is None else raw*(1.+amount)
    return dict(row,score=adjusted,reward=dict(fraction=amount,raw=raw,utility=adjusted),
                feedback=dict(row["feedback"],optimization_loss=None if raw is None else -adjusted))


def raw_view(rows):
    return [dict(r,score=r["kg_per_kWh"]) for r in rows]


def decision_fields(proposal, *, joint=False, cbob=False, boundary=False, r9=False):
    """Keep raw forecasts distinct from acquisition inputs and fixed-pool diagnostics."""
    pred=proposal.get("prediction") or {}
    experts=proposal.get("energy_experts") or {}
    trace=proposal.get("risk_audit") or {}
    end=trace.get("cold") or trace.get("final") or {}
    effects=end.get("effects",{})
    extra={}
    if r9 or "r9" in proposal:
        gain=effects.get("objective_shift",{})
        risk=effects.get("all_risk",{})
        extra.update(risk_changed_winner=risk.get("strict_flip"),risk_free_alternative=risk.get("alternative"),
                     objective_log_shift=gain.get("log_value"),objective_flip=gain.get("strict_flip"),
                     ei_alternative=gain.get("alternative"))
    if boundary or "boundary" in proposal:
        gain=effects.get("boundary",{})
        extra.update(boundary_log_gain=gain.get("log_value"), boundary_flip=gain.get("strict_flip"),
                     boundary_alternative=gain.get("alternative"),
                     resource_log_gain=effects.get("resource_bonus",{}).get("log_value"),
                     engineering_log_gain=effects.get("engineering_bonus",{}).get("log_value"))
    if cbob or "cbob" in proposal:
        gain=effects.get("cbob",{})
        extra.update(cbob_log_gain=gain.get("log_value"), cbob_flip=gain.get("strict_flip"),
                     cbob_alternative=gain.get("alternative"))
    if joint or "joint_forecast" in proposal:
        forecast=proposal.get("joint_forecast") or {}
        extra={"joint_"+k:forecast.get(k) for k in ("theta","n","q","log_factor","mean","sd")}
        extra["joint_flip"]=effects.get("joint_dependence",{}).get("strict_flip")
        missing=effects.get("unresolved_novelty",{})
        extra.update(unresolved_log_novelty=missing.get("log_value"),unresolved_flip=missing.get("strict_flip"))
    return dict(**extra,p_energy_projected=pred.get("p_energy_projected"),
                p_reach_projected=pred.get("p_reach_projected"),
                reach_factor=pred.get("reach_factor"),reach_weight=experts.get("reach_weight"),
                energy_implied_reach=experts.get("implied_reach"),energy_base=experts.get("energy_base"),
                verified_prefixes=(proposal.get("engineering_energy_fit") or {}).get("n_prefix"),
                reach_flip=effects.get("completion",{}).get("strict_flip"),
                stall_flip=effects.get("stall_speed",{}).get("strict_flip"))


def sensitivity(rows):
    """Same evaluated designs, no counterfactual search and no extra calls."""
    out=[]
    for fraction in (0.,.5,1.):
        for r in rows:
            if not r["feedback"]["usable"]:
                continue
            v=r["reward"]
            out.append(dict(call_id=r["call_id"],weight=fraction,raw_kg_per_kWh=v["raw"],
                            credit=v["fraction"],utility=v["raw"]*(1.+fraction*v["fraction"])))
    return out
