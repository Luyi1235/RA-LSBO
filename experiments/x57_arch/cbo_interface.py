"""R9 observation and domain bridge. No engineering callback in the optimizers."""
import math
import numpy as np
from experiments.x57_arch.kpls_protocol import MAX_ASKS, fallback_seed
from experiments.x57_five_method_paper.baselines import Baseline
from experiments.x57_case_b_formal.model import require
from ra_lsbo.budget import digest
from ra_lsbo.x57_energy_stop import STATUS, verified_stop

ARMS = ("cbob", "becbo")
TIMEOUT = 3600
LABELS = ("soc", "stall_speed", "structure", "usable_energy", "battery_current", "battery_voltage")


def encode(p, point):
    c = p.candidate_class(**point)
    levels = [(i+.5)/len(v.values) for i,v in zip(p.space.indices(c.discrete),p.space.discrete)]
    return levels+p.space.unit(c).tolist()


def decode(p, u):
    ds = p.space.discrete
    require(len(u)==len(ds)+len(p.space.continuous) and all(0<=v<=1 for v in u), "Outside unit box")
    indices = [min(int(v*len(d.values)),len(d.values)-1) for d,v in zip(ds,u)]
    return p.space.from_unit(u[len(ds):], p.space.from_indices(indices))


def observation(p, r):
    f = r["feedback"]
    require(set(p.required_constraints)-set(p.analytical_constraints)==set(LABELS),
            "Unexpected engineering constraints")
    g, signs = [], []
    for name in LABELS:
        kind = f["constraint_kinds"][name]
        value = f["constraints"][name] if kind=="exact" else None
        require(kind!="exact" or math.isfinite(value), "Invalid exact margin")
        # Only certified energy termination is a one-sided positive constraint here.
        censored = name=="usable_energy" and f["outcome"]==STATUS
        if censored:
            require(kind=="interval" and verified_stop(r["worker_result"])
                    and name in f["known_constraint_violations"], "Unverified energy cut")
        g.append(value)
        signs.append(censored)
    usable = bool(f["usable"])
    require(usable == all(v is not None and v<=0 for v in g), "Feasibility/label discrepancy")
    loss = f["optimization_loss"] if usable else None
    require(not usable or (f["completion"] and math.isfinite(loss) and loss==-r["score"]),
            "Invalid R9 performance")
    return dict(x=encode(p,r["candidate"]), loss=loss, g=g, violation_only=signs)


def cold_reason(arm, data):
    values = {r["loss"] for r in data if r["loss"] is not None}
    if not values:
        return "no_feasible"
    if arm=="cbob" and len(values)<2:
        return "zero_objective_std"
    return None


def choose(p, seed, arm, history, exchange):
    n = len(history)+1
    require(arm in ARMS and 9<=n<=64, "Forbidden slot")
    seen = {r["candidate_id"] for r in history}
    require(len(seen)==n-1 and all(r["seed"]==seed and r["arm"]==("shared" if i<=8 else arm)
            and r["evaluation"]==i for i,r in enumerate(history,1)), "Foreign or repeated row")
    data = [observation(p,r) for r in history]
    reason = cold_reason(arm,data)
    refused, internal_random = [], []
    native = 0
    accepted = None
    fallback = None
    if not reason:
        for native in range(1, MAX_ASKS+1):
            reply = exchange({"rows":data} if native==1 else {"retry":True}, n)
            if reply["internal_random"]:
                require(arm=="becbo", "Unexpected internal fallback")
                internal_random.append(native)
            c = decode(p,reply["u"])
            key = p.space.key(c)
            point = c.to_dict()
            if key not in seen and max(p.precheck(point).values())<=0:
                accepted = reply["u"]
                break
            refused.append(dict(id=key, u=reply["u"], reason="duplicate" if key in seen else "precheck"))
        else:
            reason = "native_limit"
    if reason:
        point, key, fallback = random_draw(p,seed,n,seen)
    require(key not in seen and max(p.precheck(point).values())<=0, "Failed final gate")
    audit = dict(arm=arm, charged_before=n-1, candidate_id=key, inputs=digest(data),
                 n_objectives=sum(r["loss"] is not None for r in data),
                 n_labels=[sum(r["g"][j] is not None or r["violation_only"][j] for r in data)
                           for j in range(len(LABELS))],
                 internal_random=internal_random, native_asks=native, accepted=accepted, refused=refused, fallback_reason=reason, fallback=fallback)
    return dict(candidate=point, phase=arm, proposal=audit)


def random_draw(p,seed,n,seen):
    sampler = Baseline(p,seed,[],seen,genetic=False)
    stream = fallback_seed(p.case,seed,n)
    sampler.rng = np.random.default_rng(np.random.SeedSequence(stream))
    draw = sampler.propose(1)[0]
    point, key = draw["candidate"], draw["candidate_id"]
    fallback = dict(stream=stream, **draw["proposal"])
    return point, key, fallback
