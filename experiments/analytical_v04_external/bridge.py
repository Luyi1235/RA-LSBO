"""A normalized, mixed, conditionally active interface to the locked analytical model."""
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from itertools import islice
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("V04_ROOT", HERE.parents[1]/"results/r9-final/analytical-v04")).resolve()
MANIFEST = "95535cdbd135002c170dbacfde8a9bda41ab2d43081dc38d4c71b957d197726f"
STATUS = "energy_stop"
SEEDS = tuple(range(530001, 530021))
sys.path.insert(0, str(ROOT))
from domain import screen, model
from baseline import RANGES, LIMIT


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def violations(checks):
    return [k for k,v in checks.items() if not np.isfinite(v) or v > 0]


@dataclass
class Candidate:
    continuous: dict
    discrete: dict

    def to_dict(self):
        return asdict(self)


class Problem:
    case = "analytic"
    contract_id = MANIFEST
    candidate_class = Candidate
    required_constraints = ("usable_energy",)
    analytical_constraints = ()
    allow_unknown_constraint_evidence = True

    def __init__(self):
        self.space = self.problem = self
        self.discrete = [NS(name=k, values=tuple(range(n)), default=0, kind="nominal", active_when={})
                         for k,n in zip(("section","flap","winglet","propulsion"), (5,3,2,5))]
        conditions = {6: {"propulsion": (2,3,4)}, 7: {"flap": (1,2)}, 8: {"winglet": (1,)}}
        self.continuous = [NS(name=k, bounds=(0.,1.), default=.5, active_when=conditions.get(i,{}))
                           for i,k in enumerate(RANGES)]
        self.checks = 0

    def verify_frozen(self):
        require(hashlib.sha256((ROOT/"SHA256SUMS").read_bytes()).hexdigest() == MANIFEST, "Wrong archive")

    def active(self, var, ds):
        return all(ds[k] in levels for k,levels in var.active_when.items())

    def indices(self, ds):
        return [v.values.index(ds[v.name]) for v in self.discrete]

    def from_indices(self, indices):
        return {v.name: v.values[i] for v,i in zip(self.discrete, indices, strict=True)}

    def unit(self, point):
        return np.array([point.continuous[v.name] for v in self.continuous])

    def from_unit(self, u, ds):
        u = np.asarray(u, dtype=float)
        require(u.shape == (12,) and np.all((u>=0)&(u<=1)), "Outside unit domain")
        cs = {v.name:min(float(x),float(np.nextafter(1.,0.))) if self.active(v,ds) else v.default
              for v,x in zip(self.continuous,u)}
        return Candidate(cs,self.from_indices(self.indices(ds)))

    def canonical(self, c):
        if isinstance(c,dict):
            return self.canonical(Candidate(**c)).to_dict()
        return self.from_unit(self.unit(c),c.discrete)

    def key(self, c):
        return digest(self.canonical(c).to_dict())

    def vector(self, point):
        c = self.canonical(Candidate(**point))
        return np.r_[self.unit(c), [(i+.5)/len(v.values) for i,v in zip(self.indices(c.discrete),self.discrete)]]

    def decode(self, vector):
        x = np.asarray(vector)
        require(x.shape==(16,) and np.all((x>=0)&(x<1)), "Invalid physical input")
        ds = self.from_indices((x[12:]*[5,3,2,5]).astype(int))
        return self.from_unit(x[:12],ds).to_dict()

    def precheck(self, c):
        self.checks += 1
        x = self.vector(c if isinstance(c,dict) else c.to_dict())
        return {"engineering": float(not screen(x[None,:])[0])}

    def sample(self, rng):
        from baselines import build
        return build(self, rng)


def verified_stop(r):
    e = r["observed_kwh"]
    return (r["status"]==STATUS and not r["complete"] and not r["feasible"] and
            r["minutes"] is None and r["final_kwh"] is None and e>LIMIT and
            r["margin_upper_kwh"]==LIMIT-e and math.isclose(sum(r["energy_increments_kwh"]),e))


def project(p, seed, arm, raw):
    n, done, ok, loss = raw["n"], raw["complete"], raw["feasible"], raw["minutes"]
    point = p.decode(raw["x"])
    checks = p.precheck(point)
    require(not violations(checks) and raw["family"]==model.FAMILIES[point["discrete"]["propulsion"]],
            "Bad screening or layout")
    if done:
        g = (raw["final_kwh"]-LIMIT)/LIMIT
        require(math.isfinite(loss) and loss>0 and math.isfinite(g) and ok==(g<=0)
                and raw["status"]==("feasible" if ok else "complete_over")
                and raw["final_kwh"]==raw["observed_kwh"], "Inconsistent mission")
    else:
        require(verified_stop(raw), "Unverified termination")
        g = None
    feedback = dict(outcome=raw["status"], completion=done, usable=ok, optimization_loss=loss,
                    objective_kind="exact" if done else "missing", constraints={"usable_energy":g},
                    constraint_kinds={"usable_energy":"exact" if done else "interval"},
                    known_constraint_violations=[] if ok else ["usable_energy"])
    return dict(candidate=point, candidate_id=digest(point), seed=seed, arm=arm, evaluation=n,
                online=max(n-8,0), score=-loss if done else None, event="settled", charged=True,
                call_id=f"{seed}-{arm}-{n}", feedback=feedback, worker_result=raw, precheck=checks)


def initial(p, seed):
    require(seed in SEEDS, "Unregistered seed")
    design = json.loads((ROOT/"initial.json").read_text())[str(seed)]
    with (ROOT/f"logs/{seed}-RA.jsonl").open() as f:
        start = [json.loads(line) for line in islice(f,8)]
    require(len(start)==8 and all((r["n"],r["x"],r["sobol_index"]) ==
            (i+1,design["x"][i],design["index"][i]) for i,r in enumerate(start)), "N8 mismatch")
    rows = [project(p,seed,"shared",r) for r in start]
    require(len({r["candidate_id"] for r in rows})==8, "Duplicate in N8")
    return rows
