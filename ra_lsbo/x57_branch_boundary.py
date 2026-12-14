"""Case A branch comparisons on common continuous designs. No physical queries here."""
import numpy as np
from scipy.special import log_ndtr
import torch

from .x57_residual import RiskPolicy, STALL

BETA = 1.
STEPS = 5


def opportunity(joint, z):
    """Leave all other log factors intact. Not a physical feasibility test."""
    if not (np.isfinite(joint).all() and np.isfinite(z).all()):
        raise ValueError("Invalid branch posterior")
    return np.where(z >= -BETA, joint-log_ndtr(z), -np.inf)


def transfer(space, base, anchor):
    common = (space.mask(base.discrete) > 0) & (space.mask(anchor.discrete) > 0)
    unit = np.where(common, space.unit(anchor), space.unit(base))
    return space.from_unit(unit, base.discrete)


def statistics(fitted, rep, points, joint=True):
    raw = fitted.native.native
    gp, cut = raw.constraints[STALL]
    values, z = [], []
    for i in range(0, len(points), 128):
        x = rep.features(points[i:i+128])
        post = gp.posterior(((x-raw.offset)/raw.scale).unsqueeze(-2))
        z.extend(((cut-post.mean)/post.variance.clamp_min(1.e-12).sqrt()).reshape(-1).tolist())
        if joint:
            values.extend(fitted.score(x).reshape(-1).tolist())
    return np.asarray(values), np.asarray(z)


def bisect(space, brackets, evaluate):
    """Brackets are oriented from predicted feasible to predicted infeasible."""
    for _ in range(STEPS):
        mids = [space.from_unit((space.unit(a)+space.unit(b))/2, a.discrete) for a,b in brackets]
        z = evaluate(mids)
        if len(z) != len(mids) or not np.isfinite(z).all():
            raise ValueError("Invalid boundary prediction")
        brackets = [(m,b) if v >= 0 else (a,m) for (a,b),m,v in zip(brackets,mids,z)]
    return [c for pair in brackets for c in pair]


class BranchPolicy(RiskPolicy):
    def __init__(self, space, quota, optimistic):
        super().__init__(space, True, quota)
        self.optimistic = optimistic

    @torch.no_grad()
    def expand_profile(self, native, candidates, keys, fitted, rep):
        space = self.space
        elites = native.elites()
        if not elites or STALL not in fitted.native.native.constraints:
            return
        exact = [o for o in native.observations if o.result.has_objective()]
        anchors = [elites[0].candidate, min(exact, key=lambda o:o.result.objective).candidate]
        scores, z = statistics(fitted, rep, candidates)
        opportunity(scores, z)  # check posterior
        leaders = {}
        for i in np.argsort(-scores, kind="stable"):
            leaders.setdefault(space.branch_key(candidates[i].discrete), i)
        trace = self.audit["profile"] = dict(base_count=len(candidates), branches=len(leaders),
                  anchors=[space.key(a) for a in anchors], base_winner=space.key(candidates[np.argmax(scores)]))
        # One segment per distinct leader / projected anchor. Only screened points enter the fit-free scan.
        seen = set(keys)
        points, segments = [], []
        for i in leaders.values():
            c = candidates[i]
            ends = set()
            for a in anchors:
                end = transfer(space, c, a)
                key = space.key(end)
                if key in ends or key == space.key(c):
                    continue
                ends.add(key)
                u, v = space.unit(c), space.unit(end)
                line = []
                for j in range(1,5):
                    t = space.from_unit(u+(v-u)*(j/4), c.discrete)
                    k = space.key(t)
                    if k not in seen and native.accepted(t):
                        seen.add(k)
                        line.append(len(points))
                        points.append(t)
                segments.append((i,line))
        def margins(pts):
            return statistics(fitted,rep,pts,False)[1]
        zz = margins(points)
        brackets = []
        for i,line in segments:
            prev, side = candidates[i], z[i] >= 0
            for j in line:
                if (zz[j] >= 0) != side:
                    brackets.append((prev,points[j]) if side else (points[j],prev))
                prev, side = points[j], zz[j] >= 0
        n = len(points)
        if brackets:
            for c in bisect(space,brackets,margins):
                k = space.key(c)
                if k not in seen and native.accepted(c):
                    points.append(c)
                    seen.add(k)
        joint, extra_z = statistics(fitted,rep,points)
        # Same bank in both arms. Retain the two profile maxima per branch (often identical).
        keep = set()
        for values in (joint, opportunity(joint,extra_z)):
            found = set()
            for i in np.argsort(-values, kind="stable"):
                b = space.branch_key(points[i].discrete)
                if b not in found and np.isfinite(values[i]):
                    found.add(b)
                    keep.add(i)
        added = {}
        for i in sorted(keep):
            c = points[i]
            key = space.key(c)
            candidates.append(c)
            keys.add(key)
            added[key] = "transfer" if i < n else "boundary"
        trace.update(scanned=n, brackets=len(brackets), boundary_points=len(points)-n, added=len(added))
        self.origin = added

    @torch.no_grad()
    def performance(self, stage, candidates, scores, fitted, rep, branches=None):
        super().performance(stage,candidates,scores,fitted,rep,branches)
        profile = self.audit.get("profile")
        if profile is None:
            return
        record = self.audit[stage]
        if stage == "raw":
            _, z = statistics(fitted,rep,candidates,False)
            optimistic = opportunity(scores.reshape(-1),z)
            keys = [self.space.branch_key(c.discrete) for c in candidates]
            enough = len({b for b,v in zip(keys,optimistic) if np.isfinite(v)}) >= self.quota
            shortlist = branches(optimistic) if enough else record["local_branches"]
            actual = shortlist
            profile.update(joint_slots=record["local_branches"], optimistic_slots=shortlist,
                           actual_slots=actual, insufficient=not enough, raw_count=len(candidates),
                           different_slots=set(shortlist)!=set(record["local_branches"]),
                           joint_winner=record["winner"])
            # This array controls only local starts. The native optimizer recomputes all scores afterwards.
            if enough:
                scores[:] = optimistic.reshape(scores.shape)
            profile["starts"] = [self.space.key(candidates[next(i for i in np.argsort(-scores)
                                      if keys[i] == b)]) for b in actual]
        elif stage == "final":
            _, z = statistics(fitted, rep, candidates, False)
            joint = scores.reshape(-1).copy()
            alternative = opportunity(joint,z)
            j = int(np.argmax(joint))
            ok = np.isfinite(alternative).any()
            k = int(np.argmax(alternative)) if ok else j
            i = k if self.optimistic else j
            if self.optimistic and ok:
                scores[:] = alternative.reshape(scores.shape)
            def detail(index):
                return dict(candidate_id=self.space.key(candidates[index]), z=float(z[index]),
                            log_joint=float(joint[index]), log_without_stall=float(joint[index]-log_ndtr(z[index])),
                            branch=self.space.branch_key(candidates[index].discrete))
            self.audit[stage] = dict(winner=self.space.key(candidates[i]), joint_reference=record,
                  selected=detail(i), joint_choice=detail(j), optimistic_choice=detail(k),
                  different_choice=k!=j, different_branch=candidates[k].discrete!=candidates[j].discrete,
                  mode="optimistic" if self.optimistic and ok else "joint", empty_band=not bool(ok))
            profile["origin"] = ("local" if i >= profile["raw_count"] else
                                 self.origin.get(self.space.key(candidates[i]),"original"))
            profile["selected_branch"] = self.space.branch_key(candidates[i].discrete)
            profile["selected_outside_joint_slots"] = profile["selected_branch"] not in profile["joint_slots"]
