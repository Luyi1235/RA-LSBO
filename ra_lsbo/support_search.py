"""Opt-in, budget-neutral recovery using observed feasibility only."""
import numpy as np

SEARCH = dict(misses=2, cadence=2, anchors=3, radius=.20, min_radius=.05,
              strategy="alternating_feasible_neighbourhood_v1")


def schedule(history):
    misses=0
    for row in reversed(history):
        if row["feedback"]["usable"]:
            break
        misses+=1
    due=misses>=SEARCH["misses"] and (misses-SEARCH["misses"])%SEARCH["cadence"]==0
    return misses, due and misses<len(history)


class SupportSearch:
    """Use the ordinary acquisition on either the global pool or bounded local branches."""
    def __init__(self, history):
        self.history=history
        self.boxes={}
        self.audit={}

    def pool(self, native, original):
        if len(native.observations)!=len(self.history):
            raise ValueError("Recovery history out of step")
        self.boxes={}
        misses,due=schedule(self.history)
        self.audit=dict(misses=misses,mode="global",original_count=len(original))
        if not due:
            return original
        space=native.space
        observed={r["candidate_id"] for r in self.history if r["feedback"]["usable"]}
        anchors=[o.candidate for o in native.elites() if space.key(o.candidate) in observed][:SEARCH["anchors"]]
        if not anchors:
            raise ValueError("No eligible native incumbent for recovery")
        cycle=(misses-SEARCH["misses"])//SEARCH["cadence"]
        radius=max(SEARCH["min_radius"], SEARCH["radius"]*2.**(-cycle))
        limit=native.settings.proposal_pool_size
        keys=set()
        pool=[]
        for i,c in enumerate(anchors):
            branch=space.branch_key(c.discrete)
            local_radius=radius
            if native.search_phase()=="refinement":
                local_radius=min(radius,native.local_refinement_radius(branch))
            delta=local_radius*space.mask(c.discrete)
            u=space.unit(c)
            lo,hi=np.maximum(0.,u-delta),np.minimum(1.,u+delta)
            self.boxes[branch]=(lo,hi)
            active=np.flatnonzero(delta)
            if not len(active):
                continue
            quota=(limit+i)//len(anchors)
            start=len(pool)
            # Axial moves retain all but one coordinate. Joint moves retain
            # branch identity and allow interactions between active parameters.
            for j in range(4*quota):
                if len(pool)-start>=quota:
                    break
                v=native.rng.uniform(lo,hi)
                if j%2==0:
                    k=active[(j//2)%len(active)]
                    value=v[k]
                    v=u.copy()
                    v[k]=value
                point=space.from_unit(v,c.discrete)
                key=space.key(point)
                if key not in keys and native.accepted(point):
                    keys.add(key)
                    pool.append(point)
        if not pool:
            self.boxes={}
            self.audit.update(mode="empty_neighbourhood")
            return original
        self.audit.update(mode="bounded",radius=radius,anchors=[space.key(c) for c in anchors],
                          bounded_count=len(pool))
        return pool

    def bounds(self, space, candidate, active, lo, hi):
        if not self.boxes:
            return lo,hi
        a,b=self.boxes[space.branch_key(candidate.discrete)]
        return np.maximum(lo,a[active]),np.minimum(hi,b[active])

    def verify(self,space,point):
        if self.boxes:
            lo,hi=self.boxes[space.branch_key(point.discrete)]
            u=space.unit(point)
            if np.any(u<lo-1e-9) or np.any(u>hi+1e-9):
                raise ValueError("Local optimization escaped the recovery region")
