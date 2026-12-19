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
    def __init__(self, history, *, axial_escape=False):
        self.history=history
        self.axial_escape=axial_escape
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
        escape=self.axial_escape and native.search_phase()!="refinement"
        self.escapes=set()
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
                    # Cycle all active coordinates on the same footing. A single
                    # coordinate may move globally, with all others at the anchor.
                    value=native.rng.random() if escape else v[k]
                    v=u.copy()
                    v[k]=value
                point=space.from_unit(v,c.discrete)
                key=space.key(point)
                if key not in keys and native.accepted(point):
                    keys.add(key)
                    pool.append(point)
                    if escape and (np.any(v<lo) or np.any(v>hi)):
                        self.escapes.add(key)
        if not pool:
            self.boxes={}
            self.audit.update(mode="empty_neighbourhood")
            return original
        self.audit.update(mode="bounded",radius=radius,anchors=[space.key(c) for c in anchors],
                          bounded_count=len(pool))
        if self.axial_escape:
            self.audit.update(axial_candidates=len(self.escapes),free_axes=[])
        return pool

    def bounds(self, space, candidate, active, lo, hi):
        if not self.boxes:
            return lo,hi
        a,b=self.boxes[space.branch_key(candidate.discrete)]
        if self.axial_escape and space.key(candidate) in self.escapes:
            u=space.unit(candidate)
            outside=np.flatnonzero((u<a-1e-10)|(u>b+1e-10))
            if len(outside)>1:
                raise ValueError("Expected a single axial move")
            a,b=a.copy(),b.copy()
            a[outside],b[outside]=0.,1.
            self.audit["free_axes"].extend(space.continuous[k].name for k in outside)
        return np.maximum(lo,a[active]),np.minimum(hi,b[active])

    def verify(self,space,point):
        if self.boxes:
            lo,hi=self.boxes[space.branch_key(point.discrete)]
            u=space.unit(point)
            outside=np.flatnonzero((u<lo-1e-9)|(u>hi+1e-9))
            if len(outside)==1 and self.axial_escape and self.escapes:
                self.audit["escaped_axis"]=space.continuous[outside[0]].name
            elif len(outside):
                raise ValueError("Local optimization escaped the recovery region")
