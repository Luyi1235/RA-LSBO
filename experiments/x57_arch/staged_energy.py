"""Translate the verified mission ledger into the generic resource model."""
import math

import torch
from experiments.x57_case_b_sharing.adapter import BranchMap
from ra_lsbo.risk_core.staged import PrefixGP, calibration, shifted, fuse
from ra_lsbo.x57_energy_stop import CAP_WH, DISPATCH_WH, MISSION_SEGMENTS, STATUS, prefix_energy, verified_stop
from ra_lsbo.x57_cold_risk import _kernel
from ra_lsbo.x57_cold_sampling import risk_coordinates
from ra_lsbo.x57_response_energy import evidence
from .policies import ARMS, COMPLETE, require


def increments(row,partial):
    cap=row.get("dispatch_cap_Wh")
    require(cap in (DISPATCH_WH,CAP_WH),"Wrong dispatch limit")
    f=row["feedback"]
    if f["completion"] is not True:
        if not partial or f["outcome"]!=STATUS:
            return None
        cut=verified_stop(row["worker_result"])
        require(cut and cut["terminal_energy_cap_Wh"]==cap,"Unaudited crossing")
    metrics=row["worker_result"]["metrics"]
    if f["completion"] is True:
        require(evidence(row)[0].kind=="exact","Terminal budget mismatch")
    elif (metrics.get("mission_profile") or {}).get("cruise_distance_nmi")!=47.5:
        return None
    _,prefix=prefix_energy(metrics["mission_solver_segments"])
    return [s["terminal_energy_Wh"]/cap for s in prefix]


class Energy:
    """One likelihood for complete and partial runs. No hand-selected coordinates."""
    def __init__(self,rep,candidates,history,seed,bounds,arm):
        require(len(history)==len(candidates),"Mismatched design history")
        caps={r.get("dispatch_cap_Wh") for r in history}
        require(len(caps)==1 and caps.issubset({DISPATCH_WH,CAP_WH}),"Mixed or missing dispatch budgets")
        self.cap=caps.pop()
        self.branch_only=local=arm==ARMS[2]
        self.partial=arm not in (ARMS[1],COMPLETE)
        self.off=arm==ARMS[3]
        self.bounds=bounds
        self.router=BranchMap(rep,bounds)
        self.axes=len(rep.space.continuous)
        configs=rep.space.configurations()
        self.tags=torch.tensor([risk_coordinates(d,i) for i,d in enumerate(configs)],dtype=torch.double)
        self.models={}
        self.events={}
        x=(rep.features(candidates)-bounds[0])/bounds[1]
        keys=self.router.index(x)
        require(keys.tolist()==[self.router.ids[rep.space.branch_key(c.discrete)] for c in candidates],
                "Mismatched resource branch")
        groups=keys if local else torch.zeros_like(keys)
        paths=[increments(r,self.partial) for r in history]
        for key in groups.unique().tolist():
            items=torch.nonzero(groups==key,as_tuple=True)[0].tolist()
            keep=[i for i in items if paths[i] is not None]
            xx=torch.cat([x[keep],self.tags[keys[keep]]],dim=-1)
            self.models[key]=PrefixGP(xx,[paths[i] for i in keep],len(MISSION_SEGMENTS),self.kernel)
            records=[]
            for i in items:
                r=history[i]
                log=r.get("proposal",{}).get("energy_experts")
                f=r["feedback"]
                if not log or (not f["completion"] and f["outcome"]!=STATUS):
                    continue
                if not f["completion"]:
                    require(verified_stop(r["worker_result"]) is not None,"Unverified event")
                arrived=float(f["completion"] is True)
                passed=float(arrived and f["constraints"]["usable_energy"]<=0.)
                records.append((log["energy_base"],passed,log.get("implied_reach"),
                                None if self.off else log.get("reach_base"),arrived))
            self.events[key]=calibration(records)

    def kernel(self,x,y):
        return _kernel(x,y,.5,self.branch_only,axes=self.axes)

    def forecast(self,features):
        shape=features.shape[:-1]
        flat=((features-self.bounds[0])/self.bounds[1]).reshape(-1,features.shape[-1])
        ids=self.router.index(flat)
        xx=torch.cat([flat,self.tags[ids]],dim=-1)
        groups=ids if self.branch_only else torch.zeros_like(ids)
        pe=pr=flat[:,0]*0.-math.log(2.)
        be=br=torch.zeros_like(pe)
        weight=be+.5
        for key in groups.unique().tolist():
            if key not in self.models:
                continue
            ix=torch.nonzero(groups==key,as_tuple=True)[0]
            a,b=self.models[key].logs(xx[ix])
            pe=pe.index_copy(0,ix,a)
            pr=pr.index_copy(0,ix,b)
            u,v,w=self.events[key]
            be=be.index_fill(0,ix,u)
            br=br.index_fill(0,ix,v)
            weight=weight.index_fill(0,ix,w)
        return tuple(t.reshape(shape) for t in (pe,pr,be,br,weight))

    def supported(self, features):
        """Does this query's energy regression have a complete training path?"""
        if not self.branch_only:
            return torch.full(features.shape[:-1], self.models[0].n_complete > 0,
                              dtype=torch.bool, device=features.device)
        z = (features-self.bounds[0])/self.bounds[1]
        ids = self.router.index(z.reshape(-1,z.shape[-1]))
        observed = torch.zeros_like(ids, dtype=torch.bool)
        for key, model in self.models.items():
            if model.n_complete:
                observed |= ids == key
        return observed.reshape(features.shape[:-1])

    def log_probability(self,x):
        pe,_,bias,_,_=self.forecast(x)
        return shifted(pe,bias)

    def joint(self,x,raw):
        pe,pg,bias,rb,w=self.forecast(x)
        energy,implied=shifted(pe,bias),shifted(pg,bias)
        reach=shifted(raw,rb)
        joint,pooled=fuse(energy,implied,reach,w)
        return joint,pooled,energy,reach

    def audit(self):
        return dict(mode="verified_prefix_gp",dispatch_cap_Wh=self.cap,axes=self.axes,
                    branch_only=self.branch_only,complete_only=not self.partial,
                    n_complete=sum(v.n_complete for v in self.models.values()),
                    n_prefix=sum(v.n_prefix for v in self.models.values()))

    @torch.no_grad()
    def record(self,x):
        pe,pg,bias,rb,w=self.forecast(x)
        return dict(energy_base=pe.exp().item(),implied_reach=None if self.off else pg.exp().item(),
                    energy_bias=bias.item(),reach_bias=None if self.off else rb.item(),
                    reach_base=None,reach_weight=None if self.off else w.item())
