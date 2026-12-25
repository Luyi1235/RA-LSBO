"""Analytical pilot. Reuse R9 components with a finite candidate set."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from domain import *
import torch,math,sys,time,itertools,multiprocessing as mp
from types import SimpleNamespace as NS
from scipy.special import log_ndtr
from core.encoder import StructuredRepresentation,EncoderSettings
from core.staged import PrefixGP,calibration,fuse,shifted,EPS
from core.reach import _kernel,group_divisors,X57TimingGP,BranchTimingGP
from core.observations import OutputObservation
from core.mixed_gp import MixedGPSettings
from core.objective import fit_objective,log_gain
from core.boundary import log_bonus
torch.set_num_threads(1)
class Space:
    continuous=range(12)
    discrete=[NS(name=name,values=list(range(n)),kind='nominal',active_when={})
              for name,n in zip(('section','flap','winglet','propulsion'),(5,3,2,5))]
    def configurations(self):return list(itertools.product(*(v.values for v in self.discrete)))
    def indices(self,d):return d

def encode(rep,points):
    t=tags(points)
    air,fl,wl,f=t.T
    mask=np.ones((len(t),12))
    mask[:,6]=f>=2;mask[:,7]=fl>0;mask[:,8]=wl
    branch=((air*3+fl)*2+wl)*5+f
    meta=np.column_stack([np.where(f>=2,f/2.,0.),np.minimum(f,2),branch])
    with torch.no_grad():
        z=rep.model.encode(rep.grammar)[0]
        z=(z-z.amin(0))/(z.amax(0)-z.amin(0)).clamp_min(1.e-8)
    return torch.as_tensor(np.c_[points[:,:12]*mask,mask,z[branch].numpy(),meta]),branch
def pool(seed,n,h):
    rng=np.random.default_rng([seed,n,470])
    a=rng.random((CFG['global']+CFG['local'],16))
    eligible=[r for r in h if r['feasible']]
    if eligible:
        center=np.array(min(eligible,key=lambda r:r['minutes'])['x'])
        loc=a[CFG['global']:]
        vals=center[:12]+rng.normal(size=(len(loc),12))*CFG['local_sigma']
        loc[:,:12]=1.-np.abs((vals%2)-1.)
        loc[:,12:]=np.where(rng.random((len(loc),4))<.25,loc[:,12:],center[12:])
    keep=screen(a)
    return a[keep],len(a)
def risk(x,branch,h,local,seed):
    n=len(h);q=x[n:]
    out=torch.full((len(q),4),.5,dtype=torch.double)
    out[:,3]=math.log(.5)
    support=np.zeros(len(q),bool)
    # All GP likelihoods and calibration updates are restricted to the same
    # canonical discrete branch for A2, even when samples share a layout.
    groups=branch if local else np.zeros_like(branch)
    for key in np.unique(groups[:n]):
        ii=np.flatnonzero(groups[:n]==key);jj=np.flatnonzero(groups[n:]==key)
        if not len(jj):continue
        hist=[h[i] for i in ii]
        train=x[ii];query=q[jj]
        gp=PrefixGP(train,[np.array(r['energy_increments_kwh'])/model.LIMIT for r in hist],10,
                    lambda a,b:_kernel(a,b,.5,local,axes=12))
        pe,pr=gp.logs(query)
        support[jj]=gp.n_complete>0
        ev=[OutputObservation('interval',str(r['n']),**({'upper':0.,'upper_inclusive':False}
              if r['complete'] else {'lower':0.})) for r in hist]
        div=group_divisors(x.shape[1]-3,12,.4,1.5)*.5
        fit=(BranchTimingGP if local else X57TimingGP)(train.numpy(),ev,seed=seed,
             settings=MixedGPSettings(length_scale=tuple(div.tolist()+[1.]*3),stable_tail_moments=True))
        if not fit.diagnostics['converged']:raise ArithmeticError('EP failed')
        res=fit.predict(query.numpy())
        br=torch.as_tensor(log_ndtr(-res['mean']/np.sqrt(np.maximum(res['variance'],1e-14)))).clamp(math.log(EPS),math.log1p(-EPS))
        prior=[(r['prior'][0],r['feasible'],r['prior'][1],r['prior'][2],r['complete']) for r in hist if 'prior' in r]
        b,c,w=calibration(prior)
        b,c=pe.new_tensor(b),pe.new_tensor(c)
        joint,_=fuse(shifted(pe,b),shifted(pr,b),shifted(br,c),w)
        out[jj]=torch.stack([pe.exp(),pr.exp(),br.exp(),joint],1)
    return out,support

def ask(rep,h,seed,arm):
    n=len(h)
    a,screened=pool(seed,n,h)
    learned=[r for r in h if r['complete'] or arm!='A1']
    complete=[r for r in learned if r['complete']]
    if n%CFG['encoder_refresh']==0:
        obs=[NS(candidate=NS(discrete=d),result=NS(objective=r['minutes'],has_objective=lambda:True))
             for d,r in zip(tags(np.array([r['x'] for r in complete]).reshape(-1,16)),complete)]
        rep.fit(obs,incremental=bool(rep.version))
    points=np.vstack([np.array([r['x'] for r in learned]).reshape(-1,16),a])
    x,branch=encode(rep,points)
    forecast,support=risk(x,branch,learned,arm=='A2',seed)
    resource=forecast[:,3]
    q=x[len(learned):,:-3]
    good=[r['minutes'] for r in complete if r['feasible']]
    warm=len(complete)>=3 and len(good)>0
    with torch.no_grad():
        if warm:
            ii=[i for i,r in enumerate(learned) if r['complete']]
            y=-x.new_tensor([r['minutes'] for r in complete])
            sd=y.std().clamp_min(1.e-8)
            gp=fit_objective(x[ii,:-3],((y-y.mean())/sd)[:,None])
            post=gp.posterior(q)
            gain=log_gain(post.mean[:,0],post.variance[:,0].clamp_min(1.e-12).sqrt(),(-min(good)-y.mean())/sd)
        else:
            # Geometry-only space filling before three completed observations.
            gain=torch.log(torch.cdist(q,x[:len(learned),:-3]).amin(1).clamp_min(1e-8)) if learned else torch.zeros(len(q))
        applied=resource+(torch.as_tensor(support)*log_bonus(resource) if warm else 0.)
        if arm=='A3':applied=torch.zeros_like(applied)
        scores=gain+applied
        assert torch.isfinite(scores).all()
        j=int(scores.argmax())
        return a[j],dict(prior=forecast[j,:3].tolist(),predicted_pass=float(resource[j].exp()),
            applied_log_risk=float(applied[j]),warm=warm,learning_n=len(learned),complete_n=len(complete),
            screened=screened,accepted=len(a),index=j)
def worker(seed):
    torch.manual_seed(seed)
    a,ix=init(seed)
    h=[dict(n=k+1,**call(x),sobol_index=int(ix[k])) for k,x in enumerate(a[:8])]
    for arm in CFG['arms']:
        rep=StructuredRepresentation(Space(),EncoderSettings(joint_view='latent'),seed)
        log=h.copy()
        with open(ROOT/'logs'/f'{seed}-{arm}.jsonl','w') as f:
            for r in log:print(json.dumps(r,allow_nan=False),file=f)
            for n in range(CFG['n0'],max(CFG['checkpoints'])):
                if arm=='Sobol':x,info=a[n],dict(sobol_index=int(ix[n]))
                else:x,info=ask(rep,log,seed,arm)
                r=dict(n=n+1,**call(x),**info)
                log.append(r)
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
        print(seed,arm,len(log),flush=True)
if __name__=='__main__':
    import botorch
    with mp.get_context('fork').Pool(6) as p:p.map(worker,CFG['seeds'])
