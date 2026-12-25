"""Scalar fast path for the two half-normal EP moments. No ranking change."""
import sys
from study import *
from scipy.special import ndtr,log_ndtr,log1p
from core import mixed_gp as ep
from pathlib import Path
original=ep._truncated_moments
def moments(a,b,stable_tail=False):
    if np.isneginf(a) and np.isfinite(b):
        sign,t=-1.,b
    elif np.isposinf(b) and np.isfinite(a):
        sign,t=1.,-a
    else:
        return original(a,b,stable_tail)
    if t<=-8.:return original(a,b,stable_tail)
    lm=log_ndtr(t) if t<=0 else log1p(-ndtr(-t))
    den=np.exp(-t*t/2.-.5*np.log(2*np.pi)-lm)
    var=1.-(t+den)*den
    if var<=0:return original(a,b,stable_tail)
    return float(sign*den),float(var)
def validate():
    domain=np.r_[np.linspace(-10,10,301),0.,1e-10,-1e-10]
    err=max(abs(x-y) for u in domain for a,b in ((-np.inf,u),(u,np.inf))
            for x,y in zip(moments(a,b,True),original(a,b,True)))
    assert err<1e-11
    print('Max absolute EP moment difference:',err,flush=True)
if __name__=='__main__':
    import botorch
    validate()
    ep._truncated_moments=moments
    mode=sys.argv[1]
    assert mode in ('paired','recheck','base')
    seeds=OLD if mode=='recheck' else NEW if mode=='base' else OLD+NEW
    Path(mode).mkdir(exist_ok=True)
    with mp.get_context('fork').Pool(5) as p:p.map(run,[(s,a,mode) for s in seeds for a in ['RA','A2']],chunksize=1)
