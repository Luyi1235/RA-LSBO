"""Resource risk for additive, nonnegative sequential evaluations.

Inputs are verified, ordered increments in units of the available budget.
The regression likelihood never creates a terminal observation for a cut.
"""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
import torch

EPS = 1.e-6


def intercept(records):
    """Penalized logistic intercept on previously settled, one-step forecasts."""
    if not records:
        return 0.
    p,y=np.asarray(records,dtype=float).T
    base=logit(np.clip(p,EPS,1.-EPS))
    return brentq(lambda b: (y-expit(base+b)).sum()-b,-len(p),len(p))


def shifted(lp,b):
    return (lp+b-torch.log1p(lp.exp()*torch.expm1(b))).clamp_max(0.)


def fuse(pass_log, implied_log, binary_log, weight):
    """Replace the probability of reaching the last stage, keeping P(pass|reach).

    Take the logarithmic pool of two Bernoulli forecasts. The evidence need
    not be independent. The caller learns the pool weight on arrival labels.
    """
    def odds(lp):
        return lp-torch.log(-torch.expm1(lp))
    if not torch.is_tensor(weight):
        weight=pass_log.new_tensor(weight)
    pooled=torch.nn.functional.logsigmoid((1-weight)*odds(implied_log)+weight*odds(binary_log))
    return pass_log-implied_log+pooled, pooled


def calibration(events):
    """Inputs (pass forecast, pass label, implied arrival, binary arrival, arrived).

    Complete-only controls may still observe *that* a run was cut. With no
    binary head, no arrival term is trained or added to the acquisition.
    """
    energy,reach=[],[]
    gain=0.
    for p,y,implied,pr,arrived in events:
        energy.append((p,y))
        if pr is not None:
            gain+=(implied-arrived)**2-(pr-arrived)**2
            reach.append((pr,arrived))
    return intercept(energy),intercept(reach),float(expit(gain))


class PrefixGP:
    """One conditional regression per evidence-sharing group, with a supplied kernel.

    For an observed prefix s at depth k, use s as a noisy measurement of
    total minus the mean unobserved suffix. Estimate the suffix moments only
    from earlier complete paths in this group. Each path supplies one row.
    """
    def __init__(self, x, paths, stages, kernel):
        if len(x)!=len(paths) or stages<2:
            raise ValueError("Invalid path alignment")
        self.x=x
        self.kernel=kernel
        full=[]
        for path in paths:
            p=np.asarray(path,dtype=float)
            if (p.ndim!=1 or not 0<len(p)<=stages or not np.isfinite(p).all() or
                    min(p)<0 or (len(p)<stages and math.fsum(p)<=1.)):
                raise ValueError("Expected complete path or certified crossing")
            if len(p)==stages:
                full.append(p)
        self.n_complete=len(full)
        self.n_prefix=len(paths)-len(full)
        if not full:
            return
        full=np.stack(full)
        self.tail=float(full[:,-1].mean())
        y,noise=[],[]
        for p in paths:
            tail=full[:,len(p):].sum(axis=1)
            y.append(math.fsum(p)+tail.mean())
            # Include uncertainty of the suffix mean even with one reference.
            noise.append(tail.var()+np.mean(tail**2)/len(full))
        y=np.asarray(y)
        self.center=float(y.mean())
        self.scale=max(float(y.std()),float(np.mean(noise))**.5,abs(self.center-1.)/math.sqrt(len(y)),1.e-6)
        k=kernel(x,x)+torch.diag(x.new_tensor(noise)/self.scale**2+1.e-4)
        self.factor=torch.linalg.cholesky(k)
        self.alpha=torch.cholesky_solve(x.new_tensor(y-self.center)[:,None],self.factor).flatten()

    def logs(self,x):
        if not self.n_complete:
            neutral=x[...,0]*0.-math.log(2.)
            return neutral,neutral
        cross=self.kernel(x,self.x)
        mu=self.center+cross@self.alpha
        w=torch.cholesky_solve(cross.unsqueeze(-1),self.factor).squeeze(-1)
        sd=self.scale*(1.-(cross*w).sum(-1)).clamp_min(1.e-12).sqrt()
        # Arrival at the final stage requires only the cost before that stage.
        # Freeze the empirical final increment for this auxiliary estimate.
        def logcdf(limit):
            return torch.special.log_ndtr((limit-mu)/sd).clamp(math.log(EPS),math.log1p(-EPS))
        return logcdf(1.), logcdf(1.+self.tail)
