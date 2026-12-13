"""Finite-pool two-step constrained EI. Only the first design is dispatched."""
from functools import lru_cache
from math import pi
import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre
import torch

from .risk_core.completion_refinement import LOG_MIN_COMPLETION
from .x57_residual import STALL, RiskPolicy

# Deterministic quadrature. The two choices share scenarios, priors and candidate sets.
ARMS = ("adaptive", "precommit")
ORDER_F, ORDER_G = 12, 8


@lru_cache(maxsize=8)
def nodes(nf, ng):
    def rule(order):
        # Integrate in probability space. A cosine transform resolves both tails.
        x, v = roots_legendre(order)
        angle = (x+1)*pi/2
        weight = v*np.sin(angle)
        return (1-np.cos(angle))/2, weight/weight.sum()
    return *rule(nf), *rule(ng)


def split_nodes(cut, u, v):
    left = cut[:, None]
    weights = np.concatenate((left*v, (1-left)*v), axis=1)
    samples = np.concatenate((left*u, left+(1-left)*u), axis=1)
    eps = np.finfo(float).eps
    return ndtri(np.clip(samples, eps, 1.-eps)), weights


def ei(delta, sd):
    z = delta / sd
    return np.maximum(0., delta*ndtr(z) + sd*np.exp(-.5*z*z)/np.sqrt(2*pi))


def moments(cov):
    sd = np.sqrt(np.maximum(np.diag(cov), 1.e-12))
    corr = np.clip(cov / sd[:, None] / sd[None, :], -1., 1.)
    return sd, corr


def values(mu, cov, best, gmean, gcov, observe, other, *, nf=ORDER_F, ng=ORDER_G):
    """Return immediate EI and two continuation values, in normalized utility units.

    Utility is minus energy. gmean is the standardized margin minus its threshold.
    Conditional latent function draws assume deterministic simulation. Marginal GP
    hyperparameters and non-stall probabilities are frozen during this one lookahead.
    """
    n = len(mu)
    if n < 2:
        raise ValueError("Two distinct actions required")
    sf, rf = moments(cov)
    sg, rg = moments(gcov)
    fu, fv, u, v = nodes(nf, ng)
    threshold = -gmean / sg
    prob = ndtr(threshold)
    base = observe*other
    now = ei(mu-best, sf)*base*prob
    future = np.zeros((2, n))
    # Chunk the (first design x performance draw x stall draw x next design) tensor.
    for start in range(0, n, 8):
        idx = np.arange(start, min(start+8, n))
        m = len(idx)
        mask = np.arange(n)[None, :] != idx[:, None]
        # No exact observation after a failed evaluation. Never select x again.
        unobserved = np.max(now[None, :]*mask, axis=1)
        # Split at the improvement kink instead of integrating across it.
        z, w = split_nodes(ndtr((best-mu[idx])/sf[idx]), fu, fv)
        r = rf[idx]
        fm = mu + (r*sf)[:, None, :]*z[:, :, None]
        fs = (sf*np.sqrt(np.maximum(1-r*r, 1.e-14)))[:, None, :]
        fb = np.maximum(best, mu[idx, None]+sf[idx, None]*z)
        no_gain = ei(fm-best, fs)
        gain = ei(fm-fb[:, :, None], fs)
        allowed = base[None, :]*mask
        # Split at the exact stall threshold to integrate the incumbent discontinuity.
        r = rg[idx]
        spread = np.sqrt(np.maximum(1-r*r, 1.e-14))
        pp = prob[idx, None]
        draws, weights = split_nodes(pp[:, 0], u, v)
        pg = ndtr((threshold-r[:, None, :]*draws[:, :, None])/spread[:, None, :])
        pg *= allowed[:, None, :]
        # If other constraints fail, f and g are observed but the incumbent stays.
        # In the precommit comparison the next choice can use f and those other
        # constraints, but must be made before seeing the stall observation.
        next_values = np.zeros((2, m, 2*nf))
        for pass_other, mass in ((True, other[idx]), (False, 1-other[idx])):
            if not np.any(mass > 0.):
                continue
            adaptive = np.zeros((m, 2*nf))
            blind = np.zeros((m, 2*nf, n))
            for segment, improvement in ((slice(0, ng), gain if pass_other else no_gain),
                                         (slice(ng, None), no_gain)):
                probs = pg[:, segment, :]
                weight = weights[:, segment]
                scores = improvement[:, :, None, :]*probs[:, None, :, :]
                adaptive += (scores.max(axis=-1)*weight[:, None, :]).sum(axis=-1)
                blind += improvement*(probs*weight[:, :, None]).sum(axis=1)[:, None, :]
            next_values += np.stack((adaptive, blind.max(axis=-1)))*mass[None, :, None]
        future[:, idx] = (1-observe[idx])*unobserved + observe[idx]*(next_values*w).sum(axis=-1)
    if not np.isfinite(future).all() or (future[0]+1.e-10 < future[1]).any():
        raise ArithmeticError("Invalid continuation or negative information value")
    return now, future


@torch.no_grad()
def inputs(fitted, features):
    eng = fitted.native
    raw = eng.native
    x = (features-raw.offset)/raw.scale
    fp = raw.model.posterior(x)
    model, cutoff = raw.constraints[STALL]
    gm = model.posterior(x).mean.reshape(-1)-cutoff
    gp = getattr(model, "gp", model)
    gcov = gp.posterior(x).distribution.covariance_matrix
    observe = (fitted.completion.log_probability(features).clamp_min(LOG_MIN_COMPLETION)
               + eng.energy.log_probability(features)).exp().reshape(-1)
    other = torch.ones_like(observe)
    for name in raw.required_constraints:
        if name == STALL:
            continue
        if name not in raw.constraints:
            other *= .5
            continue
        h, level = raw.constraints[name]
        p = h.posterior(x)
        other *= torch.special.log_ndtr((level-p.mean)/p.variance.clamp_min(1.e-12).sqrt()).exp().reshape(-1)
    return (fp.mean.reshape(-1).numpy(), fp.distribution.covariance_matrix.numpy(),
            float(raw.improvement.best_f), gm.numpy(), gcov.numpy(), observe.numpy(), other.numpy())


def choose(now, future, greedy, index):
    # Only break numerical ties in favour of the better immediate action.
    s = now+future[index]
    return int(np.lexsort((-greedy, -s))[0])


class PlanningPolicy(RiskPolicy):
    def __init__(self, space, quota, arm):
        super().__init__(space, True, quota)
        self.arm = arm
        self.index = ARMS.index(arm)
        self.remaining = 0

    @torch.no_grad()
    def performance(self, stage, candidates, scores, fitted, rep, branches=None):
        # Keep the one-step audit as a shadow. The hook runs before branch
        # admission and again after local optimization, before final selection.
        super().performance(stage, candidates, scores, fitted, rep, branches)
        shadow = self.audit.pop(stage)
        greedy = int(np.argmax(scores))
        raw = fitted.native.native
        ids = [self.space.key(c) for c in candidates]
        plan = dict(n=len(ids), winner=ids[greedy], one_step=shadow, mode="one_step")
        self.audit[stage] = plan
        if self.remaining <= 1 or len(ids)<2 or STALL not in raw.constraints:
            return
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate action in finite pool")
        x = rep.features(candidates)
        args = inputs(fitted, x)
        now, future = values(*args)
        if not np.allclose(now, np.exp(scores), rtol=1.e-5, atol=1.e-9):
            raise ArithmeticError("Immediate reward differs from the native constrained EI")
        if not np.any(now+future[self.index] > 0):
            plan["mode"] = "underflow_use_log_ei"
            return
        choices = [choose(now, future, scores, i) for i in range(2)]
        j = choices[self.index]
        scale = raw.std
        def detail(k):
            return dict(candidate_id=ids[k], discrete=candidates[k].discrete,
                        immediate_Wh=float(scale*now[k]), p_observe=float(args[5][k]),
                        p_stall=float(ndtr(-args[3][k]/np.sqrt(max(args[4][k,k], 1.e-12)))),
                        adaptive_next_Wh=float(scale*future[0,k]), precommit_next_Wh=float(scale*future[1,k]),
                        information_Wh=float(scale*max(0., future[0,k]-future[1,k])),
                        total_Wh=float(scale*(now[k]+future[self.index,k])))
        plan.update(mode=self.arm, winner=ids[j], selected=detail(j), greedy=detail(greedy),
                    adaptive=detail(choices[0]), precommit=detail(choices[1]),
                    changed_vs_greedy=j!=greedy, changed_by_information=choices[0]!=choices[1],
                    branch_changed=self.space.branch_key(candidates[j].discrete)!=
                                   self.space.branch_key(candidates[greedy].discrete))
        # Use finite log units like the native scorer. Preserve EI order in exact ties.
        score = now+future[self.index]
        logs = np.log(np.maximum(score, np.finfo(float).tiny))
        if int(np.argmax(logs)) != j:
            logs[j] = np.nextafter(logs.max(), np.inf)
        scores[:] = logs
        if branches is not None:
            plan["local_branches"] = branches(scores)
