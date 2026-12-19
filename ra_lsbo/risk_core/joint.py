"""Feasible improvement with prequential objective/pass dependence.

Condition on observing a full objective. For its predictive percentile U and
conditional feasibility q, use P(B=1 | U) = q [1 + theta (1-q) (2U-1)].
Both marginals are preserved for -1 <= theta <= 1. No objective is needed
or imputed for an interrupted observation.
"""
import math
from functools import lru_cache

import numpy as np
import torch


def innovation(mean, sd, q, value, passed):
    """Coefficient of theta in a settled one-step likelihood ratio."""
    if (not all(map(math.isfinite, (mean, sd, q, value))) or sd <= 0
            or not 0 <= q <= 1 or passed not in (True, False)):
        raise ValueError("Invalid joint observation")
    return (float(passed) - q) * math.erf((value - mean) / sd / math.sqrt(2.))


@lru_cache(maxsize=64)
def _nodes(n):
    return np.polynomial.legendre.leggauss(n)


def coefficient(events):
    """Posterior mean with a uniform prior. Integrands have degree <= n+1."""
    if not len(events):
        return 0.
    a = np.asarray(events, dtype=float)
    if a.ndim != 1 or not np.all(np.abs(a) <= 1.):
        raise ValueError("Invalid joint likelihood")
    x, w = _nodes((len(a) + 3) // 2)
    lp = np.log1p(x[:, None] * a).sum(axis=1)
    return float(np.average(x, weights=w * np.exp(lp - lp.max())))


def improvement_weight(t):
    """E[(Z-t)+ (2 Phi(Z)-1)] / E[(Z-t)+] for standard normal Z.

    The lower asymptote avoids overflow. Above eight standard deviations
    the ratio differs from one by at most twice the upper tail probability.
    """
    z = t.double().clamp(-30., 8.)
    pdf = (-.5 * z.square()).exp() / math.sqrt(2. * math.pi)
    upper = torch.special.log_ndtr(-z).exp()
    lower = torch.special.log_ndtr(z).exp()
    numerator = (pdf * torch.erf(z / math.sqrt(2.))
                 + torch.special.log_ndtr(-math.sqrt(2.) * z).exp() / math.sqrt(math.pi)
                 - z * upper * lower)
    ratio = (numerator / (pdf - z * upper)).clamp(0., 1.)
    ratio = torch.where(t < -30., (-t.double()).clamp_min(1.).reciprocal() / math.sqrt(math.pi), ratio)
    return torch.where(t > 8., torch.ones_like(ratio), ratio).to(t.dtype)


def log_factor(t, log_q, theta):
    """Add to log EI + log P(arrival) + log q. t = (incumbent - mean)/sd."""
    return torch.log1p(theta * (-torch.expm1(log_q.clamp_max(0.))) * improvement_weight(t))


def unresolved_log_novelty(x, missing, *, query_groups=None, missing_groups=None):
    """Log conditional SD given the most similar missing terminal measurement.

    Use the cold boundary model's Matérn-5/2 kernel in normalized coordinates.
    This is a design novelty weight. It does not impute a value or a violation.
    """
    if (query_groups is None) != (missing_groups is None):
        raise ValueError("Incomplete novelty routing")
    if not len(missing):
        return x[..., 0]*0.
    radius = math.sqrt(5.) * torch.linalg.vector_norm(x.unsqueeze(-2) - missing, dim=-1) / .5
    similarity = (1. + radius + radius.square()/3.) * torch.exp(-radius)
    if query_groups is not None:
        similarity = similarity.masked_fill(query_groups.unsqueeze(-1) != missing_groups, 0.)
    return .5 * (1. - similarity.amax(dim=-1).square()).clamp_min(1.e-12).log()
