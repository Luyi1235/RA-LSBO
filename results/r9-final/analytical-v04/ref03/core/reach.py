import torch
import numpy as np
from .mixed_gp import MixedObservationGP
def _kernel(left, right, divisor, branch_only=False, *, axes=0, subspace=()):
    delta = left.unsqueeze(-2) - right
    radius = 5.**.5 * torch.linalg.vector_norm(delta[..., :-3] / divisor, dim=-1)
    latent = (1 + radius + radius.square() / 3) * torch.exp(-radius)
    if axes:
        # Each unit coordinate travels with its activity bit. The sum of
        # per-coordinate Matérn kernels and the joint kernel is PSD with unit
        # diagonal. Only the continuous/latent block changes, before routing.
        if 2*axes > delta.shape[-1]-3:
            raise ValueError("Missing coordinate masks")
        pairs = torch.stack((delta[..., :axes],delta[..., axes:2*axes]),dim=-1)
        r = 5.**.5 * torch.linalg.vector_norm(pairs / divisor, dim=-1)
        marginal = ((1 + r + r.square()/3)*torch.exp(-r)).mean(dim=-1)
        latent = .5 * (latent + marginal)
        if subspace:
            if min(subspace)<0 or max(subspace)>=axes:
                raise ValueError("Inactive cruise subspace")
            shared = delta[..., list(subspace)]
            radius = 5.**.5 * torch.linalg.vector_norm(shared/divisor,dim=-1)
            smooth = (1 + radius + radius.square()/3) * torch.exp(-radius)
            latent = .5 * (latent + smooth)
    ordinal = torch.exp(-.5 * delta[..., -3].square())
    same_layout = (delta[..., -2] == 0).to(latent.dtype)
    same_branch = (delta[..., -1] == 0).to(latent.dtype)
    covariance = .5 * latent + .25 * (ordinal + .5 * (same_layout + same_branch))
    return covariance * same_branch if branch_only else covariance


class X57TimingGP(MixedObservationGP):
    branch_only = False

    def _kernel(self, left, right):
        return _kernel(torch.from_numpy(left), torch.from_numpy(right),
                       torch.as_tensor(self._scales[:-3]), self.branch_only).numpy()


class BranchTimingGP(X57TimingGP):
    branch_only = True


def group_divisors(dimension, continuous_count, continuous_length, discrete_length):
    if (type(dimension) is not int or type(continuous_count) is not int
            or continuous_count < 1 or dimension <= 2*continuous_count
            or not np.isfinite(continuous_length) or continuous_length <= 0
            or not np.isfinite(discrete_length) or discrete_length <= 0):
        raise ValueError("Invalid structured kernel groups")
    return np.r_[np.full(continuous_count, continuous_length*np.sqrt(continuous_count)),
                 np.full(continuous_count, np.sqrt(continuous_count)),
                 np.full(dimension-2*continuous_count,
                         discrete_length*np.sqrt(dimension-2*continuous_count))]


