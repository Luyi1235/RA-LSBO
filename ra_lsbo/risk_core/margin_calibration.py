"""Training-only variance correction for a scalar signed constraint."""
from types import SimpleNamespace

import torch


@torch.no_grad()
def loo_excess_variance(covariance, targets):
    """Positive part of mean squared LOO error minus expected LOO variance.

    Use the noisy training covariance at fixed hyperparameters. Estimate the
    unknown constant mean separately in each fold via the projected precision.
    Both inputs must use the same output scale. This is a discrepancy estimate,
    not a coverage guarantee or a second fit of the kernel.
    """
    n=targets.numel()
    if targets.ndim!=1 or n<3 or covariance.shape!=(n,n):
        raise ValueError("Expected a scalar margin with at least three labels")
    inv=torch.cholesky_inverse(torch.linalg.cholesky(covariance))
    q=inv.sum(1)
    precision=inv-torch.outer(q,q)/q.sum()
    diagonal=precision.diagonal()
    if not torch.all(diagonal>0) or not torch.isfinite(targets).all():
        raise ValueError("Invalid margin observations or projected precision")
    expected=diagonal.reciprocal()
    errors=(precision@(targets-targets.mean()))*expected
    extra=(errors.square()-expected).mean().clamp_min(0.)
    if not torch.isfinite(extra):
        raise ValueError("Nonfinite leave-one-out discrepancy")
    return extra


class CalibratedMargin:
    """Preserve the GP mean and add only unexplained training error to variance."""
    def __init__(self, model):
        self.model=model
        with torch.no_grad():
            x=model.train_inputs[0]
            # The native margin GP has a scalar, homoskedastic likelihood.
            cov=model.covar_module(x).to_dense().clone()
            cov.diagonal().add_(model.likelihood.noise.reshape(()))
            self.extra=loo_excess_variance(cov,model.train_targets)
            self.fit_diagnostics=dict(model.fit_diagnostics,loo_excess_variance=self.extra.item())

    def posterior(self,x):
        post=self.model.posterior(x)
        return SimpleNamespace(mean=post.mean,variance=post.variance+self.extra)
