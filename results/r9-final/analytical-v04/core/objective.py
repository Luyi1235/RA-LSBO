"""Small-sample objective and a bounded, dimensionless improvement score."""

import torch

NOISE = .01  # variance in standardised target units, as in the initial native GP


def rms_length(x):
    """RMS separation of two independent draws from the completed designs."""
    r2 = 2.*(x-x.mean(0)).square().sum(1).mean()
    return torch.where(r2 > 1.e-12, r2.sqrt(), torch.ones_like(r2))


def fit_objective(x, target):
    """x is normalised, target is standardised with the complete observations only."""
    from botorch.models import SingleTaskGP
    from gpytorch.kernels import MaternKernel
    from gpytorch.means import ZeroMean

    x, target = x.detach().double(), target.detach().double()
    if x.ndim != 2 or len(x)<3 or target.shape!=(len(x),1):
        raise ValueError("Expected at least three complete scalar targets")
    if not (torch.isfinite(x).all() and torch.isfinite(target).all()):
        raise ValueError("Nonfinite objective data")
    kernel = MaternKernel(nu=2.5).to(x)
    kernel.lengthscale = rms_length(x)
    gp = SingleTaskGP(x, target, train_Yvar=torch.full_like(target,NOISE),
                      mean_module=ZeroMean(), covar_module=kernel, outcome_transform=None)
    gp.requires_grad_(False).eval()
    gp.fit_diagnostics = dict(name="objective", attempts=1, noise_variance=NOISE,
                              training_points=len(x), lengthscale=kernel.lengthscale.item(),
                              kernel="isotropic_matern52", mean="standardized_zero")
    return gp


def log_gain(mean, sd, best):
    """A ranking utility, not a calibrated probability or a log EI forecast."""
    return torch.nn.functional.logsigmoid((mean-best)/sd.clamp_min(1.e-6))


def log_improvement(raw, x):
    post = raw.model.posterior(x)
    sd = post.variance.clamp_min(1.e-12).sqrt()
    return log_gain(post.mean,sd,raw.improvement.best_f).squeeze(-1).squeeze(-1)
