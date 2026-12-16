"""Development only. Fit signed margins relative to zero until first feasibility."""
from types import SimpleNamespace
import torch


class BoundaryGP:
    """Unit variance Matérn-5/2. A distant query tends to P(g<=0)=0.5."""
    def __init__(self, x, y):
        self.x = x.detach().double()
        self.scale = y.square().mean().sqrt().clamp_min(1e-12)
        self.L = torch.linalg.cholesky(self.kernel(self.x) + 1e-4*torch.eye(len(x), dtype=x.dtype))
        self.alpha = torch.cholesky_solve((y/self.scale).reshape(-1,1), self.L)

    def kernel(self, x):
        r = (5**.5 / .5)*torch.linalg.vector_norm(x.unsqueeze(-2)-self.x, dim=-1)
        return (1+r+r.square()/3)*torch.exp(-r)

    def posterior(self, x):
        k = self.kernel(x)
        w = torch.cholesky_solve(k.unsqueeze(-1), self.L).squeeze(-1)
        return SimpleNamespace(mean=k@self.alpha, variance=(1-(k*w).sum(dim=-1,keepdim=True)).clamp_min(1e-12))
