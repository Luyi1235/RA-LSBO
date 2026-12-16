import unittest
import torch
from experiments.x57_case_b_formal.cold_margin import BoundaryGP


class ColdMarginTest(unittest.TestCase):
    def test_sparse_and_concentrated(self):
        for values in ([.455356], [.455356,.455364,.455364], [1.414613,1.414611,1.414610]):
            x=torch.zeros(len(values),2,dtype=torch.double)
            y=torch.tensor(values,dtype=torch.double)
            q=torch.tensor([[0.,0.],[1.,1.]],dtype=torch.double,requires_grad=True)
            def logp(v):
                p=BoundaryGP(x,v).posterior(q)
                return torch.special.log_ndtr(-p.mean/p.variance.sqrt())
            a=logp(y)
            self.assertLess(a[0].item(),a[1].item())
            self.assertGreater(a[1].item(),-1.)
            self.assertTrue(torch.allclose(a,logp(100*y)))
            self.assertTrue(torch.allclose(a.exp()+logp(-y).exp(),torch.ones_like(a)))
            a.sum().backward()
            self.assertTrue(torch.isfinite(q.grad).all())
