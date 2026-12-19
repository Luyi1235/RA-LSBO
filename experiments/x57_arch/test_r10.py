"""Regression tests for R10. No solver calls."""
from types import SimpleNamespace as NS
from unittest import TestCase

import torch

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.risk_core.margin_calibration import CalibratedMargin, loo_excess_variance
from . import domain, r4, r4_policy, run


class Calibration(TestCase):
    def test_against_explicit_ordinary_kriging(self):
        x=torch.tensor([[0.],[.3],[.30001],[.7],[1.]],dtype=torch.double)
        y=x.new_tensor([-.1,1.,-1.,.3,.4])
        k=(-torch.cdist(x,x)).exp()+.02*torch.eye(len(x),dtype=x.dtype)
        # Refit the intercept after dropping each point; retain kernel and noise.
        residuals=[]
        for i in range(len(x)):
            mask=torch.arange(len(x))!=i
            inv=torch.linalg.inv(k[mask][:,mask])
            cross=k[mask,i]
            b=inv.sum(0)@y[mask]/inv.sum()
            mean=b+cross@inv@(y[mask]-b)
            var=k[i,i]-cross@inv@cross+(1.-(cross@inv).sum()).square()/inv.sum()
            residuals.append((y[i]-mean).square()-var)
        extra=loo_excess_variance(k,y)
        self.assertGreater(extra.item(),0.)
        torch.testing.assert_close(extra,torch.stack(residuals).mean())
        torch.testing.assert_close(loo_excess_variance(k*9.,3.*y+7.),9.*extra)
        torch.testing.assert_close(loo_excess_variance(k.flip((0,1)),y.flip(0)),extra)
        self.assertEqual(loo_excess_variance(k,y*0.).item(),0.)

    def test_no_false_precision_or_mutation(self):
        x=torch.tensor([[0.],[.01],[1.]],dtype=torch.double)
        cov=(-torch.cdist(x,x)).exp()
        before=cov.clone()
        gp=NS(train_inputs=[x],train_targets=x.new_tensor([-1.,1.,.4]),fit_diagnostics={},
              covar_module=lambda a:cov,likelihood=NS(noise=x.new_tensor([.01])),
              posterior=lambda t:NS(mean=t-.5,variance=t*0.+.02))
        model=CalibratedMargin(gp)
        torch.testing.assert_close(cov,before)
        self.assertEqual(gp.fit_diagnostics,{})
        u=x.clone().requires_grad_(True)
        native=gp.posterior(u)
        p=model.posterior(u)
        torch.testing.assert_close(p.mean,native.mean)
        self.assertTrue((p.variance>native.variance).all())
        self.assertTrue(((-p.mean/p.variance.sqrt()).abs()<
                         (-native.mean/native.variance.sqrt()).abs()).all())
        self.assertTrue(torch.autograd.gradcheck(lambda a:model.posterior(a).mean,(u,)))
        with self.assertRaises(ValueError):
            loo_excess_variance(cov[:2,:2],x[:2,0])
        with self.assertRaises(ValueError):
            loo_excess_variance(cov,x[:,0]*float("nan"))

    def test_local_calibration_cannot_use_other_branches(self):
        x=torch.tensor([[.1,0.],[.2,0.],[.5,0.],[.7,1.],[.9,1.],[.6,1.]],dtype=torch.double)
        y=x.new_tensor([-.8,.2,-.3,1.,-.1,.1])
        router=NS(n=1,index=lambda t:t[:,1].long())
        def build(xx,yy,cold=False):
            return r4_policy.Margin(xx,yy,router.index(xx),router,None,"test",cold,3,calibrate=True)
        a,b=build(x,y),build(x[:3],y[:3])
        self.assertEqual(a.diagnostics[0]["mode"],"loo")
        self.assertEqual(a.diagnostics[0],b.diagnostics[0])
        u=x.new_tensor([[[.3,0.]],[[.4,2.]]])
        left,right=a.posterior(u),b.posterior(u)
        torch.testing.assert_close(left.mean,right.mean)
        torch.testing.assert_close(left.variance,right.variance)
        self.assertEqual(left.supported.flatten().tolist(),[True,False])
        self.assertEqual(left.mean[1].item(),0.)
        self.assertEqual(build(x[:2],y[:2]).diagnostics[0]["mode"],"boundary")
        self.assertEqual(build(x,y,True).diagnostics[0]["mode"],"boundary")
        self.assertEqual(build(x,-y.abs(),True).diagnostics[0]["mode"],"inactive")

    def test_contract_and_shared_designs(self):
        old,new=[domain.Problem(FROZEN,"unused",revision=domain.R3) for _ in range(2)]
        r4.enable(old,r9=True)
        r4.enable(new,r10=True)
        schema=new.schema_id
        r4.enable(new,r10=True)
        self.assertEqual(schema,new.schema_id)
        a,b=[run.plan_for(p,"test","ablation",12) for p in (old,new)]
        self.assertEqual(set(b)-set(a),{"r10"})
        self.assertEqual({k for k in a if a[k]!=b[k]},{"study","contract","schema_id"})
        self.assertEqual(b["study"],dict(a["study"],engineering_uncertainty="loo_excess_variance"))
        self.assertTrue(r4.valid_study(a) and r4.valid_study(b))
        self.assertFalse(r4.valid_study(dict(b,r10=None)))
        self.assertFalse(r4.valid_study(dict(b,study=a["study"])))
        for seed in a["seeds"]:
            for n,c in enumerate(a["rosters"][str(seed)]["points"],1):
                req=[run.request_for(p,plan,seed,"shared",n,dict(candidate=c))
                     for p,plan in ((old,a),(new,b))]
                self.assertNotEqual(req[0].pop("contract"),req[1].pop("contract"))
                self.assertEqual(*req)
        with self.assertRaises(ValueError):
            r4.enable(new,cbob=True)
