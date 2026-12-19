"""R9 decision, gradient, information boundary and contract checks."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from experiments.x57_case_c_payload.prepare import FROZEN
from experiments.x57_case_b_formal.check import synthetic
from ra_lsbo.x57_energy_stop import dispatch_cap, verified_stop
from ra_lsbo.risk_core.objective import NOISE, fit_objective, log_gain, rms_length
from ra_lsbo.x57_residual import RiskPolicy
from . import domain, r4, r4_policy, run, physics, policies, staged_energy
from .bank_r5 import objective_utility


class Objective(TestCase):
    def test_gp_moments_and_gradients(self):
        x=torch.tensor([[0.,0.],[.5,.2],[1.,.8]],dtype=torch.double)
        y=x.new_tensor([[-1.],[0.],[1.]])
        test=x.new_tensor([[.7,.4],[.2,.15]],requires_grad=True)
        gp=fit_objective(x,y)
        self.assertFalse(any(p.requires_grad for p in gp.parameters()))
        length=torch.cdist(x,x).square().mean().sqrt()
        torch.testing.assert_close(rms_length(x),length)
        def k(a,b):
            r=5.**.5*torch.cdist(a,b)/length
            return (1.+r+r.square()/3.)*(-r).exp()
        cross=k(x,test)
        w=torch.linalg.solve(k(x,x)+NOISE*torch.eye(3,dtype=x.dtype),cross)
        post=gp.posterior(test)
        torch.testing.assert_close(post.mean,w.T@y)
        torch.testing.assert_close(post.variance[:,0],1.-(w*cross).sum(0))
        self.assertTrue(torch.autograd.gradcheck(lambda t:gp.posterior(t).mean,(test,)))
        same=fit_objective(x*0,y*0).posterior(test)
        self.assertTrue(torch.isfinite(same.variance).all())
        with self.assertRaises(ValueError):
            fit_objective(x,y*float("nan"))

    def test_scale_and_extremes(self):
        a=torch.tensor([-1.e4,-2.,0.,1.,1.e4],dtype=torch.double,requires_grad=True)
        s=torch.ones_like(a)
        score=log_gain(a,s,0.)
        torch.testing.assert_close(log_gain(9.+5.*a,s*5,9.),score)
        self.assertTrue((score.diff()>0.).all() and (score<=0.).all())
        self.assertAlmostEqual(score.exp()[2].item(),.5)
        self.assertTrue(torch.isfinite(torch.autograd.grad(score.sum(),a)[0]).all())

    def test_weight_can_change_winner_without_changing_raw_ei(self):
        from botorch.acquisition.analytic import LogExpectedImprovement
        # For a synthetic Gaussian, an uncertain large gain beats a smaller
        # one under EI. Only the stronger risk contrast reverses the order.
        class Gaussian(torch.nn.Module):
            num_outputs=1
            def posterior(self,X,posterior_transform=None,**kwargs):
                return NS(mean=X[...,:1],variance=X[...,1:2].square())
        gp=Gaussian()
        raw=NS(model=gp,offset=0.,scale=1.,domain_model=None,success_model=None,
               improvement=LogExpectedImprovement(gp,0.),constraints={},required_constraints=("stall_speed",))
        energy=NS(log_probability=lambda x:x[...,2].log(),supported=lambda x:x[...,2]>0.)
        reach=NS(log_probability=lambda x:x[...,0]*0.)
        native=NS(native=raw,energy=energy,model=gp,fit_diagnostics={})
        old=r4_policy.BoundaryRefinement(native,reach)
        new=r4_policy.StandardizedRefinement(native,reach)
        x=torch.tensor([[1.,2.,.3],[.1,.5,.8]],dtype=torch.double)
        self.assertEqual(old.score(x).argmax(),0)
        self.assertEqual(new.score(x).argmax(),1)
        policy=RiskPolicy(NS(key=str),False,1)
        policy.performance("final",["a","b"],new.score(x),new,NS(features=lambda _:x))
        e=policy.audit["final"]["effects"]
        self.assertTrue(e["all_risk"]["strict_flip"])
        self.assertEqual(e["all_risk"]["alternative"],"a")
        self.assertTrue(e["objective_shift"]["strict_flip"])
        self.assertEqual(e["objective_shift"]["alternative"],"a")
        self.assertAlmostEqual(e["log_ei"]["log_value"],raw.improvement(x[1:]).item())
        x[:,2]=.8
        self.assertEqual(new.score(x).argmax(),0)

    def test_replay_omits_risk_ids(self):
        x=torch.arange(25,dtype=torch.double).reshape(5,5)/25.
        args=[0,1,2],np.array([3,4]),np.array([1.,2.,3.]),3.
        before=objective_utility(x,*args)
        x[:,-3:]=torch.arange(15).reshape(5,3)**2
        np.testing.assert_allclose(before,objective_utility(x,*args))

    def test_dispatch_boundary_and_feedback(self):
        p=domain.Problem(FROZEN,"unused",revision=domain.R3)
        r4.enable(p,r9=True)
        plan=run.plan_for(p,"test","ablation",12)
        s=plan["seeds"][0]
        pick=dict(candidate=plan["rosters"][str(s)]["points"][0],phase="initial",proposal={})
        task=run.request_for(p,plan,s,"shared",1,pick)
        worker=NS()
        physics.dispatch_and_span(NS(design_constraints=None),worker,task)
        seg=synthetic(task,True)["metrics"]["mission_solver_segments"]
        bus=seg[-1]["electrical_summary"][0]
        bus["minimum_terminal_power_W"]=0.
        for wh in (45001.,46000.,47000.,47001.):
            bus["terminal_energy_Wh"]=wh-42000.
            cut=worker.first_crossing(seg)
            if wh<=47000.:
                self.assertIsNone(cut)
            else:
                self.assertEqual(cut["terminal_energy_lower_Wh"],wh)
                self.assertEqual(cut["terminal_energy_cap_Wh"],47000.)
        stopped=policies.fixture(p,s,"shared",4,pick,False)
        self.assertEqual(verified_stop(stopped["worker_result"])["terminal_energy_cap_Wh"],47000.)
        self.assertIsNone(stopped["score"])
        self.assertAlmostEqual(sum(staged_energy.increments(stopped,True)),48000./47000.)
        self.assertIsNone(staged_energy.increments(stopped,False))
        for wh in (46000.,47000.,47001.):
            raw=synthetic(task)
            m=raw["metrics"]
            scale=wh/m["terminal_energy_Wh"]
            for segment in m["mission_solver_segments"]:
                bus=segment["electrical_summary"][0]
                for key in ("terminal_energy_Wh","minimum_terminal_power_W","maximum_terminal_power_W"):
                    bus[key]*=scale
            m["terminal_energy_Wh"]=wh
            raw["constraints"]["usable_energy"]=wh/47000.-1.
            with patch("experiments.x57_case_b_formal.check.synthetic",return_value=raw):
                row=policies.fixture(p,s,"shared",1,pick,False)
            self.assertIsNotNone(row["score"])
            self.assertEqual(row["feedback"]["usable"],wh<=47000.)
            self.assertAlmostEqual(sum(staged_energy.increments(row,True)),wh/47000.)

    def test_physical_requests_except_dispatch(self):
        old,new=[domain.Problem(FROZEN,"unused",revision=domain.R3) for _ in range(2)]
        r4.enable(old,boundary=True)
        r4.enable(new,r9=True)
        a,b=[run.plan_for(p,"test","ablation",12) for p in (old,new)]
        self.assertEqual(set(b)-set(a),{"r9"})
        self.assertEqual({k for k in a if a[k]!=b[k]},
                         {"study","performance_prior","schema_id","contract","dispatch_cap_Wh"})
        self.assertEqual((a["dispatch_cap_Wh"],b["dispatch_cap_Wh"],b["battery_cap_Wh"]),(45000.,47000.,47000.))
        self.assertFalse(r4.valid_study(dict(b,dispatch_cap_Wh=45000.)))
        self.assertTrue(r4.valid_study(a) and r4.valid_study(b))
        self.assertFalse(r4.valid_study(dict(b,study=a["study"])))
        self.assertFalse(r4.valid_study(dict(b,boundary=None)))
        for seed in a["seeds"]:
            for n,c in enumerate(a["rosters"][str(seed)]["points"],1):
                req=[run.request_for(p,plan,seed,"shared",n,dict(candidate=c))
                     for p,plan in ((old,a),(new,b))]
                self.assertNotEqual(req[0].pop("contract"),req[1].pop("contract"))
                self.assertEqual(tuple(map(dispatch_cap,req)),(45000.,47000.))
                self.assertEqual(req[1].pop("dispatch_cap_Wh"),47000.)
                self.assertEqual(*req)
        self.assertEqual(r4.decision_fields({},boundary=True,r9=True),
                         r4.decision_fields(dict(boundary=r4.BOUNDARY,r9=r4.R9)))
        with self.assertRaises(ValueError):
            r4.enable(new,cbob=True)
