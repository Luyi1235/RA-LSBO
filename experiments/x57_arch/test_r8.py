"""R8 decision-level and protocol regression tests. No physical calls."""
from types import SimpleNamespace as NS
from unittest import TestCase

import numpy as np
from scipy.special import ndtri
import torch

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.risk_core.boundary import log_bonus
from ra_lsbo.x57_native_slot import acquisition_parts
from ra_lsbo.x57_residual import RiskPolicy
from . import domain, r4, r4_policy, run
from .bank_r5 import signed_probability
from .staged_energy import Energy


class Boundary(TestCase):
    def test_monotone_no_clipping(self):
        p = torch.linspace(0., 1., 10001, dtype=torch.double)
        lp = p.log()
        weight = (lp+log_bonus(lp)).exp()
        torch.testing.assert_close(weight, p*(1.+p*(1.-p)))
        self.assertTrue((weight.diff()>0.).all())
        self.assertEqual(weight[-1].item(), 1.)
        self.assertAlmostEqual(weight[5000].item(), .625)
        np.testing.assert_allclose(log_bonus(lp.numpy()), log_bonus(lp).numpy(), atol=1.e-15)
        z = torch.tensor([-3000.,-40.,-1.,-.1,-.001],dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(log_bonus,(z,)))

    def test_information_groups_and_counterfactual(self):
        def gp(p):
            def posterior(x):
                mean = x[..., :1]*0.-ndtri(p)
                return NS(mean=mean, variance=torch.ones_like(mean), supported=(x[..., :1]>0))
            return NS(posterior=posterior),0.

        # Keep a neutral missing factor separate from the two supported margins.
        raw = NS(offset=0.,scale=1.,domain_model=None,success_model=None,
                 required_constraints=("stall_speed","structure","soc"),
                 constraints={"stall_speed":gp(.6),"structure":gp(.8)},
                 improvement=lambda x:x[...,0,1].log())
        energy = NS(log_probability=lambda x: x[...,0]*0.+np.log(.9),
                    supported=lambda x:x[...,0]>0.)
        reach = NS(log_probability=lambda x:(x[...,0]/.9).log())
        native = NS(native=raw,energy=energy,model=None,fit_diagnostics={})
        fitted = r4_policy.BoundaryRefinement(native,reach)
        x = torch.tensor([[.5,1.64],[.9,1.]],dtype=torch.double,requires_grad=True)
        scores = fitted.log_acquisition(x[:,None,:])
        expected = np.array([.625*1.64,.9*1.09])*.48*(1+.48*.52)*.5
        np.testing.assert_allclose(scores.detach().exp(),expected)
        scores.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        forecasts = acquisition_parts(fitted,x.detach(),())
        self.assertAlmostEqual(forecasts[0]["engineering_probabilities"]["stall_speed"],.6)
        self.assertAlmostEqual(forecasts[0]["engineering_probabilities"]["usable_energy"],.9)
        policy = RiskPolicy(NS(key=str),False,1)
        policy.performance("final",["edge","inside"],fitted.score(x.detach()),fitted,
                           NS(features=lambda _: x.detach()))
        audit = policy.audit["final"]
        self.assertEqual(audit["winner"],"edge")
        self.assertNotIn("cbob",audit["effects"])
        self.assertTrue(audit["effects"]["boundary"]["strict_flip"])
        self.assertEqual(audit["effects"]["boundary"]["alternative"],"inside")
        self.assertFalse(audit["effects"]["completion"]["strict_flip"])

    def test_local_support_follows_branch(self):
        energy = Energy.__new__(Energy)
        energy.bounds = 0.,1.
        energy.branch_only = True
        energy.models = {0:NS(n_complete=2),1:NS(n_complete=0)}
        energy.router = NS(index=lambda x:x[:,0].long())
        x = torch.tensor([[[0.]],[[1.]],[[2.]]],dtype=torch.double)
        self.assertEqual(energy.supported(x).tolist(),[[True],[False],[False]])

    def test_replay_does_not_promote_a_missing_branch_or_cold_prior(self):
        rows = [dict(feedback=dict(constraints={"stall_speed":0.})),{},{}]
        args = rows,[0],np.array([1,2]),np.array([0,0,1]),np.eye(3)
        for cold in (True,False):
            before = signed_probability(*args,not cold)
            after = signed_probability(*args,not cold,boundary=True)
            np.testing.assert_allclose(after-before,[0. if cold else np.log(1.25),0.])

    def test_frozen_contract(self):
        old, new = [domain.Problem(FROZEN,"unused",revision=domain.R3) for _ in range(2)]
        r4.enable(old)
        r4.enable(new,boundary=True)
        a,b = [run.plan_for(p,"test","ablation",12) for p in (old,new)]
        self.assertEqual(set(b)-set(a),{"boundary"})
        self.assertEqual(b["boundary"],r4.BOUNDARY)
        self.assertEqual({k for k in a if a[k]!=b[k]},{"contract","schema_id"})
        for seed in a["seeds"]:
            for n,c in enumerate(a["rosters"][str(seed)]["points"],1):
                requests = [run.request_for(p,plan,seed,"shared",n,dict(candidate=c))
                            for p,plan in ((old,a),(new,b))]
                self.assertNotEqual(requests[0].pop("contract"),requests[1].pop("contract"))
                self.assertEqual(*requests)
        self.assertEqual(list(r4.decision_fields({},boundary=True)),
                         list(r4.decision_fields(dict(boundary=r4.BOUNDARY))))
        self.assertNotIn("boundary_log_gain",r4.decision_fields({}))
        for mode in ("cbob","joint"):
            with self.assertRaises(ValueError):
                r4.enable(new,**{mode:True})
        with self.assertRaises(ValueError):
            run.plan_for(new,"test","external",12)
