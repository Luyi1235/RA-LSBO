"""Checks for EICB weighting, information boundaries and frozen R5 requests."""
from types import SimpleNamespace as NS
from unittest import TestCase

import numpy as np
from scipy.special import log_ndtr, ndtr
import torch

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.risk_core.cbob import BETA, log_weight
from ra_lsbo.x57_native_slot import acquisition_parts
from ra_lsbo.x57_residual import RiskPolicy
from . import domain, r4, r4_policy, run
from .bank_r5 import exclude_own, signed_probability


class BalancedWeights(TestCase):
    def test_reference_formula_and_gradients(self):
        self.assertEqual(BETA, 1.96)
        grid = np.r_[-100., np.linspace(-8., 8., 513), 100.]
        z = torch.tensor(grid, requires_grad=True)
        rho = ndtr(1.96+grid) - ndtr(-1.96+grid)
        expected = np.minimum(0., log_ndtr(grid)+np.log1p(rho))
        result = log_weight(z)
        np.testing.assert_allclose(result.detach().numpy(), expected, rtol=1.e-12, atol=1.e-12)
        torch.testing.assert_close(log_weight(z, beta=0), torch.special.log_ndtr(z))
        self.assertTrue((result <= 0.).all())
        self.assertTrue((result >= torch.special.log_ndtr(z)).all())
        result.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue(torch.autograd.gradcheck(log_weight, (z[::63],)))

    def test_missing_local_branch_is_not_a_boundary(self):
        router = NS(n=1, index=lambda x: x[:,1].long())
        x = torch.tensor([[.2,0.],[.2,1.]], dtype=torch.double)
        for cold in (False, True):
            model = r4_policy.Margin(x[:1], x.new_zeros(1), torch.tensor([0]), router, None,
                                     "stall_speed", cold, 0)
            post = model.posterior(x[:,None,:])
            self.assertEqual(post.supported.flatten().tolist(), [not cold, False])
            z = -post.mean / post.variance.sqrt()
            weights = log_weight(z, supported=post.supported).exp().flatten()
            self.assertAlmostEqual(weights[0].item(), .5 if cold else ndtr(1.96))
            self.assertEqual(weights[1].item(), .5)

    def test_acquisition_flip_and_raw_probabilities(self):
        # Boundary design with EI 1.2 vs a safe design with EI 1.0.
        def posterior(x):
            mean = -x[..., :1]
            return NS(mean=mean, variance=torch.ones_like(mean), supported=torch.ones_like(mean).bool())

        def factor(p):
            return NS(log_probability=lambda x: x[..., 0]*0. + np.log(p))

        raw = NS(offset=0., scale=1., domain_model=None, success_model=None,
                 required_constraints=("stall_speed", "structure"),
                 constraints={"stall_speed": (NS(posterior=posterior), 0.)},
                 improvement=lambda x: x[..., 0, 1].log())
        wrapped = NS(native=raw, energy=factor(.8), model=None, fit_diagnostics={})
        fitted = r4_policy.BalancedRefinement(wrapped, factor(.7))
        x = torch.tensor([[0., 1.2], [4., 1.]], dtype=torch.double, requires_grad=True)
        scores = fitted.log_acquisition(x[:, None, :])
        # One missing constraint still contributes .5. Neither energy nor reach is boosted.
        np.testing.assert_allclose(scores.detach().exp(), .8*.7*.5*np.array([ndtr(1.96)*1.2, 1.]))
        scores.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        forecasts = acquisition_parts(fitted, x.detach(), ())
        self.assertEqual(forecasts[0]["engineering_probabilities"]["stall_speed"], .5)
        self.assertAlmostEqual(forecasts[0]["p_complete"], .7)
        self.assertAlmostEqual(forecasts[0]["engineering_probabilities"]["usable_energy"], .8)
        policy = RiskPolicy(NS(key=str), False, 1)
        policy.performance("final", ["boundary","safe"], fitted.score(x.detach()), fitted,
                           NS(features=lambda _: x.detach()))
        audit = policy.audit["final"]
        self.assertEqual(audit["winner"], "boundary")
        effect = audit["effects"]["cbob"]
        self.assertTrue(effect["strict_flip"])
        self.assertEqual(effect["alternative"], "safe")
        self.assertAlmostEqual(effect["log_value"], np.log(2*ndtr(1.96)))

    def test_replay_support_and_cold_start(self):
        rows = [dict(feedback=dict(constraints={"stall_speed": 0.})), {}, {}]
        args = (rows, [0], np.array([1,2]), np.array([0,0,1]), np.eye(3))
        np.testing.assert_array_equal(signed_probability(*args, False),
                                      signed_probability(*args, False, cbob=True))
        delta = signed_probability(*args, True, cbob=True) - signed_probability(*args, True)
        np.testing.assert_allclose(delta, [np.log(2*ndtr(1.96)), 0.])

    def test_holdout_by_physical_id(self):
        rows = [dict(candidate_id=k, seed=s, arm=a) for k,s,a in
                [(0,1,"shared"),(1,1,"A"),(2,2,"A"),(3,2,"A")]]
        ledger = rows + [dict(candidate_id=2,seed=1,arm="B")]
        self.assertEqual(exclude_own(rows,ledger,1), [rows[0], rows[3]])


class FrozenProtocol(TestCase):
    def test_same_physical_requests_and_separate_runs(self):
        old, new = [domain.Problem(FROZEN, "unused", revision=domain.R3) for _ in range(2)]
        r4.enable(old)
        r4.enable(new, cbob=True)
        a,b = [run.plan_for(p, "test", "ablation", 12) for p in (old,new)]
        self.assertEqual(set(b)-set(a), {"cbob"})
        self.assertEqual(b["cbob"], r4.CBOB)
        self.assertEqual({k for k in a if a[k]!=b[k]}, {"contract","schema_id"})
        for seed in a["seeds"]:
            for i,c in enumerate(a["rosters"][str(seed)]["points"],1):
                left, right = [run.request_for(p,plan,seed,"shared",i,dict(candidate=c))
                               for p,plan in ((old,a),(new,b))]
                self.assertNotEqual(left.pop("contract"), right.pop("contract"))
                self.assertEqual(left, right)
        self.assertEqual(list(r4.decision_fields({},cbob=True)),
                         list(r4.decision_fields(dict(cbob=r4.CBOB))))
        self.assertNotIn("cbob_log_gain", r4.decision_fields({}))
        r4.enable(new, cbob=True)
        self.assertEqual(b["schema_id"], new.schema_id)
        with self.assertRaises(ValueError):
            r4.enable(new, joint=True)
        with self.assertRaises(ValueError):
            r4.enable(old, joint=True, cbob=True)
        with self.assertRaises(ValueError):
            run.plan_for(new, "test", "external", 12)
