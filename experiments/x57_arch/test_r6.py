"""Tests for the optional rank dependence model and causal acquisition audit."""
import math
from types import SimpleNamespace as NS
from unittest import TestCase

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
import torch

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.risk_core.joint import coefficient, improvement_weight, innovation, log_factor
from . import domain, r4, r6_policy, run
from .bank_r5 import signed_probability, summarize


class Joint(TestCase):
    def test_numerical_oracle_and_tails(self):
        # Integrate the conditional joint payoff directly, even in the upper tail.
        for t in (-40., -5., -1., 0., 1., 4., 7., 10.):
            for q, theta in ((.05, -.95), (.55, .7), (1., -.4)):
                def payoff(z):
                    return (z-t)*math.exp(-.5*z*z)
                def conditional(z):
                    return payoff(z)*q*(1.+theta*(1.-q)*(2.*ndtr(z)-1.))
                def integrate(f):
                    return quad(f, max(-12., t), max(12., t+8.), epsabs=1.e-50)[0]
                z = torch.tensor(t, dtype=torch.double, requires_grad=True)
                a = log_factor(z, z.new_tensor(q).log(), theta).exp()
                self.assertAlmostEqual(a.item(), integrate(conditional)/(q*integrate(payoff)), places=9)
                a.backward()
                self.assertTrue(torch.isfinite(z.grad))
        x = torch.tensor([-1.e20, -1., 0., 9., 1.e20], requires_grad=True)
        w = improvement_weight(x)
        self.assertTrue(((w >= 0.) & (w <= 1.)).all())
        w.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_posterior(self):
        self.assertEqual(coefficient([]), 0.)
        self.assertAlmostEqual(coefficient([.6]), .2)
        self.assertAlmostEqual(coefficient([.6, -.6]), 0.)
        self.assertGreater(coefficient([.75]*56), .9)
        self.assertAlmostEqual(innovation(2., .3, .8, 2.6, False),
                               innovation(-1., .6, .8, .2, False))
        with self.assertRaises(ValueError):
            innovation(0., -1., .5, 1., True)

    def test_flip_both_directions(self):
        # Compare two normal improvement distributions with a common t=0.
        # A higher-variance, less feasible proposal only wins for positive dependence.
        p = torch.tensor([.2,.9], dtype=torch.double)
        t = torch.zeros_like(p)
        for direction, scale in ((1., 4.4), (-1., 4.6)):
            independent = (p*p.new_tensor([scale, 1.])).log()
            revised = independent + log_factor(t, p.log(), coefficient([direction*.8]*6))
            self.assertNotEqual(int(independent.argmax()), int(revised.argmax()))
            self.assertTrue(torch.equal(independent, independent + log_factor(t, p.log(), 0.)))

    def test_observation_scope(self):
        def obs(k, y, ok):
            return dict(key=k, score=y, feedback=dict(completion=True, usable=ok, constraints={"g": -1.}),
                        proposal=dict(joint_forecast=dict(mean=2., sd=.1, q=.8)))
        a, b = obs(1, 3., False), obs(2, 1., False)
        history = [a, b, dict(a, proposal={}), dict(a, power_chain_failure={}),
                   dict(a, feedback=dict(a["feedback"], completion=False)),
                   dict(a, feedback=dict(a["feedback"], stall_quarantine="invalid")),
                   dict(a, feedback=dict(a["feedback"], constraints={"g":None}))]
        local = r6_policy.fit_history(history, lambda r: r["key"])
        self.assertLess(local[1][0], 0.)
        self.assertGreater(local[2][0], 0.)
        self.assertEqual(local[1][1], 1)
        self.assertEqual(local[1], r6_policy.fit_history([a], lambda r: 1)[1])
        self.assertAlmostEqual(r6_policy.fit_history(history, lambda r: 0)[0][0], 0.)

    def test_conditional_not_double_counted_and_routed(self):
        class Model:
            def posterior(self, z):
                return NS(mean=z[..., :1], variance=torch.ones_like(z[..., :1]))

        class Resource:
            branch_only=True
            router=NS(index=lambda z: z[:, 1].long())

            @staticmethod
            def forecast(x):
                a = x[..., 0]*0.
                return a+math.log(.2), a+math.log(.4), a, a, a

        class EI:
            best_f = .1

            def __call__(self, z):
                return z[..., 0, 0]*0.-4.

        model = Model()
        raw = NS(offset=0., scale=1., model=model, std=2., mean=3., improvement=EI(),
                 domain_model=None, success_model=None,
                 required_constraints=["a","missing"], constraints={"a":(model,0.)})
        native = NS(native=raw, energy=Resource(), fit_diagnostics={}, model=model,
                    log_acquisition=lambda x: x[..., 0, 0]*0.-4.)
        fitted = r6_policy.JointRefinement(native, NS(log_probability=lambda x: x[..., 0]*0.), {1:(.8,9)})
        x = torch.tensor([[[0., 1.]], [[0., 2.]]], dtype=torch.double, requires_grad=True)
        data = fitted.components(x)
        self.assertEqual(data["n"].tolist(), [9,0])
        self.assertTrue(torch.allclose(data["q"], x.new_full((2,), .125)))
        self.assertEqual(data["sd"].tolist(), [2.,2.])
        self.assertEqual(data["mean"].tolist(), [3.,3.])
        a = fitted.log_acquisition(x)
        self.assertEqual(a.shape, (2,))
        reference = -4. + math.log(.2*.5*.5)
        self.assertGreater(a[0].item(), reference)
        self.assertAlmostEqual(a[1].item(), reference)
        a.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_margin_scope(self):
        rows = [dict(feedback=dict(constraints={"stall_speed": 1.})), {}, {}]
        ids = np.array([1, 1, 2])
        kernel = .9*np.ones((3,3))+.1*np.eye(3)
        # The two unrevealed candidates do not even have labels.
        p = signed_probability(rows, [0], np.array([1,2]), ids, kernel, False)
        self.assertLess(p[0], p[1])

    def test_protocol(self):
        def make(joint):
            p = domain.Problem(FROZEN, "unused", revision=domain.R3)
            r4.enable(p, joint=joint)
            plan = run.plan_for(p, "test", "ablation", 12)
            r4.enable(p, joint=joint)
            self.assertEqual(plan["schema_id"], p.schema_id)
            return plan
        a, b = make(False), make(True)
        self.assertNotIn("joint", a)
        self.assertEqual(b["joint"], r4.JOINT)
        self.assertNotEqual(a["contract"], b["contract"])
        for field in ("seeds","arms","rosters","expected_calls","study","checkpoints","search"):
            self.assertEqual(a[field], b[field])
        self.assertEqual(list(r4.decision_fields({},joint=True)),
                         list(r4.decision_fields(dict(joint_forecast=None))))


    def test_paired_audit_keeps_real_and_shadow_rewards_separate(self):
        step = dict(warm=True, opportunity=True,
                    picks=dict(product=2, joint=3, masked=4, implicit=2),
                    gain=dict(product=.1, joint=.05, masked=1., implicit=.1))
        rows = [dict(seed=s, arm=arm, coupled=flag, best=[2.]*4, auc=2.-.1*flag, first=1,
                     first_best=9, stops=0, steps=[step])
                for arm in run.ARMS for s in (1,2) for flag in (False,True)]
        result = summarize(rows)
        self.assertEqual(result["arms"]["RA-LSBO"]["product"]["auc"], 2.)
        self.assertEqual(result["same_history"]["masked"]["alternative_gain_sum"], 2.)
        self.assertEqual(result["same_history"]["joint"]["alternative_worse"], 2)
        self.assertEqual(result["same_history"]["implicit"]["changed"], 0)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

    def test_cold_novelty_has_no_fictitious_labels_or_cross_branch_penalty(self):
        from ra_lsbo.risk_core.joint import unresolved_log_novelty
        x = torch.tensor([[0.],[.05],[.5],[1.]], dtype=torch.double, requires_grad=True)
        missing = x.detach()[:1]
        a = unresolved_log_novelty(x, missing)
        self.assertTrue((a[1:] > a[:-1]).all())
        self.assertTrue((a <= 0.).all())
        self.assertTrue(torch.equal(unresolved_log_novelty(x, missing[:0]), torch.zeros_like(a)))
        local = unresolved_log_novelty(x, missing, query_groups=torch.tensor([1,2,1,2]),
                                       missing_groups=torch.tensor([1]))
        self.assertTrue(torch.equal(local[::2], a[::2]))
        self.assertEqual(local[1::2].tolist(), [0.,0.])
        local.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
