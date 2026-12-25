"""Fast checks with NumPy. The tensor test requires the actual R9 environment."""
from unittest import TestCase
from importlib.util import find_spec
from types import SimpleNamespace
import numpy as np
from .process_gate import ShadowEnergyMixin, ShadowReachMixin, check_decision_trace
from ra_lsbo.risk_core.boundary import log_bonus


class Forecast:
    def log_probability(self, x):
        return np.log(x[..., 0])


class TestEnergy(ShadowEnergyMixin, Forecast):
    __test__ = False


class TestReach(ShadowReachMixin):
    __test__ = False


class TestDecision(TestCase):
    def test_shapes_and_shadow(self):
        for shape in ((12, 7), (12, 1, 7), (1, 7)):
            x = np.random.default_rng(312).uniform(.001, .999, shape)
            a = TestEnergy()
            b = TestReach()
            np.testing.assert_allclose(a.forecast_log_probability(x), np.log(x[..., 0]))
            for t in (a.log_probability(x), b._log_probability(x), b.log_arrival_probability(x)):
                self.assertEqual(t.shape, shape[:-1])
                np.testing.assert_array_equal(t, 0.)
                np.testing.assert_array_equal(log_bonus(t), 0.)

    def test_winner_and_common_margins(self):
        x = np.array([[.2], [.9], [.9]])
        g = np.log([.90, .90, .01])
        u = np.log([.80, .60, .99])
        def rank(y, model):
            z = model.log_probability(y)
            return (g+z).argmax(), (u+g+log_bonus(g)+z+log_bonus(z)).argmax()
        self.assertEqual(rank(x, Forecast()), (1, 1))
        self.assertEqual(rank(x, TestEnergy()), (0, 0))
        self.assertEqual(rank(1-x, TestEnergy()), (0, 0))

    def test_audit(self):
        for pair in (("cold_raw","cold"), ("raw","final")):
            def row():
                return dict(effects={k:dict(log_value=0., alternative_log_value=0.,
                                             strict_flip=False,branch_set_changed=False)
                                     for k in ("completion","usable_energy","resource_bonus",
                                               "objective_shift","engineering_bonus")})
            for k in ("completion","usable_energy","resource_bonus"):
                if pair[0]=="cold_raw" and k=="resource_bonus":
                    continue
                for s in pair:
                    for field in ("log_value","alternative_log_value","strict_flip","branch_set_changed"):
                        trace={a:row() for a in pair}
                        check_decision_trace(trace)
                        trace[s]["effects"][k][field]=1
                        with self.assertRaises(ValueError):
                            check_decision_trace(trace)
        with self.assertRaises(ValueError):
            check_decision_trace({})

    def test_tensor_r9_refinement(self):
        if not find_spec("torch"):
            self.skipTest("Needs R9 torch environment")
        import torch
        from .r4_policy import ShadowEnergy, ShadowReach, StandardizedRefinement
        en = object.__new__(ShadowEnergy)
        en.supported=lambda f: torch.ones_like(f[...,0],dtype=torch.bool)
        re = object.__new__(ShadowReach)
        re.log_probability=lambda f: re._log_probability(f)
        x = torch.tensor([[[.35,.7]],[[.60,.8]]],dtype=torch.double,requires_grad=True)
        raw=SimpleNamespace(improvement=True, domain_model=None, success_model=None,
                            offset=0.,scale=1.,required_constraints=["g"],constraints={})
        fit=StandardizedRefinement(SimpleNamespace(native=raw,energy=en,model=None,fit_diagnostics={}),re)
        fit.objective_score=lambda _,v: v[...,0].squeeze(-1)
        y=fit.log_acquisition(x)
        torch.testing.assert_close(y, x[:,0,0]-np.log(2.))
        grad,=torch.autograd.grad(y.sum(),x)
        torch.testing.assert_close(grad,torch.tensor([[[1.,0.]],[[1.,0.]]],dtype=torch.double))
        for value in (en.log_probability(x), re._log_probability(x), re.log_arrival_probability(x)):
            g,=torch.autograd.grad(value.sum(),x)
            torch.testing.assert_close(g,torch.zeros_like(g))
