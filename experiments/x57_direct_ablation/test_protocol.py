"""No physical solver, no external archives."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from experiments.x57_response_risk_pilot.check_posterior import check_moments
from experiments.x57_direct_ablation.adapter import Neutral, Ablation
from ra_lsbo.risk_core.observations import OutputObservation
from ra_lsbo.x57_response_energy import (ResponseEnergyPosterior, Component, REMAINING_SETTINGS,
                                          CRUISE_SETTINGS)
from ra_lsbo.x57_cold_risk import BranchTimingGP, X57TimingGP, _kernel
from ra_lsbo.risk_core.mixed_gp import MixedGPSettings


class Protocol(TestCase):
    def test_complete_only_has_no_partial_channel(self):
        x = torch.zeros((2,2),dtype=torch.double)
        rep = SimpleNamespace(features=lambda c:x)
        rows = [dict(evaluation=i,candidate_id=str(i),feedback=dict(completion=False)) for i in (1,2)]
        with patch("ra_lsbo.x57_response_energy.evidence", side_effect=AssertionError("read partial response")):
            head = ResponseEnergyPosterior(rep,[0,1],rows,19,(0.,1.),hierarchy=False,complete_only=True)
        for c in (head.cruise,head.remaining):
            self.assertEqual((len(c.exact),len(c.intervals)),(0,0))
        self.assertTrue(torch.isfinite(head.log_probability(x)).all())

    def test_branch_covariance(self):
        for hierarchy,settings in ((True,CRUISE_SETTINGS),(False,REMAINING_SETTINGS)):
            x = torch.tensor([[.1,0.,0.,0.],[.4,0.,0.,0.],[.1,0.,0.,1.]],dtype=torch.double)
            if not hierarchy:
                x=x[:,[0,3]]
            mu=settings.prior_mean
            obs=[OutputObservation("exact","a",value=mu-.01),OutputObservation("interval","b",lower=mu),
                 OutputObservation("exact","c",value=mu+.03)]
            head=Component(x,obs,7,settings,hierarchy,branch_only=True)
            scores=head.kernel(x,x)
            self.assertEqual(scores[0,2].item(),0.)
            self.assertGreater(scores[0,1].item(),0.)
            np.testing.assert_allclose(scores.numpy(),head.model._kernel(x.numpy(),x.numpy()))
            q=x.clone().requires_grad_(True)
            check_moments(head,q)
            m,v=head.moments(q.unsqueeze(-2))
            (m+v).sum().backward()
            self.assertTrue(torch.isfinite(q.grad).all())
            ref=Component(x[:2],obs[:2],7,settings,hierarchy,branch_only=True)
            torch.testing.assert_close(head.moments(x[:2])[0],ref.moments(x[:2])[0],atol=1e-6,rtol=1e-6)

    def test_completion_fit_matches_query(self):
        x=np.array([[.1,0.,0.,0.],[.1,0.,0.,1.],[.7,0.,0.,0.]])
        vals=[OutputObservation("interval",str(i),upper=0.) for i in range(3)]
        for cls,block in ((BranchTimingGP,True),(X57TimingGP,False)):
            model=cls(x,vals,seed=2,settings=MixedGPSettings(length_scale=(.5,1.,1.,1.)))
            k=model._kernel(x,x)
            np.testing.assert_allclose(k,_kernel(torch.tensor(x),torch.tensor(x),.5,block).numpy())
            self.assertEqual(bool(k[0,1]==0),block)
            self.assertGreater(k[0,2],0.)

    def test_control_only_exact(self):
        rows=[dict(evaluation=i,candidate_id=str(i),feedback=dict(completion=i==1,
              constraints={"usable_energy":-.08 if i==1 else .05})) for i in (1,2)]
        dummy=SimpleNamespace(variant="no_risk_head",history=rows,seed=0,
                              optimizer=SimpleNamespace(observations=[SimpleNamespace(candidate=i) for i in range(2)]))
        x=torch.zeros((2,2),dtype=torch.double)
        head=Ablation._fit_energy(dummy,SimpleNamespace(features=lambda c:x),(0.,1.))
        self.assertEqual((len(head.exact),len(head.intervals)),(1,0))
        self.assertEqual(Neutral.log_probability(x.unsqueeze(1)).shape,(2,1))
        self.assertEqual(Neutral.log_probability(x).abs().sum().item(),0.)
