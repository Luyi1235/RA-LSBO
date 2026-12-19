"""No production dispatch. Test the generic estimator, domain hooks, and panel archive."""
from contextlib import nullcontext, redirect_stdout
import gzip
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.risk_core.staged import PrefixGP, fuse, calibration
from . import domain, integration, physics, policies, r4, r5_panel, run, staged_energy, test_arch


class Resource(TestCase):
    def test_different_horizons_and_unobserved_suffix(self):
        x=torch.tensor([[0.],[.1],[.7],[1.]],dtype=torch.double)
        kernel=lambda a,b: torch.exp(-((a[:,None]-b)**2).sum(-1))
        for steps in (2,5,9):
            paths=[[v/steps]*steps for v in (.85,.83,.97)]
            paths.append([1.04/(steps-1)]*(steps-1))
            gp=PrefixGP(x,paths,steps,kernel)
            self.assertEqual((gp.n_prefix,gp.n_complete),(1,3))
            t=torch.tensor([[.45],[.81]],dtype=torch.double,requires_grad=True)
            pe,pr=gp.logs(t)
            self.assertTrue((pe<=pr).all())
            (pe+pr).sum().backward()
            self.assertTrue(torch.isfinite(t.grad).all())
            with self.assertRaises(ValueError):
                PrefixGP(x,paths[:-1]+[[.2]],steps,kernel)
        cold=PrefixGP(x[:1],[[1.03]],2,kernel)
        self.assertAlmostEqual(cold.logs(x)[0].exp()[0].item(),.5)

    def test_nested_events_bidirectional_and_gradients(self):
        p=torch.tensor([.01,.2,.5,.91],dtype=torch.double,requires_grad=True)
        g=p+(1.-p)*.2
        b=torch.tensor([.7,.1,.6,.04],dtype=p.dtype)
        at_zero,_=fuse(p.log(),g.log(),b.log(),0.)
        torch.testing.assert_close(at_zero.exp(),p)
        joint,pool=fuse(p.log(),g.log(),b.log(),.5)
        torch.testing.assert_close(joint.exp()/pool.exp(),p/g)
        self.assertTrue((joint<=pool).all() and joint[0]>p[0].log() and joint[-1]<p[-1].log())
        joint.sum().backward()
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_probability_reporting_never_returns_an_acquisition_ratio(self):
        from ra_lsbo.risk_core.completion_refinement import RiskWeightedRefinement
        x=torch.tensor([.1,.2],dtype=torch.double)
        native=NS(model=None,fit_diagnostics={},solver_probabilities=lambda x:{})
        ratio=NS(log_probability=lambda z:torch.full_like(z,math.log(2.)),
                 log_arrival_probability=lambda z:torch.full_like(z,math.log(.75)))
        model=RiskWeightedRefinement(native,ratio)
        np.testing.assert_allclose(model.solver_probabilities(x)["success"],.75)

    def test_calibration_targets_and_disabled_head(self):
        base=[(.4,0.,.1,.9,1.)]
        a,b,w=calibration(base)
        self.assertLess(a,0.)
        self.assertGreater(b,0.)
        self.assertGreater(w,.5)
        self.assertEqual(calibration([(.4,0.,None,None,1.)]),(a,0.,.5))
        self.assertEqual(calibration([]),(0.,0.,.5))


class Panel(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=domain.Problem(FROZEN,"unused",revision=domain.R3)
        r4.enable(cls.p)
        cls.plan=run.plan_for(cls.p,"test",r5_panel.STAGE,12)
        cls.pts=cls.plan["rosters"]["0"]["points"]

    def test_controls(self):
        self.assertFalse(self.plan["arms"])
        self.assertEqual(self.plan["expected_calls"],12)
        self.assertEqual([v["discrete"]["lift_count"] for v in self.pts],[4]*6+[8,4]*3)
        for j,x in enumerate(self.pts,1):
            t=run.request_for(self.p,self.plan,0,"shared",j,dict(candidate=x))
            self.assertEqual(t["installed_drag"],integration.SPEC)
            self.assertNotIn("r3_tail_diagnostic",t)
            self.assertEqual(integration.fraction(t,"ICA"),0.)
            self.assertEqual(integration.fraction(t,"cruise"),.04)
            self.assertEqual(integration.fraction(t,"Baseleg"),0.)
            with self.assertRaises(ValueError):
                integration.fraction(dict(t,installed_drag=dict(integration.SPEC,reduction=.2)),"cruise")
        for layout in (domain.TIP,domain.DEP):
            t=dict(mode="arch_B",study_revision=domain.R3,point=dict(discrete=dict(prop_layout=layout)))
            self.assertNotIn("installed_drag",integration.attach(t))

    def test_both_drag_representations_and_folded_penalty(self):
        q=np.array([[700.],[800.]])
        drag=NS()
        force=np.zeros((2,3))
        c=NS(freestream=NS(dynamic_pressure=q),aerodynamics=NS(coefficients=NS(drag=drag)),
             frames=NS(wind=NS(force_vector=force)))
        def native(seg):
            drag.total=np.full_like(q,.04)
            force[:,0]=-q[:,0]*10.*.04
            force[:,2]=-50.
        it=NS(unknowns=NS(network=lambda seg:None),conditions=NS(aerodynamics=native))
        seg=NS(tag="cruise",process=NS(iterate=it),state=NS(conditions=c),
               analyses=NS(aerodynamics=NS(vehicle=NS(reference_area=10.))))
        physics.apply_controls(seg,None,[],[],0.,.01,{},.04)
        for _ in range(2):
            it.conditions.aerodynamics(seg)
            np.testing.assert_allclose(force[:,0],-q[:,0]*(.4*.96+.01))
            np.testing.assert_allclose(force[:,2],-50.)
            np.testing.assert_allclose(drag.total,.04*.96+.001)
            audit=integration.audit(seg,.04)
            self.assertAlmostEqual(audit["native_cd"],.04)
        task=run.request_for(self.p,self.plan,0,"shared",1,dict(candidate=self.pts[0]))
        phase=dict(segment="cruise",command=0.,installed_drag=audit,residual_CdA_m2=.01,
                   aero=dict(vehicle_ref_m2=10.,total_CdA_m2=.394))
        integration.verify(task,[phase])
        phase["installed_drag"]["rate"]=0.
        with self.assertRaises(ValueError):
            integration.verify(task,[phase])

    def test_mask_and_missing(self):
        r=policies.fixture(self.p,0,"shared",4,dict(candidate=self.pts[0],phase="initial",proposal={}),False)
        self.assertGreater(sum(staged_energy.increments(r,True)),1.)
        self.assertIsNone(staged_energy.increments(r,False))
        missing=dict(r,feedback=dict(r["feedback"],outcome="invalid_propulsion_power"))
        self.assertIsNone(staged_energy.increments(missing,True))
        with self.assertRaises(ValueError):
            staged_energy.increments(dict(r,worker_result={}),True)

    def test_isolated_panel_and_resume(self):
        locks=NS(locked=lambda path:nullcontext())
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":locks}), \
                patch.object(run.base,"evaluate",side_effect=test_arch.Study.simulated_worker()) as worker:
            root=Path(tmp)/"x57-arch-b-r5panel-test"
            root.mkdir()
            for _ in range(2):
                run.Campaign(root,self.plan,self.p,None,False).run(64)
            self.assertEqual(worker.call_count,12)
            node=root/(root.name+"-n12")
            data=list(map(json.loads,gzip.decompress((node/"calls.jsonl.gz").read_bytes()).splitlines()))
            self.assertTrue(all(v["diagnostic_only"] and v["score"] is None and
                                v["feedback"]["optimization_loss"] is None for v in data))
            self.assertFalse(json.loads((node/"report.json").read_bytes())["authorize_ablation"])
            self.assertEqual(len((node/"pairs.csv").read_text().splitlines()),13)
            with self.assertRaises(ValueError):
                r4.objective(data[0])
