"""Regression checks with no aircraft dispatch."""
from collections import Counter
from copy import deepcopy
from dataclasses import make_dataclass
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import math
import numpy as np

from experiments.x57_case_c_payload.prepare import FROZEN
from experiments.x57_case_b_formal.check import synthetic
from ra_lsbo.x57_energy_stop import first_crossing, verified_stop, DISPATCH_WH, CAP_WH
from ra_lsbo.x57_response_energy import evidence
from . import domain, hardware, physics, run, policies


class Revision(TestCase):
    def setUp(self):
        self.p=domain.Problem(FROZEN,"unused",revision=domain.R3)
        self.plan=run.plan_for(self.p,"test","qualify",12)
        self.x=self.plan["rosters"]["0"]["points"]

    def pick(self,i):
        return dict(candidate=self.x[i],phase="initial",proposal={})

    def task(self,i):
        return run.request_for(self.p,self.plan,0,"shared",i+1,self.pick(i))

    def test_common_domain(self):
        self.assertEqual((self.plan["battery_cap_Wh"],self.plan["dispatch_cap_Wh"]),(47000.,45000.))
        for i in range(12):
            t=self.task(i)
            self.assertEqual(t["study_revision"],domain.R3)
            self.assertEqual(t["payload_kg"],61.5 if i<4 else 82.)
            self.assertEqual(t["installed"]["main"]["motor_kg"],40.)
            self.assertEqual(t["precheck"]["span_min"],9.2-math.sqrt((10.75,11.,11.5)[i//4]*(9.2 if i<4 else 9.5)))
            nominal=domain.installed(t["point"],t["config"]["geometry"],domain.R3)
            self.assertEqual(hardware.check_task(t,nominal),t["installed"])
            if i%4 in (2,3):
                self.assertEqual(t["case_b_installation"],hardware.R3_INSTALLATION)
        older=domain.Problem(FROZEN,"unused",revision=domain.R2)
        self.assertLess(domain.installed(self.x[5],older.config["geometry"])["main"]["motor_kg"],40.)
        self.assertGreater(domain.layout(self.x[0],older.config["geometry"],domain.R2)[2]["span_min"],0.)
        self.assertLess(self.task(0)["precheck"]["span_min"],0.)

    def test_rosters(self):
        plan=run.plan_for(self.p,"test","ablation",12)
        counts=Counter()
        for seed,roster in plan["rosters"].items():
            xs=roster["points"]
            self.assertEqual(len({x["continuous"]["payload_kg"] for x in xs[:3]}),1)
            for off in (0,3):
                self.assertEqual({x["discrete"]["prop_layout"] for x in xs[off:off+3]},set(domain.LAYOUTS))
            for i,x in enumerate(xs):
                t=run.request_for(self.p,plan,int(seed),"shared",i+1,dict(candidate=x))
                self.assertGreaterEqual(t["payload_kg"],71.75 if 3<=i<6 else 41.)
                counts[x["discrete"]["prop_layout"]]+=1
        self.assertEqual(sorted(counts.values()),[16]*3)

    def test_payload_scoping(self):
        from experiments.x57_case_b_transport import payload
        with self.assertRaises(ValueError):
            payload.payload(82.)
        for i in (4,5,6):
            row=policies.fixture(self.p,0,"shared",1,self.pick(i),False)
            self.assertAlmostEqual(row["kg_per_kWh"],82000./row["feedback"]["objective_Wh"])
            self.assertEqual(row["mass"]["payload_kg"],82.)

    def test_pair_comparison(self):
        rows=[policies.fixture(self.p,0,"shared",1,self.pick(i),False) for i in range(12)]
        rows[1]["feedback"]["usable"]=False
        rows[6]["feedback"]["usable"]=False
        a,b,c=run.matched_diagnostics(rows)
        self.assertIsNone(a["dual_minus_dep_pct"])
        self.assertFalse(a["within_3pct"])
        self.assertIsNone(b["dual420"])
        self.assertAlmostEqual(b["dual_minus_dep_pct"],0.)
        self.assertTrue(c["within_3pct"])

    def test_stop_and_mask(self):
        for i in (0,1,2):
            r=policies.fixture(self.p,0,"shared",4,self.pick(i),False)
            raw=r["worker_result"]
            self.assertEqual(verified_stop(raw)["terminal_energy_cap_Wh"],DISPATCH_WH)
            self.assertIsNone(r["feedback"]["completion"])
            self.assertIsNone(r["kg_per_kWh"])
            self.assertEqual([v.kind for v in evidence(r)],["exact","interval"])
            tamper=deepcopy(raw)
            tamper["metrics"].pop("dispatch_cap_Wh")
            self.assertIsNone(verified_stop(tamper))
            full=policies.fixture(self.p,0,"shared",1,self.pick(i),False)
            cx,hx=evidence(full)
            self.assertAlmostEqual((cx.value+hx.value)*CAP_WH,full["worker_result"]["metrics"]["terminal_energy_Wh"])
            self.assertAlmostEqual(full["feedback"]["constraints"]["usable_energy"],
                                   (cx.value+hx.value)*CAP_WH/DISPATCH_WH-1)

    def test_physical_hook(self):
        m=NS(design_constraints=lambda c,d:{"flutter":-.2,"span_min":.5})
        worker=NS()
        physics.dispatch_and_span(m,worker)
        c=self.task(0)["candidate"]["continuous"]
        self.assertAlmostEqual(m.design_constraints(c,{})["span_min"],self.task(0)["precheck"]["span_min"])
        seg=synthetic(self.task(0),True)["metrics"]["mission_solver_segments"]
        seg[-1]["electrical_summary"][0].update(terminal_energy_Wh=3000.,minimum_terminal_power_W=10000.)
        self.assertIsNone(worker.first_crossing(seg))
        seg[-1]["electrical_summary"][0]["terminal_energy_Wh"]+=1.
        self.assertIsNone(first_crossing(seg))
        self.assertEqual(worker.first_crossing(seg)["terminal_energy_lower_Wh"],45001.)
        metrics=worker.stopped_metrics(seg,{})
        self.assertEqual(metrics["usable_terminal_energy_Wh"],47000.)
        self.assertEqual(metrics["dispatch_cap_Wh"],45000.)
        result=make_dataclass("Result","mission_energy_Wh feasible status constraints metrics".split())
        x=result(44000.,False,"constraint_violation",dict(span_min=.5,soc=-.1),dict(span_m=9.5))
        evaluator=NS(evaluate_candidate=lambda:x)
        physics.common_span(evaluator)
        self.assertTrue(evaluator.evaluate_candidate().feasible)
        x.constraints["soc"]=.1
        self.assertFalse(evaluator.evaluate_candidate().feasible)

    def test_last_segment_over_reserve(self):
        def over(task,*args):
            raw=synthetic(task)
            m=raw["metrics"]
            scale=45001./m["terminal_energy_Wh"]
            m["terminal_energy_Wh"]=45001.
            raw["constraints"]["usable_energy"]=45001./CAP_WH-1.
            for s in m["mission_solver_segments"]:
                b=s["electrical_summary"][0]
                for k in ("terminal_energy_Wh","minimum_terminal_power_W","maximum_terminal_power_W"):
                    b[k]*=scale
            return raw
        with patch("experiments.x57_case_b_formal.check.synthetic",over):
            row=policies.fixture(self.p,0,"shared",1,self.pick(0),False)
        self.assertTrue(row["feedback"]["completion"])
        self.assertFalse(row["feedback"]["usable"])
        self.assertGreater(row["feedback"]["constraints"]["usable_energy"],0.)
        self.assertEqual([v.kind for v in evidence(row)],["exact","exact"])


class Native(TestCase):
    def test_trend_sign_gradient_and_missing(self):
        import torch
        from ra_lsbo.x57_native_slot import transport_trend
        v=NS(name="payload_kg",bounds=(41.,61.5))
        rep=NS(space=NS(continuous=[v]),version=1,grammar=None,model=NS(encode=None),
               features=lambda xs:torch.zeros((len(xs),3)))
        def obs(p,e):
            return NS(candidate=NS(continuous={"payload_kg":p}),
                      result=NS(has_objective=lambda:e is not None,objective=-p/e if e else None))
        rows=[obs(41.,43.),obs(50.,44.),obs(61.,45.),obs(60.,None)]
        before=torch.random.get_rng_state()
        head=transport_trend(rows,rep).model.performance
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        x=torch.tensor([[.5,0.,1.]],dtype=torch.double,requires_grad=True)
        loss=head(x).sum()
        loss.backward()
        self.assertAlmostEqual(loss.item(),-51.25/44.)
        np.testing.assert_allclose(x.grad.numpy(),[[-20.5/44.,0.,0.]])

    def test_shared_kernel(self):
        import torch
        from ra_lsbo.x57_response_energy import Component, CRUISE_SETTINGS, OutputObservation
        x=torch.tensor([[0.,.3,.5,1.,1.,1.,.1,1.,0.,1.],[.4,.3,.5,1.,1.,1.,.3,1.,0.,2.],
                        [.9,.6,.4,1.,1.,1.,.3,1.,0.,2.]],dtype=torch.double)
        obs=[OutputObservation("exact",str(i),value=v) for i,v in enumerate((.79,.81,.88))]
        for blocked in (False,True):
            fit=Component(x,obs,0,CRUISE_SETTINGS,True,blocked,axes=3,subspace=(0,1,2))
            k=fit.kernel(x,x)
            np.testing.assert_allclose(fit.model._kernel(x.numpy(),x.numpy()),k.numpy(),atol=1e-12)
            np.testing.assert_allclose(k.diag().numpy(),CRUISE_SETTINGS.signal_variance)
            self.assertTrue(np.linalg.eigvalsh(k.numpy()).min()>=-1e-12)
            self.assertEqual(bool(k[0,1]==0.),blocked)
            query=x.clone().requires_grad_()
            mu,var=fit.moments(query)
            (mu+var).sum().backward()
            self.assertTrue(torch.isfinite(query.grad).all().item())


class Qualification(TestCase):
    def test_qualification(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from . import test_arch
        p=domain.Problem(FROZEN,"unused",revision=domain.R3)
        plan=run.plan_for(p,"test","qualify",12)
        def current(row):
            return dict(row,low_speed=dict(selected="current")) if "hardware_probe" in row else row
        with TemporaryDirectory() as tmp, patch.object(run.base,"evaluate",test_arch.Study.simulated_worker()), \
                patch.object(run.current_feedback,"apply",current):
            folder=Path(tmp)/"x57-arch-b-qualify-test"
            folder.mkdir()
            run.Campaign(folder,plan,p,None,False).qualify()
            report=run.base.read(folder/(folder.name+"-n12")/"report.json")
            self.assertEqual([x["payload_kg"] for x in report["matched_performance"]],[61.5,82.,82.])
            self.assertEqual(report["revision"],domain.R3)
            self.assertTrue(report["qualified"])
