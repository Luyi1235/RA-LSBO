"""Contract, routing and recovery tests. No physical dispatch."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.support_search import schedule, SupportSearch
from . import domain, hardware, physics, policies, run, analysis, test_arch


class Revision(TestCase):
    def setUp(self):
        self.p=domain.Problem(FROZEN,"unused",revision=domain.R2)

    def test_shared_design(self):
        p=self.p
        plan=run.plan_for(p,"test","ablation",12)
        self.assertNotEqual(p.schema_id,domain.Problem(FROZEN,"unused").schema_id)
        self.assertEqual(len(p.space.continuous),20)
        self.assertEqual(plan["expected_calls"],1392)
        self.assertIsNone(plan["low_speed"]["reuse_source"])
        counts=Counter()
        for seed in run.SEEDS:
            xs=plan["rosters"][str(seed)]["points"]
            first=xs[:3]
            self.assertEqual(set(x["discrete"]["prop_layout"] for x in first),set(domain.LAYOUTS))
            for v in p.space.continuous:
                if "prop_layout" not in v.active_when:
                    self.assertEqual(len({x["continuous"][v.name] for x in first}),1)
            self.assertEqual(len({x["discrete"]["wing_airfoil"] for x in first}),1)
            for pos,x in enumerate(xs,1):
                counts[x["discrete"]["prop_layout"]]+=1
                task=run.request_for(p,plan,seed,"shared",pos,dict(candidate=x))
                self.assertNotIn("lift_total_N",task["candidate"]["continuous"])
                self.assertNotIn("auxiliary_motor_size",task["precheck"])
                hardware.check_task(task,domain.installed(x,p.config["geometry"]))
                if seed==run.SEEDS[0]:
                    fixture=policies.fixture(p,seed,"shared",pos,
                        dict(candidate=x,phase="initial",proposal={}),False)
                    self.assertEqual(fixture["candidate_id"],task["design"])
        self.assertEqual(sorted(counts.values()),[16]*3)
        with TemporaryDirectory() as tmp:
            marker=Path(tmp)/"reused.json"
            marker.write_text("{}")
            with self.assertRaises(ValueError):
                run.reuse_observation(None,p,plan,None,None,Path(tmp))

    def test_equal_geometry_and_load(self):
        p=self.p
        plan=run.plan_for(p,"test","qualify",12)
        self.assertEqual(plan["expected_calls"],12)
        probes=plan["rosters"]["0"]["points"]
        for k in (2,6,10):
            xl,xh=probes[k:k+2]
            l,h=[run.request_for(p,plan,0,"shared",i+1,dict(candidate=probes[i])) for i in (k,k+1)]
            self.assertEqual(l["stations"],h["stations"])
            self.assertNotEqual(l["candidate_id"],h["candidate_id"])
            self.assertEqual(l["candidate"],h["candidate"])
            self.assertLess(l["installed"]["delta_kg"],h["installed"]["delta_kg"])
            for task,total in ((l,420.),(h,630.)):
                a=task["hardware_probe"]
                self.assertEqual(a["each_N"]*xl["discrete"]["lift_count"],total)
                self.assertTrue(.80<=a["diameter_ratio"]<=1.)
                self.assertEqual(physics.phase_command("ICA",xl["continuous"]),.94)
                tamper=deepcopy(task)
                tamper["hardware_probe"]["total_N"]+=1
                with self.assertRaises(ValueError):
                    hardware.check_task(tamper,domain.installed(task["point"],p.config["geometry"]))
            self.assertLessEqual(l["hardware_probe"]["nacelle_m"],h["hardware_probe"]["nacelle_m"])
        x=deepcopy(probes[3])
        c=x["continuous"]
        c.update(lift_diameter=.45,lift_rpm=4500.)
        bad=p.precheck(x)
        self.assertGreater(bad["auxiliary_motor_size"],0)
        c["lift_total_N"]=420.
        good=p.precheck(x)
        self.assertEqual(tuple(bad),tuple(good))
        self.assertLessEqual(max(good.values()),0)
        c["depart_command"]=.961
        with self.assertRaises(ValueError):
            p.request(dict(candidate=x),"test",0,"shared",1)

    def test_gate(self):
        p=self.p
        plan=run.plan_for(p,"test","qualify",12)
        def current(row):
            return dict(row,low_speed=dict(selected="current")) if "hardware_probe" in row else row
        with TemporaryDirectory() as tmp, patch.object(run.base,"evaluate",test_arch.Study.simulated_worker()), \
                patch.object(run.current_feedback,"apply",current):
            folder=Path(tmp)/"x57-arch-b-qualify-test"
            folder.mkdir()
            run.Campaign(folder,plan,p,None,False).qualify()
            output=folder/(folder.name+"-n12")
            report=run.base.read(output/"report.json")
            self.assertTrue(report["qualified"])
            self.assertEqual((report["new_calls"],report["replayed_calls"],report["reused_calls"]),(12,0,0))
            self.assertTrue(all(r["both_resolved"] for r in report["area_slices"]))

    def test_bounded(self):
        p=self.p
        hardware.enable_motor_screen(p)
        sp=p.space
        c=p.candidate_class(**run.probes(p)[2])
        key=sp.key(c)
        history=[dict(feedback=dict(usable=True),candidate_id=key)]
        miss=dict(feedback=dict(usable=False))
        native=NS(space=sp,rng=np.random.default_rng(0),observations=history,
                  settings=NS(proposal_pool_size=48),elites=lambda:[NS(candidate=c)],
                  search_phase=lambda:"bo",accepted=lambda x:sp.key(x)!=key and max(p.problem.precheck(x).values())<=0)
        self.assertEqual(schedule([miss]*8),(8,False))
        recovery=SupportSearch(history)
        for n in range(1,9):
            history.append(miss)
            group=recovery.pool(native,[c])
            if n%2:
                self.assertEqual(group,[c])
                self.assertFalse(recovery.boxes)
                continue
            self.assertEqual(len(set(map(sp.key,group))),48)
            self.assertNotIn(key,set(map(sp.key,group)))
            active=np.flatnonzero(sp.mask(c.discrete))
            lo,hi=recovery.bounds(sp,c,active,0.,1.)
            for x in group:
                recovery.verify(sp,x)
                u=sp.unit(x)[active]
                self.assertTrue(np.all(u>=lo-1e-12) and np.all(u<=hi+1e-12))
            with self.assertRaises(ValueError):
                recovery.verify(sp,sp.from_unit(np.ones(len(sp.continuous)),c.discrete))
        history.append(history[0])
        self.assertEqual(schedule(history),(0,False))

    def test_discovery(self):
        x=run.probes(self.p)[2]
        rows=[dict(seed=1,arm="RA-LSBO",evaluation=i,candidate=x,score=s,
                   feedback=dict(usable=i>1,outcome="ok")) for i,s in enumerate([10.,1.,1.25],1)]
        w,d,m=analysis.discovery(rows)
        self.assertIsNone(w["rate"])
        self.assertEqual((m["usable"],m["best"],m["first_within_3pct"]),(2,1.25,3))


class TensorContract(TestCase):
    def test_fit_query_and_gradients(self):
        import torch
        from ra_lsbo.x57_response_energy import Component, CRUISE_SETTINGS, OutputObservation
        x=torch.tensor([[0.,.5,1.,1.,.1,1.,0.,1.],[.4,.0,1.,0.,.3,1.,0.,2.],
                        [.9,.0,1.,0.,.3,1.,0.,2.]],dtype=torch.double)
        obs=[OutputObservation("exact",str(i),value=v) for i,v in enumerate((.79,.81,.88))]
        for blocked in (False,True):
            fit=Component(x,obs,0,CRUISE_SETTINGS,True,blocked,axes=2)
            k=fit.kernel(x,x)
            np.testing.assert_allclose(fit.model._kernel(x.numpy(),x.numpy()),k.numpy(),atol=1e-12)
            np.testing.assert_allclose(k.diag().numpy(),CRUISE_SETTINGS.signal_variance)
            self.assertTrue(np.linalg.eigvalsh(k.numpy()).min()>=-1e-12)
            self.assertEqual(bool(k[0,1]==0.),blocked)
            query=x.clone().requires_grad_()
            mu,var=fit.moments(query)
            (mu+var).sum().backward()
            self.assertTrue(torch.isfinite(query.grad).all().item())
