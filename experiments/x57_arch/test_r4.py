"""R4 contract tests. No physical calls or repository writes."""
from collections import Counter
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
import gzip
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.support_search import SupportSearch
from . import domain, policies, r3_start, r4, r4_policy as rp, run, test_arch, test_case_b


class Protocol(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=domain.Problem(FROZEN,"unused",revision=domain.R3)
        r4.enable(cls.p)
        cls.plan=run.plan_for(cls.p,"test","ablation",12)

    def test_rosters(self):
        self.assertEqual(self.plan["protocol"],"case_b_r4")
        self.assertEqual(self.plan["expected_calls"],1392)
        self.assertNotEqual(self.p.schema_id,domain.Problem(FROZEN,"unused",revision=domain.R3).schema_id)
        self.assertEqual(self.plan["rosters"],run.plan_for(self.p,"test","external",12)["rosters"])
        counts=Counter()
        for j,s in enumerate(run.SEEDS):
            batch=self.plan["rosters"][str(s)]["points"]
            self.assertEqual(batch,domain.roster(self.p,np.random.SeedSequence([s,4]),j))
            self.assertEqual(len(set(v["continuous"]["payload_kg"] for v in batch)),8)
            counts.update(v["discrete"]["prop_layout"] for v in batch)
        self.assertEqual(sorted(counts.values()),[16]*3)
        self.assertEqual(r3_start.evidence(self.p,self.plan,run.core.HOME)["diagnostic_rows_in_bo"],0)

    def row(self,i=1):
        s=run.SEEDS[0]
        point=self.plan["rosters"][str(s)]["points"][i-1]
        pick=dict(candidate=point,proposal={},phase="initial")
        return policies.fixture(self.p,s,"shared",i,pick,False)

    def test_numerical_duplicates(self):
        space=self.p.space
        c=self.p.candidate_class(**self.row()["candidate"])
        novel=r4.novelty_check(space,[NS(candidate=c)])
        u=space.unit(c)
        j=np.flatnonzero(space.mask(c.discrete))[0]
        def move(dx):
            v=u.copy()
            v[j]+=dx if u[j]<.5 else -dx
            return space.from_unit(v,c.discrete)
        self.assertFalse(novel(c))
        self.assertFalse(novel(move(6.e-9)))
        self.assertTrue(novel(move(1.e-5)))
        self.assertTrue(novel(self.p.candidate_class(**self.row(2)["candidate"])))

    def test_ratio_is_only_in_utility(self):
        data=r3_start.load_panel(run.core.HOME)
        for x in data:
            with self.assertRaises(ValueError):
                r4.objective(x)
            r=dict(x,diagnostic_only=False)
            snapshot=deepcopy(r)
            y=r4.objective(r)
            self.assertEqual(r,snapshot)
            self.assertEqual(y["kg_per_kWh"],x["kg_per_kWh"])
            self.assertEqual(y["score"],-y["feedback"]["optimization_loss"])
            for k in ("constraints","completion","usable","objective_Wh"):
                self.assertEqual(y["feedback"][k],r["feedback"][k])
            self.assertEqual(y["score"]>r["kg_per_kWh"],r["candidate"]["discrete"]["prop_layout"]==domain.DUAL)
            self.assertLessEqual(y["score"],1.02*y["kg_per_kWh"])
            self.assertEqual(r4.raw_view([y])[0]["score"],y["kg_per_kWh"])
            with self.assertRaises(ValueError):
                r4.objective(y)
        dual=deepcopy(data[-1])
        dual["worker_result"]["metrics"]["common_powered_lift"]["equivalent_stall_speed_mps"]=80.
        self.assertEqual(r4.credit(dual),.02)
        dual["feedback"]["stall_quarantine"]="missing"
        self.assertEqual(r4.credit(dual),0.)

    def test_cut_is_not_a_physical_failure(self):
        cut=self.row(4)
        self.assertIsNone(cut["feedback"]["completion"])
        self.assertIsNone(r4.objective(cut)["score"])
        self.assertEqual(rp.terminal_observation(cut).lower,0.)
        self.assertEqual(rp.terminal_observation(self.row(3)).upper,0.)
        other=dict(cut,feedback=dict(cut["feedback"],outcome="numerical_nonconvergence"))
        self.assertIsNone(rp.terminal_observation(other))
        with self.assertRaises(ValueError):
            rp.terminal_observation(dict(cut,worker_result={}))

    def test_reach_envelope(self):
        model=rp.Reach.__new__(rp.Reach)
        model.bind_energy(NS(log_probability=lambda x: torch.tensor([.1,.9]).log(),
                             calibrate_reach=lambda x,p:p))
        with patch.object(rp.CompletionPosterior,"_log_probability",return_value=torch.tensor([.7,.2]).log()):
            x=torch.ones((2,6))
            joint=model._log_probability(x)+model.energy.log_probability(x)
            torch.testing.assert_close(joint.exp(),torch.tensor([.1,.55]))

    def test_calibration_is_causal_and_monotonic(self):
        self.assertEqual(rp.intercept([]),0.)
        self.assertAlmostEqual(rp.intercept([(.5,0.),(.5,1.)]),0.)
        bias=rp.intercept([(.5,0.)])
        self.assertLess(bias,0.)
        x=torch.tensor([-1.e4,-2.,-.1,0.],dtype=torch.double,requires_grad=True)
        y=rp.shifted(x,x.new_tensor(bias))
        self.assertTrue((y.diff()>0).all())
        self.assertTrue((y<=x+1.e-12).all())
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_energy_scores_use_logged_forecasts_only(self):
        rows=[self.row(j) for j in (1,4)]
        self.assertEqual(rp.updates(rows,self.p.space,False),({},{},{}))
        for x in rows:
            x["proposal"]["energy_experts"]=dict(partial=.1,exact=.9,energy_base=.5,reach_base=.5)
        self.assertAlmostEqual(rp.updates(rows,self.p.space,False)[0][None],0.)
        local,e,r=rp.updates(rows,self.p.space,True)
        self.assertEqual(len(local),2)
        self.assertAlmostEqual(sum(local.values()),0.)
        self.assertEqual(e,r)
        self.assertLess(min(e.values()),0.)
        self.assertGreater(max(e.values()),0.)
        self.assertGreater(rp.updates(rows[1:],self.p.space,False)[0][None],0.)
        for x in rows:
            x["proposal"]["energy_experts"].update(reach_base=None,partial=None)
        self.assertEqual(rp.updates(rows,self.p.space,True),({},e,{}))

    def test_stall_gradient_and_cold_neutrality(self):
        xx=torch.tensor([[0.],[.5],[1.]],dtype=torch.double)
        u=torch.tensor([1.,-.1,-1.],dtype=torch.double)
        z=xx.clone().requires_grad_()
        h=rp.AreaMargin(xx,u,0,(9.5,14.)).posterior(z)
        self.assertEqual(h.mean.shape,(3,1))
        self.assertEqual((h.mean[:,0]>0).tolist(),[True,False,False])
        (h.mean+h.variance).sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        m=rp.Margin(xx,-torch.ones_like(u),torch.zeros(3,dtype=torch.long),None,
                    self.p.space,"soc",True,1)
        torch.testing.assert_close(m.posterior(z).mean,torch.zeros_like(xx))
        self.assertFalse(m.models)

    def test_axial_escape_all_active(self):
        space=self.p.space
        first=self.row(1)
        c=self.p.candidate_class(**first["candidate"])
        anchor=NS(candidate=c)
        hist=[first]+[self.row(4)]*6
        state=NS(space=space,observations=hist,elites=lambda:[anchor],search_phase=lambda:"bo",
                 settings=NS(proposal_pool_size=512),rng=np.random.default_rng(777),accepted=lambda p:True)
        local=SupportSearch(hist,axial_escape=True)
        points=local.pool(state,[])
        axis=next(j for j,v in enumerate(space.continuous) if v.name=="payload_kg")
        u=space.unit(c)
        self.assertTrue(any(abs(space.unit(p)[axis]-u[axis])>.35 for p in points))
        active=np.flatnonzero(space.mask(c.discrete))
        for point in points:
            local.verify(space,point)
            v=space.unit(point)[active]
            lo,hi=local.bounds(space,point,active,np.zeros_like(v),np.ones_like(v))
            self.assertTrue(np.all((lo<=v+1.e-9)&(v<=hi+1.e-9)))
        self.assertIn("payload_kg",local.audit["free_axes"])
        self.assertGreater(local.audit["axial_candidates"],0)

    def test_paired_export(self):
        # Synthetic timestamps and physical worker, real scoring, serialization and archive readers.
        locks=NS(locked=lambda path:nullcontext())
        speed=r3_start.speed
        def timed(rows,n):
            self.assertTrue(all(r["score"]==r["kg_per_kWh"] for r in rows))
            return speed([dict(r,started_at_utc="2026-01-01T00:00:00+00:00",
                               finished_at_utc="2026-01-01T00:01:00+00:00") for r in rows],n)
        def current(r):
            if r["candidate"]["discrete"]["prop_layout"]==domain.DUAL:
                m=r["worker_result"]["metrics"]
                m["common_powered_lift"]=dict(equivalent_stall_speed_mps=32.)
                return dict(r,low_speed=dict(selected="current"))
            return r
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(run,"service",test_case_b.proposals), \
                patch.object(run.Campaign,"check",lambda self,a:None), \
                patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":locks}), \
                patch.object(run.base,"evaluate",test_arch.Study.simulated_worker()), \
                patch.object(run.current_feedback,"apply",current), patch.object(r3_start,"speed",timed):
            root=Path(tmp)/"x57-arch-b-ablation-test"
            root.mkdir()
            for n in (8,16):
                run.Campaign(root,self.plan,self.p,None,False).run(n)
            node=root/(root.name+"-n16")
            data=list(map(json.loads,gzip.decompress((node/"calls.jsonl.gz").read_bytes()).splitlines()))
            self.assertEqual(len(data),240)
            self.assertTrue(any(x["score"]>x["kg_per_kWh"] for x in data))
            self.assertEqual(len((node/"raw_checkpoints.csv").read_text().splitlines()),25)
            self.assertEqual(len((node/"raw_paired.csv").read_text().splitlines()),4)
            self.assertEqual(len((node/"reward_sensitivity.csv").read_text().splitlines()),721)
            self.assertEqual(run.base.read(node/"report.json")["protocol"],r4.PROTOCOL)
