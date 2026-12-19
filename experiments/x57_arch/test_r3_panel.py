"""Regression and end-to-end fixture for the isolated, full-load R3 panel."""
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from experiments.x57_case_c_payload.prepare import FROZEN
from experiments.x57_case_b_formal.check import synthetic
from ra_lsbo.x57_energy_stop import dispatch_cap, first_crossing
from . import domain, physics, r3_panel as panel, run, test_arch


class Panel(TestCase):
    def setUp(self):
        self.p=domain.Problem(FROZEN,"unused",revision=domain.R3)
        self.plan=run.plan_for(self.p,"test",panel.STAGE,12)
        self.points=self.plan["rosters"]["0"]["points"]

    def task(self,i):
        return run.request_for(self.p,self.plan,0,"shared",i,dict(candidate=self.points[i-1]))

    def test_pinned_evidence(self):
        old=panel.archive("r3",run.core.HOME)
        self.assertEqual([r["evaluation"] for r in old if r["feedback"]["usable"]],[2,6,10])
        cuts=panel.review(old)
        self.assertEqual([c["i"] for c in cuts],[3,4,7,8,11,12])
        self.assertAlmostEqual(cuts[2]["minus_dep_Wh"],985.98,places=1)
        self.assertAlmostEqual(cuts[4]["minus_tip_Wh"],432.56,places=1)
        for i in (0,1):
            before=old[cuts[2*i+2]["i"]-1]["candidate"]
            after=self.points[i]
            self.assertEqual(after,dict(before,continuous=dict(before["continuous"],tip_prop_diameter=1.60)))
        selected=sorted((s["block"],round(s["stress_terminal_Wh"])) for s in self.plan["load_screen"]
                        if s["selected"])
        self.assertEqual(selected,[(73,44663),(83,44172)])

    def test_pairing(self):
        self.assertEqual(self.plan["expected_calls"],12)
        self.assertEqual(len({self.task(i)["candidate_id"] for i in range(1,13)}),12)
        self.assertFalse(self.plan["arms"])
        for i in range(1,13):
            t=self.task(i)
            self.assertEqual(t["payload_kg"],82.)
            self.assertLessEqual(max(t["precheck"].values()),0.)
            if i<=2:
                continue
            g=domain.layout(t["point"],t["config"]["geometry"],domain.R3)[0]
            self.assertAlmostEqual(g["diameter_m"]**2*len(g["y_positions_m"]),2*1.72**2)
            self.assertAlmostEqual(g["diameter_m"]*g["rpm"],2700*1.72)
        for i in (2,5,8):
            group=self.points[i:i+3]
            self.assertEqual([x["discrete"]["prop_layout"] for x in group],list(domain.LAYOUTS))
            for k in (v.name for v in self.p.space.variables if not v.active_when and v.name in group[0]["continuous"]):
                self.assertEqual(len({x["continuous"][k] for x in group}),1)
        for i in (5,6,7):
            x=self.points[i]
            self.assertEqual(self.points[i+3],dict(x,continuous=dict(x["continuous"],wing_area=11.)))
        x=self.points[10]
        self.assertEqual(self.points[11],dict(x,continuous=dict(x["continuous"],lift_total_N=630.)))

    def test_horizon(self):
        t=self.task(1)
        ordinary=dict(t)
        ordinary.pop("r3_tail_diagnostic")
        self.assertEqual(dispatch_cap(ordinary),45000.)
        self.assertEqual(dispatch_cap(t),47000.)
        for arg in (dict(mode="arch_A"),dict(key="230003/shared/001"),dict(study_revision=domain.R2)):
            with self.assertRaises(ValueError):
                dispatch_cap(dict(t,**arg))
        for task,cap in ((ordinary,45000.),(t,47000.)):
            physical=NS()
            physics.dispatch_and_span(NS(design_constraints=lambda c,d:{}),physical,task)
            self.assertEqual(physical.first_crossing.keywords["cap_wh"],cap)
            self.assertEqual(physical.stopped_metrics.keywords["cap_wh"],cap)

    def test_run_and_resume(self):
        key1,key2=self.task(1)["key"],self.task(2)["key"]
        stop_key=self.task(3)["key"]
        def over(task,*args):
            if task["key"]==stop_key:
                return synthetic(task,stop=True)
            raw=synthetic(task)
            if task["key"] not in (key1,key2):
                return raw
            m=raw["metrics"]
            energy=46900. if task["key"]==key1 else 45001.
            scale=energy/m["terminal_energy_Wh"]
            raw["objective"]*=scale
            m["terminal_energy_Wh"]=energy
            raw["constraints"]["usable_energy"]=energy/47000.-1.
            for s in m["mission_solver_segments"]:
                b=s["electrical_summary"][0]
                for k in ("terminal_energy_Wh","minimum_terminal_power_W","maximum_terminal_power_W"):
                    b[k]*=scale
            return raw
        lock={"experiments.x57_five_method_paper.durable":NS(locked=lambda path:nullcontext())}
        evaluate=run.base.evaluate
        dispatch=run.base.subprocess.run
        def no_worker(cmd,*args,**kw):
            self.assertNotIn("--worker",cmd)
            return dispatch(cmd,*args,**kw)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules,lock), \
                patch("experiments.x57_case_b_formal.check.synthetic",over), \
                patch.object(run.base,"evaluate",side_effect=test_arch.Study.simulated_worker()) as mock:
            root=Path(tmp)/"x57-arch-b-r3panel-test"
            root.mkdir()
            run.Campaign(root,self.plan,self.p,None,False).run(64)
            folder=root/(root.name+"-n12")
            report=run.base.read(folder/"report.json")
            self.assertNotIn("qualified",report)
            self.assertTrue(report["diagnostic_only"])
            self.assertEqual((report["new_calls"],report["full"],report["usable"]),(12,11,9))
            self.assertEqual(len(report["paired"]),4)
            self.assertAlmostEqual(report["reference_dep_eta"],1.732657921555036)
            self.assertEqual([c["variable"] for c in report["changes"]],["wing_area"]*3+["lift_total_N"])
            self.assertAlmostEqual(report["changes"][-1]["delta_eta"],0.)
            rows=list(map(json.loads,gzip.decompress((folder/"calls.jsonl.gz").read_bytes()).splitlines()))
            self.assertTrue(all(r["score"] is None and r["feedback"]["optimization_loss"] is None for r in rows))
            self.assertFalse(any(r["feedback"]["usable"] for r in rows[:3]))
            self.assertEqual(panel.verified_stop(rows[2]["worker_result"])["terminal_energy_cap_Wh"],47000.)
            self.assertIsNone(report["paired"][0]["tip_eta"])
            segments=rows[0]["worker_result"]["metrics"]["mission_solver_segments"]
            self.assertTrue(first_crossing(segments,45000.))
            self.assertIsNone(first_crossing(segments,47000.))
            self.assertEqual(mock.call_count,12)
            with patch.object(run.base,"evaluate",evaluate), \
                    patch.object(run.base.subprocess,"run",no_worker):
                run.Campaign(root,self.plan,self.p,None,False).run(64)
