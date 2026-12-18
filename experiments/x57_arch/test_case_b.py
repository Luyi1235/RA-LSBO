"""Case B regression tests with no aircraft evaluations or remote writes."""
from contextlib import contextmanager, nullcontext, redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from experiments.x57_case_c_payload.prepare import FROZEN
from . import analysis, domain, hardware, policies, run, test_arch


class Protocol(TestCase):
    def setUp(self):
        self.p = run.Problem(FROZEN, "unused")

    def test_fixed_protocol(self):
        plan = run.plan_for(self.p, "test", "ablation", 12)
        self.assertEqual(plan["seeds"], (104729,130363,155921,196613,230003,262147))
        self.assertEqual(plan["arms"], ("RA-LSBO","no_partial_energy","local_risk","no_risk_head"))
        self.assertEqual((plan["initial"],plan["total_budget"]), (8,64))
        self.assertEqual(plan["checkpoints"], (16,32,48,64))
        self.assertEqual(plan["calls_by_checkpoint"], {"16":240,"32":624,"48":1008,"64":1392})
        hardware.enable_motor_screen(self.p)
        for seed, data in plan["rosters"].items():
            for i,x in enumerate(data["points"],1):
                t = run.request_for(self.p,plan,int(seed),"shared",i,dict(candidate=x))
                nominal = domain.installed(x,self.p.config["geometry"])
                self.assertEqual(hardware.check_task(t,nominal),t["installed"])
                if x["discrete"]["prop_layout"] == domain.DUAL:
                    self.assertEqual(t["hardware_probe"]["each_N"]*x["discrete"]["lift_count"],630.)
                    self.assertNotIn("current_probe", t)
                    self.assertNotIn("survey_probe", t)
                    self.assertEqual(t["case_b_installation"]["main_exposed_fraction"],.8)
                    bad = deepcopy(t)
                    bad["hardware_probe"]["each_N"] += 1
                    with self.assertRaises(ValueError):
                        hardware.check_task(bad,nominal)
                else:
                    self.assertNotIn("hardware_probe",t)
                    self.assertEqual(nominal,t["installed"])

    def test_screen(self):
        x = run.probes(self.p)[2]
        x["discrete"]["lift_count"] = 4
        x["continuous"].update(lift_diameter=.45,lift_rpm=4500.)
        self.assertLessEqual(max(self.p.precheck(x).values()),0.)
        hardware.enable_motor_screen(self.p)
        self.assertGreater(self.p.precheck(x)["auxiliary_motor_size"],0.)
        with self.assertRaises(ValueError):
            self.p.request(dict(candidate=x),"test",1,"shared",1)
        x["continuous"]["lift_rpm"] = 5200.
        self.assertNotIn("auxiliary_motor_size",self.p.precheck(x))
        self.assertEqual(hardware.envelope_model(x)["each_N"],157.5)

    def test_name_and_pairs(self):
        rows = [dict(arm=a,n=16,seed=1,best_value=b) for a,b in (("RA-LSBO",1.1),("local_risk",1.))]
        pair, = analysis.pairs(rows,"B")
        self.assertEqual(pair["method"],"RA-LSBO")
        self.assertAlmostEqual(pair["ra_lsbo_improvement_pct"],10.)
        rows[0]["arm"] = "direct"
        self.assertEqual(analysis.pairs(rows,"B"),[pair])
        adapter = policies.RALSBO.__new__(policies.RALSBO)
        adapter.arm,adapter.position = policies.model.DIRECT,9
        sent = []
        adapter.engine = NS(arm="native",tell=sent.append)
        row = dict(arm="RA-LSBO",evaluation=9)
        adapter.tell(row)
        self.assertEqual(sent,[dict(row,arm="native")])
        self.assertEqual(row["arm"],"RA-LSBO")
        with self.assertRaises(ValueError):
            adapter.tell(dict(row,arm="local_risk"))


@contextmanager
def proposals(entry,exe,log,msg):
    points = [r["candidate"] for r in msg["initial"]]
    def step(seed,prev,ask=True):
        if not ask:
            return
        pos = 9 if prev is None else prev["evaluation"]+1
        x = deepcopy(points[pos%8])
        x["continuous"]["payload_kg"] = 41.+pos*.1
        return dict(candidate=x,proposal={},phase="test")
    yield step


class Checkpoints(TestCase):
    def test_continuous_and_resume(self):
        p = run.Problem(FROZEN,"unused")
        events = []
        def publish(folder,plan,files):
            report = run.base.read(folder/"report.json")
            events.append((report["checkpoint"],report["new_calls"]))
            self.assertEqual(len(report["paired"]),len(events)*3)
            if len(events)==1:
                raise OSError("Simulated interruption during first upload")
        def unexpected(*a,**kw):
            raise AssertionError("Repeated physical dispatch")
        locks = NS(locked=lambda path:nullcontext())
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(run,"service",proposals), patch.object(run,"SEEDS",run.SEEDS[:1]), \
                patch.object(run.Campaign,"check",lambda self,a:None), \
                patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":locks}):
            out = Path(tmp)/"x57-arch-b-ablation-test"
            out.mkdir()
            plan = run.plan_for(p,"code","ablation",12)
            hardware.enable_motor_screen(p)
            def capture(folder,plan,files):
                report = run.base.read(folder/"report.json")
                if events and report["checkpoint"]==16:
                    self.assertEqual(events,[(16,40)])
                    return
                publish(folder,plan,files)
            with patch.object(run.base,"evaluate",test_arch.Study.simulated_worker()), \
                    patch.object(run,"publish",capture):
                run.Campaign(out,plan,p,None,True).run(64)
            self.assertEqual(events,[(16,40),(32,104),(48,168),(64,232)])
            with patch.object(run.base.subprocess,"run",unexpected):
                run.Campaign(out,plan,p,None,False).run(64)
