"""Offline checks for the Case B shared-start archive. No solver or remote writes."""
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

from experiments.x57_case_c_payload.prepare import FROZEN
from . import domain, r3_start, run, test_arch, test_case_b


class Start(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=domain.Problem(FROZEN,"unused",revision=domain.R3)
        cls.plan=run.plan_for(cls.p,"test","ablation",12)

    def test_alignment(self):
        external=run.plan_for(self.p,"test","external",12)
        self.assertEqual(self.plan["rosters"],external["rosters"])
        self.assertEqual(self.plan["expected_calls"],1392)
        for j,s in enumerate(self.plan["seeds"]):
            old=domain.paired_roster(self.p,s,j)
            v=self.plan["rosters"][str(s)]["points"]
            self.assertEqual(old[3:],v[3:])
            for i,x in enumerate(v,1):
                t=run.request_for(self.p,self.plan,s,"shared",i,dict(candidate=x))
                self.assertNotIn("r3_tail_diagnostic",t)
                self.assertEqual(t["payload_kg"],old[i-1]["continuous"]["payload_kg"])
                self.assertEqual(domain.stations(x),domain.stations(old[i-1]))
                self.assertEqual(x["discrete"],old[i-1]["discrete"])
                if i<=3:
                    g=domain.layout(x,self.p.config["geometry"],domain.R3)[0]
                    self.assertAlmostEqual(g["count"]*g["diameter_m"]**2,2*1.72**2)
                    self.assertAlmostEqual(g["diameter_m"]*g["rpm"],4644.)

    def test_panel(self):
        audit=r3_start.evidence(self.p,self.plan,run.core.HOME)
        self.assertEqual(audit["within_energy"],list(range(3,13)))
        self.assertEqual([v["i"] for v in audit["grids"] if v["sign_change"]],[11])
        rows=r3_start.load_panel(run.core.HOME)
        self.assertEqual(sum(r["feedback"]["usable"] for r in rows),8)
        for r in rows:
            t=run.request_for(self.p,self.plan,0,"shared",r["evaluation"],dict(candidate=r["candidate"]))
            ledger=domain.expected(self.p.base,t)[t["design"]][t["mode"]]
            self.assertAlmostEqual(ledger["mission_kg"],r["mass"]["mission_kg"])
        tamper=deepcopy(self.plan)
        tamper["rosters"][str(self.plan["seeds"][0])]["points"][0]=rows[0]["candidate"]
        with self.assertRaises(ValueError):
            r3_start.evidence(self.p,tamper,run.core.HOME)

    def test_stop_resume_and_speed(self):
        events=[]
        def publish(folder,plan,files):
            report=run.base.read(folder/"report.json")
            events.append((report["checkpoint"],report["new_calls"]))
        locks=NS(locked=lambda path:nullcontext())
        def current(r):
            if r["candidate"]["discrete"]["prop_layout"]==domain.DUAL:
                return dict(r,low_speed=dict(selected="current"))
            return r
        evaluate=run.base.evaluate
        simulate=test_arch.Study.simulated_worker()
        paid=[]
        def charge(parent,task,*args,**kw):
            if (parent/task["task"]/"started.json").exists():
                return evaluate(parent,task,*args,**kw)
            paid.append(task["key"])
            return simulate(parent,task,*args,**kw)
        # The synthetic worker uses lexical task IDs as clocks.
        speed=r3_start.speed
        def timed(rows,n):
            return speed([dict(r,started_at_utc="2026-01-01T00:00:00+00:00",
                               finished_at_utc="2026-01-01T00:01:00+00:00") for r in rows],n)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(run,"service",test_case_b.proposals), \
                patch.object(run.Campaign,"check",lambda self,a:None), \
                patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":locks}), \
                patch.object(run.base,"evaluate",charge), patch.object(run,"publish",publish), \
                patch.object(run.current_feedback,"apply",current), patch.object(r3_start,"speed",timed):
            root=Path(tmp)/"x57-arch-b-ablation-test"
            root.mkdir()
            run.Campaign(root,self.plan,self.p,None,True).run(8)
            folder=root/(root.name+"-n8")
            r=run.base.read(folder/"report.json")
            self.assertEqual((r["preview_count"],r["autonomous_evaluations"],len(paid)),(24,0,48))
            self.assertTrue(r["instrumentation_ready"])
            self.assertEqual(len((folder/"preview.csv").read_text().splitlines()),25)
            self.assertTrue(all("/shared/" in k for k in paid))
            run.Campaign(root,self.plan,self.p,None,True).run(16)
            self.assertEqual(events,[(8,48),(16,240)])
            self.assertEqual(len(set(paid)),240)
            self.assertEqual(len(paid),240)
            node=root/(root.name+"-n16")
            summary=json.loads((node/"speed.json").read_bytes())
            self.assertEqual(summary["reference"],r3_start.REFERENCE)
            self.assertEqual(summary["arms"]["RA-LSBO"]["mean_worker_min_after_initial"],8.)
            def shared(directory):
                return [row for row in map(json.loads,gzip.decompress((directory/"calls.jsonl.gz").read_bytes()).splitlines())
                        if row["arm"]=="shared"]
            self.assertEqual(shared(node),shared(folder))
            with self.assertRaises(ValueError):
                run.Campaign(root,self.plan,self.p,None,False).run(8)
