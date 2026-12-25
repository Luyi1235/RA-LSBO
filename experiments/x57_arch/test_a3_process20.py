"""No aircraft solver. Validate scheduling, archived inputs, replay barriers and paired tables."""
import csv
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.x57_case_c_payload.prepare import FROZEN
from . import a3_process20 as m, policies


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings={}
        for case in "AB":
            _,source=m.x.make_plan(FROZEN,case,m.z.CODE,90)
            cls.settings[case]=m.make_plan(FROZEN,case,"test",source)
        cls.mapping={m.label(*key):i+40 for i,key in enumerate(m.JOBS)}

    def test_matrix(self):
        self.assertEqual([2*m.calls(n) for n in m.NODES],[320,960,1600,2240])
        self.assertEqual(len(set(m.JOBS)),40)
        self.assertEqual(m.ARM,"no_process_risk_decision")
        for case,(p,plan) in self.settings.items():
            self.assertEqual(plan["expected_calls"],1120)
            self.assertEqual(tuple(plan["seeds"]),m.SEEDS)
            self.assertEqual(plan["arms"],[m.ARM])
            self.assertEqual(plan["dispatch_cap_Wh"],47000)
            self.assertEqual(plan["solver_wall_seconds"],3600)
            self.assertEqual(plan["reference_commit"],m.z.FIVE)
            self.assertNotIn("archsbo",plan)
            for s in m.SEEDS:
                point=plan["rosters"][str(s)]["points"][0]
                task=m.run.request_for(p,plan,s,m.ARM,9,dict(candidate=point))
                self.assertEqual(task["key"],f"{s}/{m.ARM}/009")
            for s,a,i in [(42,m.ARM,9),(m.NEW[0],m.METHOD,9),(m.NEW[0],"no_risk_head",9),
                          (m.NEW[0],"shared",1),(m.NEW[0],m.ARM,8),(m.OLD[0],m.ARM,65)]:
                with self.assertRaises(ValueError):
                    m.Campaign.evaluate(SimpleNamespace(p=p),s,a,i,{})

    def test_affinity(self):
        with TemporaryDirectory() as d, patch.object(os,"sched_getaffinity",return_value=set(range(384))), \
             patch.object(m,"core_id",side_effect=lambda cpu:divmod(cpu%192,96)):
            root=Path(d)
            self.assertEqual(m.affinity(root,"40-59,60-79","0-39"),self.mapping)
            for spec in ("", "40-78","40-78,40","40-78,232","40-78,192","40-78,384"):
                with self.assertRaises(ValueError):
                    m.affinity(root,spec,"0-39")
            m.core.pin(root/"affinity.json",self.mapping)
            self.assertEqual(m.affinity(root,"",""),self.mapping)
            with self.assertRaises(ValueError):
                m.affinity(root,"41-80","")

    def test_preview_protocol(self):
        from contextlib import nullcontext
        for case,(p,plan) in self.settings.items():
            c=object.__new__(m.Campaign)
            c.p,c.plan,c.out,c.initial=p,plan,Path("."),{m.OLD[0]:[]}
            with patch.object(m.z,"pin_cpu",return_value=nullcontext()), \
                 patch.object(m.run,"service",side_effect=RuntimeError("no worker")) as service:
                with self.assertRaisesRegex(RuntimeError,"no worker"):
                    c.preview_a3(m.OLD[0],0)
                msg=service.call_args.args[-1]
                self.assertEqual(msg["protocol"],m.x.r4.PROTOCOL)
                self.assertEqual(msg["arm"],m.ARM)
                self.assertEqual(msg["r9"],m.x.r4.R9)
                self.assertNotIn("references",msg)

    def test_one_pool_and_resume(self):
        barrier=Barrier(40,timeout=20)
        active=set()
        lock=Lock()
        class Dry(m.Campaign):
            def __init__(self,case,out):
                self.p=SimpleNamespace(case=case)
                self.arms=(m.ARM,)
                self.guard=Lock()
                self.active,self.done,self.blocked=set(),set(),{}
                self.out=out
                self.isolate=True
            def progress(self):
                pass
            def trajectory(self,s,a,cpu,end):
                with lock:
                    active.add((self.p.case,s,a,cpu))
                barrier.wait()
                if cpu==40:
                    raise RuntimeError("isolated test")
                self.done.update(f"{s}/{a}/{i:03d}" for i in range(9,end+1))
        with TemporaryDirectory() as tmp:
            campaigns=[Dry(c,Path(tmp)) for c in "AB"]
            jobs=m.slots(campaigns,self.mapping,64)
            self.assertEqual(len(jobs),40)
            m.x.server.batch(campaigns,jobs,40)
            self.assertEqual(len(active),40)
            self.assertEqual(len(campaigns[0].blocked),1)
            self.assertEqual(len(m.slots(campaigns,self.mapping,64)),1)

    def test_tables_and_references(self):
        for case,(p,plan) in self.settings.items():
            pt=plan["rosters"][str(m.NEW[0])]["points"][0]
            sample=policies.fixture(p,m.NEW[0],"shared",1,
                                    dict(candidate=pt,phase="initial",proposal={}),False)
            if case=="B":
                sample=m.x.r4.objective(sample)
            sample.pop("worker_result",None)
            def row(s,a,i):
                key=f"{s}/{a}/{i:03d}"
                effect=dict(log_value=0.,alternative_log_value=0.,strict_flip=False)
                phase=dict(effects={"completion":effect,"usable_energy":effect})
                q=dict(r9=m.x.r4.R9,boundary=m.x.r4.BOUNDARY,performance_gp_use_learned_mean=False,
                       risk_audit=dict(variant=a,branch_only=False,completion_off=False,prior_names=[],
                                       process_risk_used=False,cold_raw=phase,cold=phase),
                       engineering_energy_fit=dict(complete_only=False,branch_only=False,
                                                   mode="verified_prefix_gp",dispatch_cap_Wh=47000),
                       risk_training_rows=i-1,applied_process_weight=1.,risk_mode="process_forecast_audit_only",
                       shadow_process_forecast=dict(energy=.7,projected=.56,reach=.8),energy_experts=dict(reach_base=.74))
                t=100*m.SEEDS.index(s)+i
                return dict(sample,seed=s,arm=a,evaluation=i,call_id=key,candidate_id=key,proposal=q,
                            started_at_utc=2*t,finished_at_utc=2*t+1,
                            candidate=plan["rosters"][str(s)]["points"][i-1] if i<=8 else pt)
            with TemporaryDirectory() as d:
                initial={s:[row(s,"shared",i) for i in range(1,9)] for s in m.SEEDS}
                refs={(s,m.METHOD,i):m.x.compact(row(s,m.METHOD,i)) for s in m.SEEDS for i in range(9,65)}
                with patch.object(m.z,"history",return_value=(initial,refs)):
                    c=m.Campaign(Path(d),p,plan,None)
                def verified(root,p,plan,s,a,i):
                    self.assertIn(s,m.SEEDS)
                    self.assertEqual(a,m.ARM)
                    return row(s,a,i)
                with patch.object(m.run,"verified",verified):
                    m.export(c,16)
                    m.export(c,16)
                    m.export(c,64)
                root=Path(d)/"all20-n64"
                with gzip.open(root/"calls.jsonl.gz") as fp:
                    self.assertEqual(sum(1 for _ in fp),1120)
                with (root/"trajectories.csv").open() as fp:
                    self.assertEqual(len(list(csv.DictReader(fp))),2560)
                for filename,size in (("paired",20),("paired_new",14),("paired_old",6)):
                    with (root/(filename+".csv")).open() as fp:
                        pairs=list(csv.DictReader(fp))
                    self.assertEqual(len(pairs),4)
                    self.assertTrue(all(int(r["pairs"])+int(r["unpaired"])==size for r in pairs))
                self.assertEqual((root/"raw_paired.csv").exists(),case=="B")
