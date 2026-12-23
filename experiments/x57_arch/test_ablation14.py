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
from . import ablation14 as m, policies


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings={}
        for case in "AB":
            _,source=m.x.make_plan(FROZEN,case,m.z.CODE,90)
            cls.settings[case]=m.make_plan(FROZEN,case,"test",source)
        cls.mapping={m.label(*key):i+40 for i,key in enumerate(m.JOBS)}
        cls.reserve={f"{case}/{s}":k*20+i for k,case in enumerate("AB") for i,s in enumerate(m.SEEDS)}

    def test_matrix(self):
        self.assertEqual([2*m.calls(n) for n in m.NODES],[672,2016,3360,4704])
        self.assertEqual(len(set(m.JOBS)),84)
        self.assertEqual(m.ARMS["A"],("complete_observations_only","local_risk","no_risk_head"))
        self.assertEqual(m.ARMS["B"],("no_partial_energy","local_risk","no_risk_head"))
        for case,(p,plan) in self.settings.items():
            self.assertEqual(plan["expected_calls"],2352)
            self.assertEqual(tuple(plan["seeds"]),m.NEW)
            self.assertEqual(plan["dispatch_cap_Wh"],47000)
            self.assertEqual(plan["code"],"test")
            self.assertEqual(plan["reference_commit"],m.z.FIVE)
            self.assertNotIn("archsbo",plan)
            for s in m.NEW:
                point=plan["rosters"][str(s)]["points"][0]
                task=m.run.request_for(p,plan,s,plan["arms"][0],9,dict(candidate=point))
                self.assertEqual(task["key"],f"{s}/{plan['arms'][0]}/009")
            for s,a,i in [(m.OLD[0],plan["arms"][0],9),(m.NEW[0],m.METHOD,9),
                          (m.NEW[0],"shared",1),(m.NEW[0],plan["arms"][0],8),
                          (m.NEW[0],plan["arms"][0],65)]:
                with self.assertRaises(ValueError):
                    m.Campaign.evaluate(SimpleNamespace(p=p),s,a,i,{})

    def test_affinity(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"affinity.csv"
            with path.open("w",encoding="utf-8-sig") as stream:
                stream.write("case,seed,arm,logical_cpu\n")
                for case,s,a in m.JOBS:
                    num=m.ARMS[case].index(a)+1
                    stream.write(f"Case {case},{s},A{num},{self.mapping[m.label(case,s,a)]}\n")
            self.assertEqual(m.read_affinity(path),self.mapping)
            with path.open("a") as f:
                f.write("A,300007,A1,41\n")
            with self.assertRaises(ValueError):
                m.read_affinity(path)
        with patch.object(os,"sched_getaffinity",return_value=set(range(384))), \
             patch.object(m,"core_id",side_effect=lambda cpu:divmod(cpu%192,96)):
            m.check_cores(self.mapping,self.reserve)
            for cpu in [0,192,41,233,384]:
                bad=dict(self.mapping)
                bad[next(iter(bad))]=cpu
                with self.assertRaises(ValueError):
                    m.check_cores(bad,self.reserve)

    def test_one_pool_and_resume(self):
        barrier=Barrier(84,timeout=20)
        active=set()
        lock=Lock()
        class Dry(m.Campaign):
            def __init__(self,case,out):
                self.p=SimpleNamespace(case=case)
                self.arms=m.ARMS[case]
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
            self.assertEqual(len(jobs),84)
            m.x.server.batch(campaigns,jobs,84)
            self.assertEqual(len(active),84)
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
                q=dict(r9=m.x.r4.R9,boundary=m.x.r4.BOUNDARY,performance_gp_use_learned_mean=False,
                       risk_audit=dict(variant=a,branch_only=a=="local_risk",completion_off=a=="no_risk_head",
                                       prior_names=[]),engineering_energy_fit=dict(complete_only=True,n_prefix=0),
                       charged_before=i-1,training_rows=i-1)
                t=100*m.SEEDS.index(s)+i
                return dict(sample,seed=s,arm=a,evaluation=i,call_id=key,candidate_id=key,proposal=q,
                            started_at_utc=2*t,finished_at_utc=2*t+1,
                            candidate=plan["rosters"][str(s)]["points"][i-1] if i<=8 else pt)
            with TemporaryDirectory() as d:
                initial={s:[row(s,"shared",i) for i in range(1,9)] for s in m.SEEDS}
                refs={(s,m.METHOD,i):m.x.compact(row(s,m.METHOD,i)) for s in m.SEEDS for i in range(9,65)}
                old={(s,a,i):m.x.compact(row(s,a,i)) for s in m.OLD for a in plan["arms"] for i in range(9,65)}
                with patch.object(m.z,"history",return_value=(initial,refs)):
                    c=m.Campaign(Path(d),p,plan,None)
                def verified(root,p,plan,s,a,i):
                    self.assertIn(s,m.NEW)
                    self.assertIn(a,m.ARMS[case])
                    return row(s,a,i)
                with patch.object(m.run,"verified",verified):
                    m.export(c,16)
                    m.export(c,16)
                    m.export(c,64,old)
                root=Path(d)/"all20-n64"
                with gzip.open(root/"calls.jsonl.gz") as fp:
                    self.assertEqual(sum(1 for _ in fp),2352)
                with (root/"trajectories.csv").open() as fp:
                    self.assertEqual(len(list(csv.DictReader(fp))),5120)
                for filename,size in (("paired",20),("paired_new",14),("paired_old",6)):
                    with (root/(filename+".csv")).open() as fp:
                        pairs=list(csv.DictReader(fp))
                    self.assertEqual(len(pairs),12)
                    self.assertTrue(all(int(r["pairs"])+int(r["unpaired"])==size for r in pairs))
                self.assertEqual((root/"raw_paired.csv").exists(),case=="B")

    def test_cold_a1(self):
        a=m.ARMS["A"][0]
        q=dict(training_rows=0,charged_before=8,variant=a)
        m.audit(a,q,9,0)
        with self.assertRaises(ValueError):
            m.audit(a,dict(q,training_rows=1),9,0)
