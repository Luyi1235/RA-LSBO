"""Synthetic worker responses only. No remote pushes."""
import os
import sys
from types import SimpleNamespace
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase,skipUnless
from unittest.mock import patch
from experiments.x57_case_b_ablation import run as r
from experiments.x57_case_b_formal.check import synthetic
from experiments.x57_case_c_payload.prepare import FROZEN


class CampaignTests(TestCase):
    def setUp(self):
        self.p=r.Problem(FROZEN,"unused")
        saved=r.base.read(r.INPUT/"plan.json")
        with patch.object(self.p,'contract_id',saved["contract"]),patch.object(self.p,'schema_id',saved["schema_id"]):
            self.data,self.old=r.references(self.p)

    def test_pair_accounting(self):
        records=[r.summary(rows[:n],seed,arm) for seed,rows in self.data.items()
                 for n in r.NODES for arm in (r.DIRECT,*r.ARMS)]
        detail,stats=r.paired(records,self.old,64)
        self.assertEqual((len(detail),len(stats)),(96,16))
        self.assertEqual(stats[-1]["only_direct"],2)
        self.assertEqual(stats[-1]["paired"],4)
        self.assertEqual(stats[-2]["tie"],6)
        self.assertEqual(stats[-2]["mean_target_gain"],0)
        self.assertEqual(r.TOTAL,1008)

    @skipUnless(os.getenv("X57_MOCK_FULL")=="1","needs local optimizer dependencies")
    def test_three_arms(self):
        seeds=(155921,)
        b=r.base
        def simulate(args,**kwargs):
            f=Path(args[-1])
            t=b.read(f/"request.json")
            raw=synthetic(t,False,False)
            m=r.runner.expected(FROZEN,t)[t["design"]]["transport"]
            b.write(f/"started.json",dict(request_hash=b.digest(t),pid=1,start=b.now()))
            b.write(f/"response.json",raw)
            b.write(f/"mass.json",dict(mass=m,request_hash=b.digest(t),finish=b.now(),
                    response_sha256=r.runner.sha256(f/"response.json"),
                    segments=[dict(tag=z["segment"],minimum_kg=m["mission_kg"],maximum_kg=m["mission_kg"])
                              for z in raw["metrics"]["mission_solver_segments"]]))
        old={(s,n):self.old[s,16] for s in seeds for n in (9,10)}
        published=[]
        def push(folder,plan,files):
            self.assertTrue(all(path.is_file() for path in files))
            published.append(b.read(folder/"report.json")["new_calls"])
        with TemporaryDirectory() as tmp,patch.multiple(r,SEEDS=seeds,END=10,NODES=(9,10),TOTAL=6), \
             patch.multiple(r.runner,TOTAL=6,END=10),patch.object(b,"verify_base"), \
             patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":SimpleNamespace(locked=lambda _:nullcontext())}), \
             patch.object(b.subprocess,"run",side_effect=simulate) as calls,patch.object(r,"publish",push):
            out=Path(tmp)
            for _ in range(2):
                job=r.Campaign(out,dict(code="test",workers=3),self.p)
                job.execute(self.data,old,False)
            self.assertEqual(calls.call_count,6)
            self.assertEqual(published,[3,6,3,6])
