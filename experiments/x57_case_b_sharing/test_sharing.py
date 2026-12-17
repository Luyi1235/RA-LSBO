import os
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from experiments.x57_case_b_sharing import run as r
from experiments.x57_case_b_sharing.adapter import LocalMargin, torch
from experiments.x57_case_b_formal.check import synthetic
from experiments.x57_case_c_payload.prepare import FROZEN


class Tests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.p = r.Problem(FROZEN,"unused")
        saved = r.base.read(r.prev.INPUT/"plan.json")
        with patch.object(cls.p,"contract_id",saved["contract"]),patch.object(cls.p,"schema_id",saved["schema_id"]):
            cls.ref,_ = r.prev.references(cls.p)
        cls.old = r.archived_a2(cls.ref)

    def test_reference_and_pairs(self):
        rows = list(self.old.values())
        for s in r.SEEDS:
            for n in r.NODES:
                for a in (r.DIRECT,*r.ARMS):
                    rows.append(r.prev.summary(self.ref[s][:n],s,a))
        pairs,summary = r.contrasts(rows,64)
        self.assertEqual((len(pairs),len(summary),r.TOTAL),(120,20,672))
        effect = summary[-4]
        self.assertAlmostEqual(effect["mean_target_gain"],47/6)
        self.assertAlmostEqual(effect["mean_gain_pct"],-1.1833788945135675)
        self.assertEqual(summary[1]["paired"],5)

    def test_branch_isolation(self):
        mapping = SimpleNamespace(n=1,index=lambda flat:flat[:,-1].long())
        data = torch.tensor([[.1,0.],[.4,0.],[.8,0.],[.2,1.],[.5,1.],[.9,1.]],dtype=torch.double)
        labels = torch.tensor([-.3,.7,.8,.9,.4,.3],dtype=torch.double)
        q = torch.tensor([[[.15,0.]],[[.65,1.]],[[.2,2.]]],dtype=torch.double,requires_grad=True)
        for cold in (True,False):
            for n in (1,2,3):
                take = [*range(n),3,4,5]
                def predict(y):
                    model = LocalMargin(mapping,data[take],y[take],mapping.index(data[take]),cold,3,"stall_speed")
                    return model.posterior(q)
                p = predict(labels)
                other = labels.clone()
                other[3:] *= -10
                o = predict(other)
                for v,w in ((p.mean,o.mean),(p.variance,o.variance)):
                    torch.testing.assert_close(v[0],w[0],rtol=0,atol=1e-10)
                self.assertGreater(abs((p.mean[1]-o.mean[1]).item()),.001)
                self.assertEqual((p.mean[2].item(),p.variance[2].item()),(0.,1.))
                grad, = torch.autograd.grad((p.mean+p.variance).sum(),q)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(abs(grad[0,0,0].item()),1e-8)
                self.assertEqual(grad[2].abs().sum().item(),0.)

    @skipUnless(os.getenv("X57_MOCK_FULL")=="1","starts two local optimizer processes")
    def test_mock_and_resume(self):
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
        nodes=(9,12)
        old={(s,n):dict(self.old[s,16],n=n) for s in seeds for n in nodes}
        uploaded=[]
        def push(folder,plan,files):
            self.assertTrue(all(path.is_file() for path in files))
            uploaded.append(b.read(folder/"report.json")["new_calls"])
        with TemporaryDirectory() as tmp,patch.multiple(r,SEEDS=seeds,END=12,NODES=nodes), \
             patch.multiple(r.prev,SEEDS=seeds,NODES=nodes),patch.object(r.Campaign,"expected_calls",8), \
             patch.multiple(r.runner,TOTAL=8,END=12),patch.object(b,"verify_base"), \
             patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":SimpleNamespace(locked=lambda _:nullcontext())}), \
             patch.object(b.subprocess,"run",side_effect=simulate) as calls,patch.object(r.prev,"publish",push):
            for _ in range(2):
                job=r.Campaign(Path(tmp),dict(code="test",workers=2),self.p)
                job.execute(self.ref,old,False)
            self.assertEqual(calls.call_count,8)
            self.assertEqual(uploaded,[2,8,2,8])
            for a in r.ARMS:
                p=job.histories[155921,a]
                self.assertEqual(p[8]["proposal"]["risk_stage"],"completion")
                self.assertEqual(p[11]["proposal"]["risk_stage"],"performance")
