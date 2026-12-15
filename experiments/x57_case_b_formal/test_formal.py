"""No RCAIDE dispatch. Integration test uses real BO policies with synthetic responses."""
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from experiments.x57_case_c_payload.prepare import FROZEN
from experiments.x57_case_b_formal.model import Problem, expected, SEEDS, INITIAL, ARMS, KEY, TOTAL
from experiments.x57_case_b_formal.check import synthetic
from experiments.x57_case_b_formal import results, run
from ra_lsbo.x57_cold_sampling import freeze_roster
from ra_lsbo.x57_cold_worker import sha256


class TestTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem=Problem(FROZEN,"unused")
        points,_=freeze_roster(cls.problem.problem,SEEDS[0])
        cls.roster=[a.to_dict() for a in points]

    def test_design_payload(self):
        self.assertEqual(TOTAL,8832)
        self.assertEqual(len(self.roster),INITIAL)
        first=self.roster[0]
        def task(p):
            a=dict(first,continuous=dict(first["continuous"],payload_kg=p))
            return self.problem.request(dict(candidate=a),"x",SEEDS[0],"shared",1)
        a,b=task(20.5),task(61.5)
        self.assertNotEqual(a["candidate_id"],b["candidate_id"])
        self.assertEqual(a["candidate"],b["candidate"])
        self.assertNotIn(KEY,a["candidate"]["continuous"])
        self.assertGreater(expected(FROZEN,b)[b["design"]]["transport"]["mission_kg"],
                           expected(FROZEN,a)[a["design"]]["transport"]["mission_kg"])
        with self.assertRaises(ValueError):
            task(62.)

    def test_comparison(self):
        sample=[dict(arm=a,n=n,seed=s,best_kg_per_kWh=None if s==SEEDS[-1] else
                     (1.1 if a=="direct" else 1.)) for a in ARMS for n in results.NODES for s in SEEDS]
        r=results.pairs(sample)[0]
        self.assertEqual((r["wins"],r["unpaired"]),(5,1))
        self.assertAlmostEqual(r["mean_improvement_pct"],10.)

    @unittest.skipUnless(os.getenv("X57_MOCK_FULL")=="1","Set X57_MOCK_FULL=1 with both optimizer dependencies")
    def test_mock_campaign(self):
        # Load the extension before patch.dict restores sys.modules after the mock run.
        from ra_lsbo.x57_residual import screened
        b=run.base
        total=INITIAL+2*len(ARMS)
        plan=dict(code="test",workers=2,rosters={str(SEEDS[0]):dict(points=self.roster)},
                  optimizer_checks={a:dict(executable=sys.executable) for a in ARMS})
        def simulate(args,**kwargs):
            folder=Path(args[-1])
            task=b.read(folder/"request.json")
            i=int(task["task"])
            raw=synthetic(task,i%4==0,i%3==0)
            m=expected(FROZEN,task)[task["design"]]["transport"]
            receipt=dict(request_hash=b.digest(task),pid=1,start=b.now())
            b.write(folder/"started.json",receipt)
            b.write(folder/"response.json",raw)
            tags=[s["segment"] for s in raw["metrics"]["mission_solver_segments"]]
            audit=dict(mass=m,request_hash=b.digest(task),finish=b.now(),
                       response_sha256=sha256(folder/"response.json"),
                       segments=[dict(tag=t,minimum_kg=m["mission_kg"],maximum_kg=m["mission_kg"]) for t in tags])
            b.write(folder/"mass.json",audit)
        patch_values=dict(TOTAL=total,END=34,NODES=(32,34),SEEDS=SEEDS[:1])
        with TemporaryDirectory() as d, patch.multiple(run,**patch_values), patch.multiple(results,**patch_values), \
                patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":NS(locked=lambda _:nullcontext())}), \
                patch.object(b,"verify_base"),patch.object(b.subprocess,"run",side_effect=simulate) as launches:
            out=Path(d)
            run.Campaign(out,plan,self.problem).run()
            # A fully settled trajectory is verified without replay or redispatch.
            run.Campaign(out,plan,self.problem).run()
            self.assertEqual(launches.call_count,total)
            self.assertEqual(b.read(out/"report.json")["calls"],total)


if __name__=="__main__":
    unittest.main()
