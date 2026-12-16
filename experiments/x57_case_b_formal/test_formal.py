"""No RCAIDE dispatch. Integration test uses real BO policies with synthetic responses."""
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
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
        cls.roster=[a.to_dict() for a in points[:INITIAL]]

    def test_frozen_setup(self):
        import hashlib
        from .cold_margin import BoundaryGP
        from .model import Policy, DIRECT
        from .check import fake_row
        ids=tuple(100000+int(hashlib.sha256(f"X57-CaseB-confirm-v1/{i}".encode()).hexdigest()[:8],16)%900000 for i in range(6))
        self.assertEqual(SEEDS,ids)
        for seed in ids:
            points,_=freeze_roster(self.problem.problem,seed)
            labels=[a.discrete["prop_layout"] for a in points[:INITIAL]]
            self.assertEqual([labels.count(layout) for layout in run.LAYOUTS],[4,4])
        rows=[fake_row(self.problem,dict(candidate=a,phase="initial",proposal={}),i,cold=True)
              for i,a in enumerate(self.roster,1)]
        with TemporaryDirectory() as tmp:
            state=Policy(self.problem,DIRECT,SEEDS[0],rows,Path(tmp)/"direct")
            self.assertIs(state.engine.optimizer.cold_margin_factory,BoundaryGP)
            self.assertEqual(state.ask()["proposal"]["risk_stage"],"completion")

    def test_design_payload(self):
        self.assertEqual(TOTAL,1728)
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
        self.assertEqual(r["neither_feasible"],1)
        for row in sample:
            if row["arm"]=="direct" and row["seed"]==SEEDS[-1]:
                row["best_kg_per_kWh"]=1.3
        self.assertEqual(results.pairs(sample)[0]["only_direct_feasible"],1)

    def test_four_checkpoint_refs(self):
        counts = [len(SEEDS)*(INITIAL+len(ARMS)*(n-INITIAL)) for n in results.NODES]
        self.assertEqual(counts,[288,768,1248,1728])
        with TemporaryDirectory() as d, patch.object(run.base,"ROOT",Path(d)):
            repo=Path(d)
            subprocess.check_call(["git","init","-q",str(repo)])
            git=run.base.git
            git("config","user.name","Archive test")
            git("config","user.email","test@example.org")
            git("config","commit.gpgsign","false")
            git("commit","--allow-empty","-m","base")
            code=git("rev-parse","HEAD")
            git("remote","add","origin",str(repo))
            for n in results.NODES:
                stage=repo/f"mock-n{n}"
                stage.mkdir()
                for name in ("plan.json","report.json","trajectories.csv","checkpoints.csv","paired.csv"):
                    (stage/name).write_text(str(n))
                for seed in SEEDS:
                    for arm in ("shared",*ARMS):
                        (stage/f"calls_{seed}_{arm}.jsonl.gz").write_bytes(b"mock")
                results.publish(stage,code)
                ref="refs/heads/results/"+stage.name
                sha=git("rev-parse",ref)
                self.assertEqual(git("show",f"{sha}:results/{stage.name}/report.json"),str(n))
                self.assertEqual(git("rev-parse",sha+"^"),code)
                results.publish(stage,code)
                self.assertEqual(git("rev-parse",ref),sha)
            self.assertEqual(git("rev-parse","HEAD"),code)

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
        patch_values=dict(TOTAL=total,END=10,NODES=(9,10),SEEDS=SEEDS[:1])
        with TemporaryDirectory() as d, patch.multiple(run,**patch_values), patch.multiple(results,**patch_values), \
                patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":NS(locked=lambda _:nullcontext())}), \
                patch.object(b,"verify_base"),patch.object(b.subprocess,"run",side_effect=simulate) as launches:
            out=Path(d)
            run.Campaign(out,plan,self.problem,upload=False).run()
            # A fully settled trajectory is verified without replay or redispatch.
            run.Campaign(out,plan,self.problem,upload=False).run()
            self.assertEqual(launches.call_count,total)
            for end in (9,10):
                folder=out/(out.name+f"-n{end}")
                report=b.read(folder/"report.json")
                self.assertEqual(report["calls"],INITIAL+len(ARMS)*(end-INITIAL))
                self.assertEqual(len(report["checkpoints"]), (end-INITIAL)*len(ARMS))
                self.assertEqual(max(r["n"] for r in report["checkpoints"]),end)


if __name__=="__main__":
    unittest.main()
