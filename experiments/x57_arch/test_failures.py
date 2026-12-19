"""R4 fault injection on synthetic workers. No physical dispatch or external writes."""
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from experiments.x57_case_b_formal import check
from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.budget import digest
from ra_lsbo.x57_response_energy import evidence
from . import domain, failures, policies, r3_start, r4, r4_policy, run, test_arch, test_case_b


def rejected(raw):
    m=raw["metrics"]
    m.update(failure_origin=dict(file="problems/x57/dep_diagnostics.py",function="energy_chain"),
             last_completed_stage="procedure.missions.design_mission",failure_stage="procedure.post_process",
             failure_message="ValueError: "+failures.MESSAGE,exception="ValueError")
    return dict(status="evaluation_error:ValueError",solver_success=False,objective=None,
                constraints=dict(solver=1.),metrics=m)


class Rejection(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=domain.Problem(FROZEN,"unused",revision=domain.R3)
        r4.enable(cls.p)
        cls.plan=run.plan_for(cls.p,"test","ablation",4)

    def test_inequalities_and_last_sample(self):
        def locate(b,r,e):
            return failures.violations("leg",[0,1],[40,b],[[5,r]],[[10,e]],["main"])
        self.assertEqual(locate(40,-.001,10),[])
        for key,args in [("negative_shaft",(40,-1,10)),("negative_conversion_loss",(40,12,10)),
                         ("unaccounted_bus_power",(9,5,10))]:
            row,=locate(*args)
            self.assertEqual((row["condition"],row["sample_index"]),(key,1))
            self.assertGreater(row["excess_W"],0)

    def test_requires_verified_evidence(self):
        seed=run.SEEDS[0]
        x=self.plan["rosters"][str(seed)]["points"][0]
        task=run.request_for(self.p,self.plan,seed,"shared",1,dict(candidate=x))
        checks=run.expected(FROZEN,task)[task["design"]]
        m=checks["arch_B"]
        raw=rejected(check.synthetic(task))
        audit=dict(mass=m,request_hash=digest(task),segments=[
            dict(tag=s,minimum_kg=m["mission_kg"],maximum_kg=m["mission_kg"]) for s in failures.MISSION_SEGMENTS])
        def receipt(a,r):
            return failures.power_receipt(task,r,a,self.p.required_constraints,checks)
        self.assertEqual(receipt(audit,raw)["outcome"],failures.OUTCOME)
        for a in (dict(audit,request_hash="wrong"),dict(audit,segments=[]),dict(audit,power_chain_failure=[])):
            with self.assertRaises(ValueError):
                receipt(a,raw)
        for key,value in [("failure_message","other"),("failure_origin",{}),("mda_evaluated",False)]:
            with self.assertRaises(ValueError):
                receipt(audit,dict(raw,metrics=dict(raw["metrics"],**{key:value})))
        broken=deepcopy(raw)
        broken["metrics"]["mission_solver_segments"][3]["converged"]=False
        with self.assertRaises(ValueError):
            receipt(audit,broken)
        with self.assertRaises(ValueError):
            receipt(audit,dict(raw,objective=1.))

    def test_capture_preserves_propulsor_and_sample(self):
        class Energy:
            converters={"shaft":NS(power=[[5.],[-1.]])}
            modulators={"controller":NS(inputs=NS(power=[[10.],[10.]]))}
            def __getitem__(self,tag):
                return NS(power_draw=[[40.],[40.]])
        c=NS(energy=Energy(),frames=NS(inertial=NS(time=[[0.],[1.]])))
        mission=NS(segments={"leg":NS(tag="leg",conditions=c)})
        nexus=NS(results=NS(base=mission),vehicle_configurations=NS(base=None))
        prop=NS(tag="main",rotor=NS(tag="shaft"),electronic_speed_controller=NS(tag="controller"))
        net=NS(propulsors=[prop],busses={"bus":NS(tag="bus")})
        row,=failures.capture(nexus,NS(_network=lambda vehicle:net))
        self.assertEqual((row["condition"],row["segment"],row["sample_index"],row["propulsor"]),
                         ("negative_shaft","leg",1,"main"))
        self.assertEqual(row["rotor_W"],-1.)
        json.dumps(row,allow_nan=False)

    def test_charged_rejection_continues_and_broken_claim_is_local(self):
        seed=run.SEEDS[0]
        arm=policies.ARMS[1]
        target=f"{seed}/{arm}/018"
        lost=f"{seed}/{policies.ARMS[2]}/019"
        synth=check.synthetic
        def simulate(task):
            raw=synth(task)
            return rejected(raw) if task["key"]==target else raw
        with patch.object(check,"synthetic",simulate):
            worker=test_arch.Study.simulated_worker()
        dispatches=[]
        def dispatcher(parent,task,required,expected,stop,**kwargs):
            path=parent/task["task"]
            if (path/"started.json").exists():
                return run_original(parent,task,required,expected,stop,**kwargs)
            dispatches.append(task["key"])
            return worker(parent,task,required,expected,stop,**kwargs)
        run_original=run.base.evaluate
        locks=NS(locked=lambda path:nullcontext())
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(run,"service",test_case_b.proposals), patch.object(run,"SEEDS",(seed,)), \
                patch.object(run.Campaign,"check",lambda self,a:None), \
                patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":locks}), \
                patch.object(run.base,"evaluate",dispatcher),patch.object(r3_start,"speed",return_value={}):
            root=Path(tmp)/"x57-arch-b-ablation-test"
            root.mkdir()
            campaign=run.Campaign(root,self.plan,self.p,None,False)
            campaign.run(32)
            row=run.verified(root,self.p,self.plan,seed,arm,18)
            self.assertTrue(row["charged"])
            self.assertEqual(row["feedback"]["outcome"],failures.OUTCOME)
            self.assertFalse(row["feedback"]["usable"])
            self.assertIsNone(row["score"])
            self.assertIsNone(row["feedback"]["optimization_loss"])
            self.assertIsNone(r4_policy.terminal_observation(row))
            self.assertTrue(all(x.kind=="missing" for x in evidence(row)))
            self.assertIn(f"{seed}/{arm}/019",dispatches)
            self.assertEqual(len(dispatches),104)
            report=json.loads((root/(root.name+"-n32")/"report.json").read_bytes())
            self.assertEqual(report["invalid_propulsion_power"],1)
            self.assertEqual(report["new_calls"],104)
            # Remove access to one simulated response by renaming it. A resume
            # must not redispatch the paid claim, even when no row is present.
            folder=root/"tasks"/lost
            for k in ("response","row"):
                (folder/(k+".json")).rename(folder/(k+".held"))
            resumed=run.Campaign(root,self.plan,self.p,None,False)
            with self.assertRaisesRegex(ValueError,"isolated.json"):
                resumed.run(48)
            self.assertFalse(resumed.stop.is_set())
            self.assertEqual(set(resumed.blocked),{lost.rsplit("/",1)[0]})
            self.assertEqual(dispatches.count(lost),1)
            self.assertEqual(dispatches.count(target),1)
            self.assertEqual(len(dispatches),104+3*16)
            self.assertFalse((root/(root.name+"-n48")/"report.json").exists())
            self.assertTrue((root/"incomplete-n48.json").exists())
            for k in ("response","row"):
                (folder/(k+".held")).rename(folder/(k+".json"))
            run.Campaign(root,self.plan,self.p,None,False).run(48)
            self.assertEqual(len(dispatches),8+4*(48-8))
            self.assertEqual(len(set(dispatches)),len(dispatches))
            self.assertEqual(json.loads((root/"isolated.json").read_bytes()),{})
