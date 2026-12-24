"""No solver. Synthetic X57 observations, real R9 dispatch and gate logic."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.x57_case_c_payload.prepare import FROZEN
from . import cbo20 as m, cbo_interface as q, policies


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {}
        for case in "AB":
            _, source = m.x.make_plan(FROZEN,case,m.z.CODE,90)
            p, plan = m.make_plan(FROZEN,case,"test",source,80)
            seed = m.SEEDS[0]
            points = plan["rosters"][str(seed)]["points"]
            rows = [policies.fixture(p,seed,"shared",i,dict(candidate=pt,phase="initial",proposal={}),False)
                    for i,pt in enumerate(points,1)]
            if case=="B":
                rows = [m.x.r4.objective(r) for r in rows]
            cls.data[case] = p,plan,seed,rows,source

    def test_timeout_and_matrix(self):
        self.assertEqual(m.COUNT,80)
        self.assertEqual([2*m.calls(n) for n in m.NODES],[640,1920,3200,4480])
        for p,plan,seed,rows,old in self.data.values():
            self.assertEqual(old["config"]["runtime"]["timeout_seconds"],1800)
            self.assertEqual(plan["config"],dict(old["config"],runtime={"timeout_seconds":3600}))
            self.assertEqual(plan["dispatch_cap_Wh"],47000)
            self.assertEqual(set(plan["new_arms"]),set(map(str,m.SEEDS)))
            for arm in m.ARMS:
                task=m.run.request_for(p,plan,seed,arm,9,dict(candidate=rows[0]["candidate"]))
                self.assertEqual(task["config"]["runtime"]["timeout_seconds"],3600)
                self.assertEqual(task["mode"],"arch_"+p.case)
                self.assertNotIn("archsbo",plan)

    def test_roundtrip_and_mask(self):
        for p,plan,seed,rows,_ in self.data.values():
            for roster in plan["rosters"].values():
                for point in roster["points"]:
                    u=q.encode(p,point)
                    self.assertEqual(len(u),len(p.space.variables))
                    self.assertEqual(p.space.key(q.decode(p,u)),p.space.key(p.candidate_class(**point)))
            with self.assertRaises(ValueError):
                q.decode(p,[2.]*len(p.space.variables))

    def test_no_unobserved_labels_or_infeasible_targets(self):
        for p,plan,seed,rows,_ in self.data.values():
            for i,r in enumerate(rows,1):
                m.x.audit_row(plan,r,seed,"shared",i)
                obs=q.observation(p,r)
                self.assertEqual(set(obs),{"x","loss","g","violation_only"})
                self.assertEqual(obs["loss"],-r["score"] if r["feedback"]["usable"] else None)
                if i%4==0:
                    self.assertEqual(obs["g"],[None]*6)
                    self.assertEqual(obs["violation_only"],[False]*3+[True,False,False])
                    with self.assertRaises(ValueError):
                        q.observation(p,dict(r,worker_result={}))
            tampered=deepcopy(rows[2])
            tampered["feedback"]["optimization_loss"]=1e10
            tampered["proposal"]={"forecast":1e10}
            self.assertEqual(q.observation(p,tampered),q.observation(p,rows[2]))

    def test_cold_charge_and_determinism(self):
        for p,plan,s,rows,_ in self.data.values():
            history=[dict(rows[3],candidate=r["candidate"],candidate_id=r["candidate_id"],
                          evaluation=i) for i,r in enumerate(rows,1)]
            picks=[]
            for arm in m.ARMS:
                pick=q.choose(p,s,arm,history,None)
                m.audit(p,s,arm,history,pick)
                self.assertEqual(pick["proposal"]["fallback_reason"],"no_feasible")
                self.assertEqual(pick["proposal"]["native_asks"],0)
                self.assertEqual(m.run.request_for(p,plan,s,arm,9,pick)["key"],f"{s}/{arm}/009")
                picks.append(pick["candidate"])
            self.assertEqual(*picks)
            self.assertEqual(q.cold_reason("cbob",[{"loss":3.}]),"zero_objective_std")
            self.assertIsNone(q.cold_reason("becbo",[{"loss":3.}]))

    def test_gate_has_no_feedback_or_reranking(self):
        for p,plan,s,rows,_ in self.data.values():
            duplicate=q.encode(p,rows[0]["candidate"])
            fresh=q.encode(p,plan["rosters"][str(m.SEEDS[1])]["points"][0])
            for arm in m.ARMS:
                requests=[]
                def step(msg,n):
                    requests.append(msg)
                    return {"u":duplicate if len(requests)==1 else fresh,"internal_random":arm=="becbo"}
                pick=q.choose(p,s,arm,rows,step)
                m.audit(p,s,arm,rows,pick)
                self.assertEqual(list(requests[0]),["rows"])
                self.assertEqual(requests[1:],[{"retry":True}])
                self.assertFalse(pick["proposal"]["fallback"])
                self.assertEqual(pick["proposal"]["internal_random"],[1,2] if arm=="becbo" else [])
                self.assertEqual(pick["candidate"],q.decode(p,fresh).to_dict())
                exhausted=q.choose(p,s,arm,rows,lambda msg,n:{"u":duplicate,"internal_random":False})
                m.audit(p,s,arm,rows,exhausted)
                self.assertEqual(exhausted["proposal"]["native_asks"],100)
                self.assertEqual(exhausted["proposal"]["fallback_reason"],"native_limit")
                exhausted["proposal"]["fallback"]["stream"]=[]
                with self.assertRaises(ValueError):
                    m.audit(p,s,arm,rows,exhausted)

    def test_fail_closed(self):
        p,_,s,rows,_=self.data["A"]
        def broken(*args):
            raise TimeoutError()
        with self.assertRaises(TimeoutError):
            q.choose(p,s,"cbob",rows,broken)
        with self.assertRaises(ValueError):
            q.choose(p,s,"becbo",rows[:-1]+[dict(rows[-1],seed=999)],broken)
        with self.assertRaises(ValueError):
            q.choose(p,s,"RA-LSBO",rows,broken)

    def test_affinity(self):
        with patch.object(m.os,"sched_getaffinity",return_value={0,1,2}), \
                patch.object(m,"core_id",side_effect=lambda i:i%2):
            self.assertEqual(m.cpu_list("0,1"),[0,1])
            for value in ("0,2","1,1","1,3",""):
                with self.assertRaises(ValueError):
                    m.cpu_list(value)

    def test_dispatch_timeout_reaches_subprocess(self):
        from threading import Event
        for p,plan,s,rows,_ in self.data.values():
            task=m.run.request_for(p,plan,s,"cbob",9,dict(candidate=rows[0]["candidate"]))
            with TemporaryDirectory() as tmp, patch.object(m.base.subprocess,"run",side_effect=TimeoutError) as worker:
                with self.assertRaises(TimeoutError):
                    m.base.evaluate(Path(tmp),task,p.required_constraints,{},Event(),entry=m.run.ENTRY)
                self.assertEqual(worker.call_args.kwargs["timeout"],3600)
                self.assertFalse((Path(tmp)/"009"/"row.json").exists())

    def test_paired_export_both_cases(self):
        import csv
        import gzip
        from types import SimpleNamespace
        for p,plan,s,rows,_ in self.data.values():
            # Reporting fixture only. Audit the true gate separately in test_gate_... .
            with TemporaryDirectory() as tmp:
                c=SimpleNamespace(out=Path(tmp),p=p,plan=plan,initial={},old_results={})
                for seed in m.SEEDS:
                    c.initial[seed]=[dict(r,seed=seed) for r in rows]
                    for a in m.ALL:
                        if a in m.ARMS:
                            folder=c.out/"optimizers"/str(seed)/a
                            folder.mkdir(parents=True)
                        for i in range(9,17):
                            if a in m.ARMS:
                                m.base.write(folder/f"timing-{i:03d}.json",dict(cpu=0,fit_seconds=0.))
                            else:
                                c.old_results[seed,a,i]=m.x.compact(dict(rows[0],evaluation=i,candidate_id=str(i)))
                def verified(root,p,plan,s,a,i):
                    self.assertIn(a,m.ARMS)
                    return dict(rows[0],seed=s,arm=a,call_id=f"{s}/{a}/{i:03d}",evaluation=i,
                                candidate_id=str(i),started_at_utc=i*2,finished_at_utc=i*2+1,
                                proposal=dict(native_asks=1,n_objectives=2,refused=[],internal_random=[],fallback_reason=None))
                with patch.object(m.run,"verified",verified),patch.object(m,"audit"):
                    m.export(c,16)
                    m.export(c,16)
                root=c.out/"all20-n16"
                with gzip.open(root/"calls.jsonl.gz") as file:
                    self.assertEqual(sum(1 for line in file),320)
                with (root/"external_trajectories.csv").open() as file:
                    self.assertEqual(len(list(csv.DictReader(file))),2240)
                self.assertEqual((root/"raw_paired.csv").exists(),p.case=="B")
                for tag,count in (("",20),("_old",6),("_new",14)):
                    with (root/("external_paired"+tag+".csv")).open() as file:
                        table=list(csv.DictReader(file))
                        self.assertEqual(len(table),6)
                        self.assertTrue(all(int(r["pairs"])+int(r["unpaired"])==count for r in table))
