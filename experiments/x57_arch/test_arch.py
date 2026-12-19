"""No physical calls. Exercise geometry, accounting, selection and failure cases."""
from types import SimpleNamespace as NS
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import ast
import gzip
import json
import math
import xml.etree.ElementTree as ET
import numpy as np

from experiments.x57_case_c_payload.prepare import FROZEN
from . import analysis,physics,domain,recheck
from .run import Problem,Campaign,SEEDS,plan_for,probes,base,parse_args
from .policies import fixture,synthetic_phase
from ra_lsbo.x57_cold_sampling import risk_coordinates
from ra_lsbo.budget import digest
from ra_lsbo.x57_cold_worker import sha256


class Study(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=Problem(FROZEN,"unused")
        cls.a=Problem(FROZEN,"unused","A")
        cls.pts=probes(cls.p)

    def test_syntax39(self):
        for p in Path(__file__).parent.glob("*.py"):
            ast.parse(p.read_bytes(),feature_version=(3,9))

    def test_worker_limit(self):
        args=["--case","B","--stage","ablation","--r9"]
        self.assertEqual(parse_args(args).workers,12)
        for n in (1,8,12):
            self.assertEqual(parse_args(args+["--workers",str(n)]).workers,n)
        for n in (0,13,16):
            with patch("sys.stderr"), self.assertRaises(SystemExit) as err:
                parse_args(args+["--workers",str(n)])
            self.assertEqual(err.exception.code,2)

    def test_balance(self):
        from collections import Counter
        plan=plan_for(self.p,"code","ablation",12)
        self.assertEqual(plan["workers"],12)
        self.assertEqual(plan["expected_calls"],1392)
        counter=Counter()
        for info in plan["rosters"].values():
            counts=Counter(c["discrete"]["prop_layout"] for c in info["points"])
            self.assertEqual(sorted(counts.values()),[2,3,3])
            counter.update(counts)
        self.assertEqual(list(counter.values()),[16]*3)
        self.assertEqual(plan_for(self.p,"code","external",12)["expected_calls"],1344)

    def test_unique(self):
        self.assertEqual(len(self.p.space.configurations()),520)
        self.assertEqual(len(self.p.space.continuous),20)
        self.assertNotEqual(self.a.schema_id,self.p.schema_id)
        self.assertNotIn("payload_kg",self.a.space.default().continuous)

    def test_foil(self):
        for name,t in domain.TC.items():
            f=FROZEN/"problems/x57/model/Airfoils"/(name.replace("Clark_Y","Clark_y")+".txt")
            lines=f.read_text().splitlines()
            n=int(float(lines[1].split()[0]))
            a=np.array([list(map(float,l.split())) for l in lines[2:] if l.strip()])
            self.assertAlmostEqual(max(a[:n,1]-np.interp(a[:n,0],a[n:,0],a[n:,1])),t,delta=.0003)

    def test_branch(self):
        for i,d in enumerate(self.p.space.configurations()):
            ordinal,family,branch=risk_coordinates(d,i)
            self.assertEqual(domain.LAYOUTS[family],d["prop_layout"])
            self.assertEqual(branch,i)
            self.assertEqual(ordinal,[0,d["propeller_count"]/4,d["lift_count"]/4][family])

    def test_area_and_winglet(self):
        for j,point in enumerate(self.pts):
            wing=NS(segments=[NS(tag=k,sweeps=NS()) for k in ("inboard","outboard","winglet","tip")],
                    chords=NS(),thickness_to_chord=.15)
            task=self.p.request(dict(candidate=point),"code",0,"shared",j+1)
            physics.wing_sections(wing,task)
            sections=physics.check_wing(wing,task)
            self.assertAlmostEqual(sections[-2]["dihedral_deg"],70. if j>=9 else 2.)
            c=point["continuous"]
            s=sum((v["eta"]-u["eta"])*(v["chord_m"]+u["chord_m"])/2
                  for u,v in zip(sections,sections[1:]))*math.sqrt(c["aspect_ratio"]*c["wing_area"])
            self.assertAlmostEqual(c["wing_area"],s)
            wing.segments[1].twist+=.1
            with self.assertRaises(ValueError):
                physics.check_wing(wing,task)

    def test_interference(self):
        from copy import deepcopy
        point=deepcopy(self.pts[2])
        point["discrete"]["lift_count"]=12
        point["continuous"].update(lift_diameter=.69,lift_spread=.70)
        self.assertGreater(self.p.precheck(point)["prop_disk_clearance"],0.)
        with self.assertRaises(ValueError):
            self.p.request(dict(candidate=point),"code",0,"shared",1)

    def test_geometry_only(self):
        from copy import deepcopy
        x=deepcopy(self.pts[0])
        x["continuous"]["payload_kg"]=61.5
        edge=analysis.edges(self.p,x)
        self.assertTrue(next(v for v in edge if v["variable"]=="payload_kg")["exact"])
        self.assertNotIn("lift_diameter",[v["variable"] for v in edge])
        self.assertNotIn("winglet_cant_angle",[v["variable"] for v in edge])
        ET.fromstring(analysis.drawing(self.p,[("initial",None),("best",self.pts[2])]))

    def test_mass(self):
        s=self.p.config["geometry"]
        self.assertAlmostEqual(domain.installed(self.p.space.default().to_dict(),s)["delta_kg"],0)
        w=[]
        for point in (self.pts[0],self.pts[2]):
            req=self.p.request(dict(candidate=point),"code",0,"shared",1)
            w.append(domain.expected(FROZEN,req)[req["design"]][req["mode"]])
        self.assertGreater(w[1]["wing_kg"],w[0]["wing_kg"])
        self.assertGreater(w[1]["mission_kg"],w[0]["mission_kg"])

    def test_duty(self):
        source=np.array([[537.6],[500.]])
        ratios=physics.duty(.93,268.8,source)
        self.assertAlmostEqual(ratios[0,0],.465)
        np.testing.assert_allclose(ratios*source,249.984)
        np.testing.assert_allclose(physics.duty(.94,268.8,source)*source,252.672)
        np.testing.assert_allclose(physics.duty(0.,268.8,source),0.)
        for v in (0.,-1.,float("nan"),100.):
            with self.assertRaises(ValueError):
                physics.duty(.93,268.8,v)
        # P0 first rejected DER trial, including the recorded hotel load.
        first=30+537.6*(2*.5*675.7669746702221+8*.93*23.664894852186908)/.95
        self.assertAlmostEqual(first,482078.26,places=2)

    def test_auxiliary_control(self):
        shape=(3,1)
        p=NS(tag="lift_prop_0",rotor=NS(tag="r"),motor=NS(nominal_voltage=268.8),
             electronic_speed_controller=NS(tag="esc"))
        esc=NS(inputs=NS(voltage=np.full(shape,537.6),power=np.full(shape,5200.)),outputs=NS())
        class Conditions(NS):
            __setitem__=object.__setattr__
        rotor=Conditions(omega=np.full(shape,500.))
        label="lift_prop_0"
        energy=NS(modulators={"esc":esc},converters={"r":rotor},
                  propulsors={"main":NS(throttle=np.full(shape,.28)),label:NS()})
        it=NS(unknowns=NS(network=lambda seg:None),conditions=NS(aerodynamics=lambda seg:None))
        seg=NS(tag="DER",process=NS(iterate=it),state=NS(conditions=NS(energy=energy)))
        trace={}
        physics.apply_controls(seg,NS(propulsors={label:p}),["main"],[label],.93,0.,trace)
        it.unknowns.network(seg)
        esc.throttle=energy.propulsors[label].throttle
        esc.outputs.voltage=esc.throttle*esc.inputs.voltage
        row=physics.drive_row(p,energy,.93)
        self.assertAlmostEqual(row["actual_mean_V"],249.984)
        self.assertAlmostEqual(trace["DER"]["duty"],.465)
        np.testing.assert_allclose(energy.propulsors["main"].throttle,.28)
        esc.outputs.voltage*=2
        with self.assertRaises(ValueError):
            physics.drive_row(p,energy,.93)
        physics.apply_controls(seg,NS(propulsors={label:p}),["main"],[label],0.,.01,trace)
        it.unknowns.network(seg)
        self.assertEqual(physics.drive_row(p,energy,0.)["input_mean_W"],0.)

    def test_command_and_stop(self):
        c=self.pts[2]["continuous"]
        self.assertEqual([physics.phase_command(k,c) for k in ("DER","ICA","cruise","Reserve_Cruise")],
                         [.93,.94,0.,0.])
        for p in (self.p,self.a):
            point=probes(p)[2]
            pick=dict(candidate=point,phase="initial",proposal={})
            row=fixture(p,0,"shared",1,pick,False)
            self.assertGreater(row["score"],0) if p.case=="B" else self.assertLess(row["score"],0)
            self.assertIsNone(fixture(p,0,"shared",4,pick,False)["score"])

    def test_area_slices(self):
        data=[dict(layout="wingtip",winglet="no",usable=True,wing_area=s,kg_per_kWh=v,stored_Wh=1/v)
              for s,v in [(12.,5.),(14.,2.),(10.25,3.)]]
        for case in ("A","B"):
            self.assertTrue(analysis.area_profiles(data,case)[0]["middle_strictly_best"])
        data[1]["usable"]=False
        self.assertIsNone(analysis.area_profiles(data,"B")[0]["middle_strictly_best"])

    @staticmethod
    def simulated_worker(enrich=None):
        from experiments.x57_case_b_formal.check import synthetic
        def simulate(parent,task,required,expected,stop,entry,validator):
            folder=parent/task["task"]
            point=task["point"]
            g,aux,_=domain.layout(point,task["config"]["geometry"])
            raw=synthetic(task)
            if "case_b_installation" in task:
                raw["metrics"]["simplified_powered_lift"]["applied"]=False
            if task["mode"]=="arch_B" and not any(k.endswith("_probe") and k!="hardware_probe" for k in task):
                fraction=1. if point["discrete"]["prop_layout"]==domain.TIP else .8
                tags=["propulsor_0","propulsor_1"]+[f"lift_prop_{i}" for i in range(len(aux))]
                raw["metrics"]["component_scaling"]=dict(components=[
                    dict(tag=t,nominal_exposed_fraction=1.,exposed_fraction=fraction,
                         full_loft_wetted_m2=1.,effective_wetted_m2=fraction) for t in tags])
            clock=task["key"]
            m=expected[task["design"]][task["mode"]]
            base.write(folder/"request.json",task)
            base.write(folder/"response.json",raw)
            audit=dict(mass=m,request_hash=digest(task),segments=[],realized_sections=task["stations"],
                       rotor_centres_m=g["y_positions_m"]+aux,phases=[],finish=clock+"-2",
                       response_sha256=sha256(folder/"response.json"))
            for seg in raw["metrics"]["mission_solver_segments"]:
                tag=seg["segment"]
                audit["segments"].append(dict(tag=tag,minimum_kg=m["mission_kg"],maximum_kg=m["mission_kg"]))
                if aux:
                    cmd=physics.phase_command(tag,point["continuous"])
                    phase=synthetic_phase(tag,cmd,len(aux))
                    if "case_b_installation" in task:
                        phase["aero"]=dict(aux_wetted_m2=len(aux)*.8,main_wetted_m2=1.6,
                                           wing_ref_m2=12.,vehicle_ref_m2=12.,nacelle_CdA_m2=.1,pylon_CdA_m2=0.)
                        if not cmd:
                            phase["residual_CdA_m2"]=task["hardware_probe"]["folded_m2"]
                    if "installed_drag" in task:
                        from . import integration
                        rate=integration.fraction(task,tag)
                        phase["installed_drag"]=dict(rate=rate,native_cd=.04,reduction_cd=.04*rate,
                                                      installed_cd=.04*(1.-rate))
                        phase["aero"]["total_CdA_m2"]=.48*(1.-rate)+phase["residual_CdA_m2"]
                    if not cmd and "cost_probe" in task:
                        phase["residual_CdA_m2"]=domain.stopped_area(point)*task["cost_probe"]["retain_drag"]
                    audit["phases"].append(phase)
            if enrich is not None:
                enrich(task,audit)
            base.write(folder/"mass.json",audit)
            base.write(folder/"started.json",dict(request_hash=digest(task),pid=1,start=clock+"-1"))
            result=validator(task,raw,audit,required,expected[task["design"]])
            result.update(pid=1,start=clock+"-1",finish=clock+"-2")
            base.write(folder/"settled.json",result)
            return result
        return simulate

    def test_gate_and_resume(self):
        with TemporaryDirectory() as temp,patch.object(base,"evaluate",self.simulated_worker()):
            folder=Path(temp)/"x57-arch-b-qualify-test"
            folder.mkdir()
            p=plan_for(self.p,"code","qualify",12)
            for _ in range(2):
                Campaign(folder,p,self.p,None,False).qualify()
            stage=folder/(folder.name+"-n12")
            self.assertTrue(base.read(stage/"report.json")["qualified"])
            self.assertEqual(len(gzip.open(stage/"calls.jsonl.gz").readlines()),12)

    def test_paired_dispatch(self):
        from contextlib import contextmanager, nullcontext
        from . import run
        import sys
        @contextmanager
        def fake_service(entry,exe,log,msg):
            idx=0
            def step(seed,prev,ask=True):
                nonlocal idx
                if not ask:
                    return
                idx+=1
                return dict(candidate=self.pts[idx-1],proposal={},phase="test")
            yield step
        locks=NS(locked=lambda path:nullcontext())
        with TemporaryDirectory() as temp,patch.object(base,"evaluate",self.simulated_worker()), \
                patch.object(run,"service",fake_service),patch.object(Campaign,"check",lambda s,a:None), \
                patch.object(run,"SEEDS",SEEDS[:1]), \
                patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":locks}):
            for stage in ("ablation","external"):
                folder=Path(temp)/("x57-arch-b-"+stage+"-test")
                folder.mkdir()
                plan=plan_for(self.p,"code",stage,12)
                campaign=Campaign(folder,plan,self.p,None,False)
                campaign.run(16)
                archive=folder/(folder.name+"-n16")
                report=base.read(archive/"report.json")
                self.assertEqual(report["new_calls"],40 if stage=="ablation" else 32)
                self.assertEqual(len(report["paired"]),3 if stage=="ablation" else 4)
                self.assertEqual({r["method"] for r in report["paired"]},{"RA-LSBO"})
                self.assertIn("RA-LSBO best feasible",(archive/f"seed-{SEEDS[0]}.svg").read_text())
                self.assertEqual({r["arm"] for r in report["summary"]},{"RA-LSBO",*plan["arms"]})
                ET.parse(archive/f"seed-{SEEDS[0]}.svg")
                self.assertGreater((archive/"boundary.csv").stat().st_size,100)

    def test_four_only(self):
        plan=plan_for(self.p,"test","qualify",12)
        with self.assertRaises(ValueError):
            recheck.attach(plan,self.p,b"corrupted")
        try:
            data=recheck.load(Path("D:/RA-LSBO"))
        except (OSError,recheck.subprocess.CalledProcessError):
            self.skipTest("P0 results not fetched")
        prior=recheck.attach(plan,self.p,data)
        self.assertEqual(plan["expected_calls"],4)
        with TemporaryDirectory() as temp,patch.object(base,"evaluate",self.simulated_worker()):
            folder=Path(temp)/"recheck"
            folder.mkdir()
            c=Campaign(folder,plan,self.p,None,False)
            c.source_rows=prior
            c.qualify()
            report=base.read(folder/"recheck-n12"/"report.json")
            self.assertEqual((report["new_calls"],report["reused_calls"]),(4,8))
            self.assertEqual([i["i"] for i in report["probes"] if i["source"]=="new"],[3,6,9,12])
            self.assertEqual(len(gzip.open(folder/"recheck-n12"/"calls.jsonl.gz").readlines()),4)
            self.assertEqual(len((folder/"recheck-n12"/"auxiliary_drives.csv").read_text().splitlines()),353)
