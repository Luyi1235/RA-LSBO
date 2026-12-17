"""Offline tests for the dual-group diagnostic. No vehicle or mission evaluations."""
from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from . import allocation as a,run
from .test_arch import Study as _Fixture
from experiments.x57_case_c_payload.prepare import FROZEN

simulate=_Fixture.simulated_worker
del _Fixture


class Allocation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=run.Problem(FROZEN,"unused","B")
        cls.plan=run.plan_for(cls.p,"offline","allocation",12)

    def test_matrix(self):
        p=self.plan["rosters"]["0"]["points"]
        self.assertEqual({(x["continuous"]["wing_area"],x["discrete"]["lift_count"]) for x in p},
                         {(s,n) for s in a.AREAS for n in a.COUNTS})
        self.assertEqual(p[1],run.probes(self.p)[5])
        self.assertEqual(len(p),12)
        self.assertTrue(all(max(self.p.precheck(c).values())<=0 for c in p))
        self.assertEqual(self.plan["expected_calls"],12)
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN,"unused","A"),"offline","allocation",12)

    def test_grid_decision(self):
        g=[dict(grid=n,common=dict(available=True,cl_on=1.,cl_off=.9,delta_cl=.1,stall_mps=31.3)) for n in a.GRIDS]
        self.assertEqual(a.decision(g,"common"),"pass")
        self.assertEqual(a.decision(g[:2],"common"),"unobserved")
        g[0]["common"]["stall_mps"]=31.5
        self.assertEqual(a.decision(g,"common"),"grid_sensitive")
        g[1]["common"]["cl_on"]=170.
        self.assertEqual(a.decision(g,"common"),"quarantined")

    def test_calculation(self):
        # Real frozen selection/bisection and lift conversion with stub BEM, VLM and electric envelope.
        from problems.x57 import simplified_powered_lift as lift,powered_lift_probe as probe
        from copy import deepcopy
        props=[NS(tag=("lift_prop_" if i>=2 else "propulsor_")+str(i),active=True,
                  rotor=NS(tag=str(i),cruise=NS(design_angular_velocity=100.))) for i in range(6)]
        seed=NS(energy=NS(converters={str(i):NS(omega=np.array([[50. if i<2 else 90.]])) for i in range(6)}))
        bus=NS(efficiency=1.,avionics=NS(power_draw=0.),payload=NS(power_draw=0.))
        wing=NS(areas=NS(reference=10.25),tag="wing")
        v=NS(reference_area=10.25,wings=NS(main_wing=wing))
        candidate=NS(vehicle_configurations=NS(base=v),results=NS(base=NS(segments={"DER":NS(tag="DER",conditions=seed)})),
                     summary=NS(cl_max_3d=1.9,stall_speed=32.8),analyses=NS(base=NS(aerodynamics=NS(settings=NS()))))
        evaluator=NS(_network=lambda vehicle:NS(propulsors=props,busses={"bus":bus}))
        def bem(rot,c):
            r=c.energy.converters[rot.tag]
            r.power=r.omega**3
        def drive(props,c,soc,hotel):
            components=[dict(tag=p.tag,esc_input_W=float(c.energy.converters[p.rotor.tag].power[0,0])) for p in props]
            return dict(components=components,terminal_power_W=sum(r["esc_input_W"] for r in components),
                        within_reference_envelope=True)
        def vlm(c,options,vehicle):
            x=1.+(.002*float(c.energy.converters["2"].omega[0,0]) if options.propeller_wake_model else 0)
            return NS(CLift_wings={"wing":np.array([[x]])},CLift=np.array([[x]]),CDrag_induced=np.array([[.01]]))
        root="RCAIDE.Library.Methods."
        mocks={root+"Aerodynamics.Vortex_Lattice_Method.VLM":NS(VLM=vlm),
               root+"Powertrain.Converters.Rotor.compute_rotor_performance":NS(compute_rotor_performance=bem),
               root+"Powertrain.Converters.Rotor.Performance.Blade_Element_Momentum_Theory_Helmholtz_Wake":
               NS(wake_model=NS(compute_wake_induced_velocity=None))}
        diag=dict(maximum_terminal_power_W=2e6,minimum_recorded_soc=.2)
        report={}
        with patch.dict(sys.modules,mocks),patch.object(probe,"drive_power",drive), \
              patch.object(probe,"flight_conditions",lambda seed,*args:deepcopy(seed)):
            lift.calculate(candidate,evaluator,diag,lift.DEFAULTS,report)
            before=vars(candidate.summary).copy()
            result=a.compare(lift.calculate,candidate,evaluator,diag,lift.DEFAULTS,report)
            self.assertEqual(vars(candidate.summary),before)
            self.assertEqual(len(result["grids"]),3)
            for g in result["grids"]:
                common,other=g["common"],g["grouped"]
                self.assertLessEqual(other["terminal_W"],common["terminal_W"])
                self.assertAlmostEqual(other["aux_fraction"]/other["main_fraction"],1.8)
                self.assertGreater(other["aux_W"],common["aux_W"])
                self.assertAlmostEqual(common["stall_mps"],before["stall_speed"])

    def test_pipeline(self):
        from experiments.x57_case_b_formal import check
        fake=check.synthetic
        def fixture(task):
            raw=fake(task,stop=task["task"]=="012")
            if raw["solver_success"]:
                row=dict(available=True,cl_off=1.,cl_on=1.1,delta_cl=.1,stall_mps=31.)
                raw["metrics"]["shadow_allocation"]=dict(status="ok",grids=[
                     dict(grid=n,common=row,grouped=row) for n in a.GRIDS])
                if task["candidate_id"]==a.REFERENCE:
                    raw["objective"]=49162.43139074656
                    raw["metrics"]["stall_speed_mps"]=32.347895798235285
                    raw["metrics"]["simplified_powered_lift"]["equivalent_stall_speed_mps"]=32.347895798235285
                    raw["constraints"]["stall_speed"]=32.347895798235285-31.4
                    raw["status"]="constraint_violation"
            return raw
        locks=NS(locked=lambda path:nullcontext())
        with TemporaryDirectory() as temp,patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":locks}), \
                patch.object(check,"synthetic",fixture),patch.object(run.base,"evaluate",simulate()):
            out=Path(temp)/"allocation"
            out.mkdir()
            run.Campaign(out,self.plan,self.p,None,False).run(64)
            r=run.base.read(out/"allocation-n12"/"report.json")
            self.assertEqual(r["new_calls"],12)
            self.assertEqual(r["points"][-1]["common"],"unobserved")
            self.assertTrue(r["points"][-1]["lower_Wh"]>47000)
            self.assertIsNone(r["points"][-1]["stored_Wh"])
            self.assertEqual(len((out/"allocation-n12"/"power_split.csv").read_text().splitlines()),67)
