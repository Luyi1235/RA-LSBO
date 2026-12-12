"""No RCAIDE imports. Run from repository root with python -m unittest ..."""
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from experiments.x57_case_c_payload import run as r
from experiments.x57_case_c_payload.prepare import FROZEN, frozen_equations, wing_model
from experiments.x57_case_c_payload.mass import ledger, check_segment


class TestMass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checks = r.preflight()
        cls.problem = r.X57LiveProblem(FROZEN, r.HERE/"config.json", r.HERE/"unused")
        cls.tasks = r.tasks(cls.problem, "dummy")
        cls.designs, cls.refs, _ = r.inputs()

    def test_controls_and_pairs(self):
        self.assertEqual(len(self.tasks), 50)
        self.assertEqual(len(self.checks), 24)
        for row in self.checks:
            self.assertLess(row["control_error_kg"], 1e-6)
            self.assertGreater(row["change_in_wing_kg"], 0)
            self.assertAlmostEqual(row["heavy"]["mission_kg"]-row["normal"]["mission_kg"], r.mass.DELTA_KG)
            self.assertEqual(row["normal"]["wing_kg"],row["heavy"]["wing_kg"])

    def test_envelope(self):
        for a in ((150, 10, 11), (151, 9, -2), (float("nan"), 10, 3), (0, 0, 0)):
            with self.assertRaises(ValueError):
                ledger(*a)

    def test_audit(self):
        audit = dict(mass=ledger(120, 10, 5),segments=[])
        s = NS(tag="DER", state=NS(conditions=NS(weights=NS(total_mass=[[1281.]]))))
        check_segment(s, audit)
        s.state.conditions.weights.total_mass = [[1291.0]]
        with self.assertRaises(ValueError):
            check_segment(s, audit)

    def test_sizing_hooks(self):
        for mode in r.mass.LOADS:
            wing = wing_model(self.designs[0]["candidate"]["continuous"])
            wing.mass_properties = NS()
            wing.spans, wing.chords = NS(projected=10.), NS(root=1.2)
            config = NS(mass_properties=NS(center_of_gravity=[[1.,0.,0.]]),wings=NS(main_wing=wing))
            class Configs(list):
                base = config
            procedure = NS(_compute_wing_mass_torenbeek=frozen_equations(FROZEN))
            def native_weight(n):
                w = procedure._compute_wing_mass_torenbeek(wing)
                wing.mass_properties.mass = w
                config.mass_properties.max_takeoff = 1156+w
                return n
            def native_post(n):
                self.assertEqual(config.mass_properties.max_takeoff,config.mass_properties.takeoff)
                return n
            sink = {}
            audit = dict(segments=[])
            prop = NS(install=lambda *args: sink.update(propulsion_research={"weight":{}}))
            sol = NS(install_mission_solver=lambda *args: None)
            mod = NS(propulsion_research=prop, mission_solver=sol)
            ops = NS(weights=native_weight,post_process=native_post)
            obj = NS(vehicle_configurations=Configs([config]), procedure=ops,
                     analyses=[NS(weights=NS(vehicle=config),energy=NS(vehicle=config))])
            evaluator = NS()
            with patch.dict(sys.modules, {"problems.x57":mod, "Procedure":procedure}):
                r.mass.install(mode,audit)
                prop.install(evaluator,obj,sink,{})
                ops.weights(obj)
                ops.post_process(obj)
                self.assertEqual(config.mass_properties.max_takeoff,self.checks[0][mode]["design_mass_kg"])
                self.assertEqual(config.mass_properties.takeoff,self.checks[0][mode]["mission_kg"])
                self.assertGreater(evaluator._structural_ratio(config,{"thickness_to_chord":.12}),0)

    def response(self, t):
        i = t["design"]
        d = self.designs[i]
        mass = self.checks[i][t["mode"]]
        metrics = dict(mission_profile=t["config"]["mission"],energy_audit_status="passed",
                       terminal_energy_Wh=d["terminal_Wh"],final_soc=d["final_soc"],
                       stall_speed_mps=d["stall_g_mps"]+31.4,
                       structural_ratio=self.refs[t["source"]]["structure"])
        g = dict.fromkeys(self.problem.required_constraints,-.1)
        g.update(t["precheck"], stall_speed=d["stall_g_mps"])
        raw = dict(status="ok",objective=d["stored_Wh"],metrics=metrics,solver_success=True,constraints=g)
        audit = dict(mass=dict(mass,cg_m=[1.,0.,0.]),request_hash=r.digest(t),segments=[
            dict(tag=k,minimum_kg=mass["mission_kg"],maximum_kg=mass["mission_kg"]) for k in r.MISSION_SEGMENTS])
        return raw,audit

    def test_no_cross_task(self):
        raw, audit = self.response(self.tasks[2])
        with self.assertRaises(ValueError):
            r.validate(self.tasks[26],raw,audit,self.problem.required_constraints,self.checks[0])

    def test_verified_stop(self):
        from ra_lsbo.x57_energy_stop import stopped_metrics
        t = self.tasks[26]
        raw, audit = self.response(t)
        seg = dict(segment="DER",converged=True,electrical_summary=[dict(
            bus="bus", terminal_energy_Wh=48000., duration_s=3600., minimum_terminal_power_W=47000.,
            maximum_terminal_power_W=49000.,initial_charge_soc=1.,final_charge_soc=.14)])
        raw.update(status="engineering_energy_stop", solver_success=False, objective=None,
                   constraints={}, metrics=stopped_metrics([seg], t["config"]["mission"]))
        audit["segments"] = audit["segments"][:1]
        row = r.validate(t,raw,audit,self.problem.required_constraints,self.checks[0])
        self.assertEqual(row["terminal_lower_Wh"],48000.)
        self.assertIsNone(row["stall_g"])
        self.assertIsNone(row["stored_Wh"])
        raw["metrics"]["engineering_energy_stop"]["terminal_energy_lower_Wh"] = 51000
        with self.assertRaises(ValueError):
            r.validate(t,raw,audit,self.problem.required_constraints,self.checks[0])

    def test_recovery(self):
        with TemporaryDirectory() as dst, patch.dict(sys.modules,{
                "experiments.x57_five_method_paper.durable":NS(locked=lambda _:nullcontext())}):
            folder = Path(dst)/"00-normal"
            folder.mkdir()
            r.write(folder/"started.json",{})
            with self.assertRaisesRegex(ValueError,"Unresolved dispatch"):
                r.qualification(Path(dst),{},self.problem,self.checks)

    def test_mock_run_resume_and_publish(self):
        with TemporaryDirectory() as dst:
            base = Path(dst)
            out = base/"trial"
            out.mkdir()
            def execute(args, **kwargs):
                folder = Path(args[-1])
                t = r.read(folder/"request.json")
                raw, audit = self.response(t)
                r.write(folder/"started.json",dict(request_hash=r.digest(t),start=r.now(),pid=2))
                r.write(folder/"response.json",raw)
                audit.update(finish=r.now(),response_sha256=r.hashlib.sha256((folder/"response.json").read_bytes()).hexdigest())
                r.write(folder/"mass.json",audit)
            plan = dict(workers=12,tasks=self.tasks)
            with patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":NS(locked=lambda _:nullcontext())}), \
                    patch.object(r,"verify_base"),patch.object(r.subprocess,"run",side_effect=execute) as call, \
                    patch("builtins.print"):
                for _ in range(2):
                    r.qualification(out,plan,self.problem,self.checks)
                self.assertEqual(call.call_count,50)
                self.assertEqual(r.read(out/"report.json")["joint_pass"],24)
            r.write(out/"plan.json",plan)
            r.write(out/"mass_check.json",self.checks)
            repo = base/"repo"
            subprocess.check_call(["git","init","-q",str(repo)])
            with patch.object(r,"ROOT",repo):
                r.git("config","user.email","local@example.com")
                r.git("config","user.name","Test")
                r.git("commit","--allow-empty","-m","base")
                code = r.git("rev-parse","HEAD")
                r.git("remote","add","origin",str(repo))
                r.publish(out,code,True)
                r.publish(out,code,True)
                self.assertEqual(r.git("rev-parse","HEAD"),code)
                self.assertEqual(r.git("rev-parse","results/trial"),r.read(out/"commit.json")["sha"])


if __name__ == "__main__":
    unittest.main()
