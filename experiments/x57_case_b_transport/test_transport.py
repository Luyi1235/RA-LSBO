"""Zero-RCAIDE tests of sizing, the physical adapter, billing and publication."""
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from experiments.x57_case_b_transport import run as r
from experiments.x57_case_b_transport import payload as p
from experiments.x57_case_c_payload.prepare import FROZEN, frozen_equations, wing_model
from ra_lsbo.x57_energy_stop import MISSION_SEGMENTS, stopped_metrics


class Transport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = r.base.X57LiveProblem(FROZEN, r.base.HERE/"config.json", r.HERE/"unused")
        cls.plan, cls.checks = r.prepare(cls.problem, FROZEN, "test", 12)
        cls.tasks = cls.plan["tasks"]
        cls.roster, cls.refs, _ = r.inputs()

    def test_reference_and_accounting(self):
        self.assertEqual((len(self.tasks), len(self.plan["reused"])), (98, 34))
        self.assertEqual(sum(row["outcome"] == "engineering_energy_stop" for row in self.plan["reused"]), 10)
        self.assertEqual(sum(row["outcome"] == "completed_stall_unresolved" for row in self.plan["reused"]), 1)
        for check in self.checks:
            for name, m in check.items():
                self.assertAlmostEqual(m["mission_kg"], 1115+p.LEVELS[name]+m["wing_kg"])
                self.assertEqual(m["mission_kg"], m["design_mass_kg"])
        self.assertEqual(41+p.FIXED, 1156.)

    def test_continuous_and_invalid_loads(self):
        fn = frozen_equations(FROZEN)
        w = wing_model(self.roster[0]["candidate"]["continuous"])
        values = [p.sizing(fn, v)[0](w) for v in (20.5, 32.17, 41., 52., 61.5)]
        self.assertTrue(all(a < b for a,b in zip(values, values[1:])))
        self.assertAlmostEqual(values[2], fn(w))
        self.assertAlmostEqual(p.efficiency(41., 41000.), 1.)
        self.assertIsNone(p.efficiency(41., None))
        for a in (float("nan"), -1., True, 0., 61.6):
            with self.assertRaises(ValueError):
                p.payload(a)
        with self.assertRaises(ValueError):
            p.efficiency(41, 0)

    def test_installed_physics(self):
        for name, value in p.LEVELS.items():
            wing = wing_model(self.roster[0]["candidate"]["continuous"])
            wing.mass_properties = NS()
            wing.spans, wing.chords = NS(projected=10.), NS(root=1.2)
            cfg = NS(mass_properties=NS(center_of_gravity=[[1.,0.,0.]]),wings=NS(main_wing=wing))

            class Configs(list):
                base = cfg

            proc = NS(_compute_wing_mass_torenbeek=frozen_equations(FROZEN))

            def weight(obj):
                w = proc._compute_wing_mass_torenbeek(wing)
                wing.mass_properties.mass = w
                cfg.mass_properties.max_takeoff = 1156+w
                return obj

            sink = {}
            audit = dict(segments=[])
            prop = NS(install=lambda *args: sink.update(propulsion_research={"weight":{}}))
            solver = NS(install_mission_solver=lambda *args: None)
            ops = NS(weights=weight, post_process=lambda obj: cfg.mass_properties.max_takeoff)
            obj = NS(vehicle_configurations=Configs([cfg]), procedure=ops,
                     analyses=[NS(weights=NS(vehicle=cfg),energy=NS(vehicle=cfg))])
            evaluator = NS()
            with patch.dict(sys.modules, {"problems.x57":NS(propulsion_research=prop, mission_solver=solver),
                                          "Procedure":proc}):
                p.install(dict(payload_kg=value, mode=name), audit)
                prop.install(evaluator,obj,sink,{})
                ops.weights(obj)
                self.assertAlmostEqual(ops.post_process(obj),self.checks[0][name]["mission_kg"])
                self.assertAlmostEqual(cfg.mass_properties.takeoff,ops.post_process(obj))
                self.assertGreater(evaluator._structural_ratio(cfg,{"thickness_to_chord":.12}),0)

    def response(self, t):
        i = t["design"]
        d = self.roster[i%24]
        speed = d["stall_g_mps"]+31.4
        metrics = dict(mission_profile=t["config"]["mission"], energy_audit_status="passed",
                       terminal_energy_Wh=d["terminal_Wh"], final_soc=d["final_soc"],
                       stall_speed_mps=speed, simplified_powered_lift=dict(equivalent_stall_speed_mps=speed),
                       structural_ratio=self.refs[d["task_id"]]["structure"])
        g = dict.fromkeys(self.problem.required_constraints,-.1)
        g.update(t["precheck"], stall_speed=d["stall_g_mps"])
        raw = dict(status="ok", objective=d["stored_Wh"], metrics=metrics, solver_success=True, constraints=g)
        m = self.checks[i][t["mode"]]
        audit = dict(mass=dict(m,cg_m=[1.,0.,0.]), request_hash=r.base.digest(t), segments=[
            dict(tag=k,minimum_kg=m["mission_kg"], maximum_kg=m["mission_kg"]) for k in MISSION_SEGMENTS])
        return raw,audit

    def test_missing_energy_and_quarantine(self):
        t = self.tasks[0]
        raw, audit = self.response(t)
        raw["metrics"]["simplified_powered_lift"]["delta_cl"] = 20.
        row = r.validate(t, raw, audit, self.problem.required_constraints, self.checks[0])
        self.assertFalse(row["usable"])
        self.assertEqual(row["outcome"], "completed_stall_unresolved")
        seg = dict(segment="DER",converged=True,electrical_summary=[dict(
            bus="bus", terminal_energy_Wh=48000., duration_s=3600., minimum_terminal_power_W=47000.,
            maximum_terminal_power_W=49000., initial_charge_soc=1., final_charge_soc=.14)])
        raw.update(status="engineering_energy_stop",solver_success=False,objective=None,constraints={},
                   metrics=stopped_metrics([seg],t["config"]["mission"]))
        audit["segments"] = audit["segments"][:1]
        row = r.validate(t, raw, audit, self.problem.required_constraints, self.checks[0])
        self.assertEqual(row["terminal_lower_Wh"],48000.)
        self.assertIsNone(row["stored_Wh"])
        audit["mass"]["payload_kg"] += 1.
        with self.assertRaises(ValueError):
            r.validate(t, raw, audit, self.problem.required_constraints, self.checks[0])

    def test_mock_resume_and_report(self):
        with TemporaryDirectory() as dst:
            out = Path(dst)

            def simulate(args, **kwargs):
                self.assertEqual(Path(args[-3]), r.ENTRY)
                folder = Path(args[-1])
                task = r.base.read(folder/"request.json")
                raw,audit = self.response(task)
                r.base.write(folder/"started.json",dict(request_hash=r.base.digest(task),start=r.base.now(),pid=2))
                r.base.write(folder/"response.json",raw)
                audit.update(finish=r.base.now(),
                             response_sha256=hashlib.sha256((folder/"response.json").read_bytes()).hexdigest())
                r.base.write(folder/"mass.json",audit)

            with patch.dict(sys.modules,{"experiments.x57_five_method_paper.durable":NS(locked=lambda _:nullcontext())}), \
                    patch.object(r.base,"verify_base"),patch.object(r.base.subprocess,"run",side_effect=simulate) as call, \
                    patch("builtins.print"):
                for _ in range(2):
                    r.execute(out, self.problem, self.plan, self.checks)
                self.assertEqual(call.call_count,98)
                report = json.loads((out/"report.json").read_bytes())
                self.assertEqual(report["groups"]["all"]["by_payload"]["41.0"]["usable"],24)
                self.assertEqual(len((out/"pairs.csv").read_text().splitlines()),133)
                self.assertEqual(report["groups"]["cold"]["transitions"]["20.5->41"]["exact"],2)
                self.assertEqual(report["groups"]["historical"]["transitions"]["40->41"]["n"],24)
                self.assertNotIn("40->41",report["groups"]["cold"]["transitions"])
                self.assertLessEqual(report["peak"],12)


if __name__ == "__main__":
    unittest.main()
