"""P0.6 tests. No live dispatch. Real P0.5 references, synthetic treatments."""
from contextlib import nullcontext
from copy import deepcopy
import csv
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from experiments.x57_case_b_formal import check
from experiments.x57_case_c_payload.prepare import FROZEN
from . import domain, hardware as h, physics, run, test_arch


class Hardware(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = run.Problem(FROZEN, "unused")
        cls.plan = run.plan_for(cls.p, "offline", "hardware", 12)

    def task(self, i):
        x = self.plan["rosters"]["0"]["points"][i-1]
        return run.request_for(self.p, self.plan, 0, "shared", i, dict(candidate=x))

    def sources(self):
        try:
            data = h.load(run.core.HOME)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("P0.5 archive unavailable")
        return h.controls(self.plan, self.p, data)

    def test_block(self):
        self.assertEqual(set(self.sources()), {1, 4, 7, 10})
        self.assertEqual(self.plan["expected_calls"], 12)
        self.assertFalse(self.plan["arms"])
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN, "unused", "A"), "offline", "hardware", 12)
        with self.assertRaises(ValueError):
            h.controls(self.plan, self.p, b"wrong")
        for i in range(1, 13):
            task = self.task(i)
            spec = task["hardware_probe"]
            n = task["point"]["discrete"]["lift_count"]
            self.assertEqual(spec["each_N"]*n, 105*n if spec["mode"] == "retrofit" else 630)
            self.assertTrue(task["current_probe"])
            nominal = domain.installed(task["point"], task["config"]["geometry"])
            self.assertEqual(h.check_task(task, nominal), task["installed"])
            self.assertEqual(nominal["main"], task["installed"]["main"])
            if spec["revised"]:
                self.assertLess(spec["folded_m2"], domain.stopped_area(task["point"]))
                self.assertLess(spec["motor_each_kg"], 2.34)
            else:
                self.assertEqual(nominal, task["installed"])
            m = domain.expected(FROZEN, task)[task["design"]][task["mode"]]
            self.assertAlmostEqual(m["mission_kg"], 1156+task["installed"]["delta_kg"]+m["wing_kg"])
            task["hardware_probe"]["each_N"] += 1.
            with self.assertRaises(ValueError):
                h.check_task(task, nominal)

    def test_conversion(self):
        self.assertAlmostEqual(h.fold_coefficient(), .00226418817)
        self.assertAlmostEqual(h.power_estimate(105.), 6412.605388816617)
        self.assertGreater(h.power_estimate(157.5), h.power_estimate(105.)*1.5)
        self.assertAlmostEqual(self.task(3)["hardware_probe"]["motor_each_kg"], 2.152294, places=5)

    def test_rotor_geometry(self):
        from problems.x57.component_scaling import equivalent_diameter
        for i in (1, 3, 6):
            t = self.task(i)
            spec = t["hardware_probe"]
            group = NS(propulsors=[NS(tag="a"), NS(tag="b")], busses={"bus": NS()})
            cfg = NS(_lsbo_propulsion_layout=dict(y_positions_m=[-4.,4.], total_disk_area_m2=4., constraints={}))
            ref = NS(rotor=NS(origin=[[0., 0., 0.]], tip_radius=.86, hub_radius=.12, cruise=NS()),
                     motor=NS(), electronic_speed_controller=NS(),
                     nacelle=NS(length=1.1, diameter=.6, areas=NS(wetted=2.),
                                segments=[NS(width=.7, height=.5), NS(width=.4, height=.3)]))
            evaluator = NS(Units=NS(rpm=math.pi/30), _network=lambda _: group,
                           _reference_propulsor=lambda _: ref, design_electric_rotor=lambda p: None)
            _, y, _ = domain.layout(t["point"], t["config"]["geometry"])
            physics.append_auxiliary(evaluator, cfg, None, y, t)
            self.assertEqual(len(group.propulsors), 2+len(y))
            for p in group.propulsors[2:]:
                self.assertEqual(p.rotor.cruise.design_thrust, spec["each_N"])
                self.assertAlmostEqual(p.nacelle.length, 1.1*.48/1.72)
                d = equivalent_diameter([(s.width, s.height) for s in p.nacelle.segments])
                self.assertAlmostEqual(d, spec["nacelle_m"] or math.sqrt(.35)*.48/1.72)
            self.assertEqual(ref.nacelle.segments[0].width, .7)

    def test_fold_schedule(self):
        from problems.x57 import dep_groups
        t = self.task(3)
        props = [NS(tag=k) for k in ("left", "right", *(f"lift_prop_{i}" for i in range(4)))]
        net = NS(propulsors=props, busses={"bus": NS()})
        def segment(tag):
            return NS(tag=tag, flight_dynamics=NS(), process=NS(post_process={}),
                      assigned_control_variables=NS(throttle=NS()),
                      analyses=NS(energy=NS(vehicle=NS(networks={"e": net}))))
        mission = NS(segments={k: segment(k) for k in dep_groups.SEGMENTS},
                     process=NS(initialize=NS(energy=lambda m: None)))
        with patch.object(physics, "apply_controls") as hook:
            physics.schedule(NS(missions=NS(base_mission=mission)), t, {"propulsion_research": {}}, {})
            mission.process.initialize.energy(mission)
        self.assertEqual([call.args[5] for call in hook.call_args_list],
                         [0., 0.] + [t["hardware_probe"]["folded_m2"]]*9)

    def test_pipeline(self):
        refs = self.sources()
        fake, evaluate = check.synthetic, run.base.evaluate
        def synthetic(task):
            raw = fake(task, stop=task["task"] == "012")
            if not raw["solver_success"]:
                return raw
            s = task["hardware_probe"]
            old = refs[s["anchor"]]["worker_result"]["metrics"]
            m = raw["metrics"]
            for key in ("component_scaling", "propulsion_research", "shadow_current",
                        "minimum_recorded_soc", "maximum_terminal_power_W"):
                m[key] = deepcopy(old[key])
            for key in ("electrical", "dry_clmax", "dry_stall_speed_mps"):
                m["simplified_powered_lift"][key] = deepcopy(old["simplified_powered_lift"][key])
            for v in m["propulsion_research"]["components"]:
                if v["tag"].startswith("lift_prop_"):
                    v.update(rotor_design_thrust_N=s["each_N"], rotor_design_power_W=s["predicted_W"])
            for v in m["component_scaling"]["components"]:
                if v["tag"].startswith("lift_prop_") and s["revised"]:
                    v["applied_diameter_m"] = s["nacelle_m"]
            return raw

        def enrich(t, audit):
            s = t["hardware_probe"]
            old = refs[s["anchor"]]
            wet = old["worker_result"]["metrics"]["component_scaling"]["components"][-1]["effective_wetted_m2"]
            for ph, prev in zip(audit["phases"], old["hardware"]["phases"]):
                ph.update(deepcopy(prev))
                for v in ph["drives"]:
                    v.update(peak_W=20000. if t["task"] == "007" else 3000., peak_Nm=7.)
                if not ph["command"]:
                    ph["residual_CdA_m2"] = s["folded_m2"]
                ph["aero"] = dict(wing_ref_m2=t["point"]["continuous"]["wing_area"],
                                  aux_wetted_m2=wet*t["point"]["discrete"]["lift_count"],
                                  max_frontal_rel_error=0.)

        locks = NS(locked=lambda path: nullcontext())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "experiments.x57_five_method_paper.durable": locks}), \
                patch.object(check, "synthetic", synthetic), \
                patch.object(run.base, "evaluate", test_arch.Study.simulated_worker(enrich)):
            out = Path(tmp)/"hardware"
            out.mkdir()
            def launch():
                campaign = run.Campaign(out, self.plan, self.p, None, False)
                campaign.source_rows = refs
                campaign.run(64)
            launch()
            folder = out/"hardware-n12"
            data = (folder/"calls.jsonl.gz").read_bytes()
            with patch.object(run.base, "evaluate", evaluate), patch.object(
                    subprocess, "run", side_effect=AssertionError("Duplicate charge")):
                launch()
            self.assertEqual(data, (folder/"calls.jsonl.gz").read_bytes())
            report = run.base.read(folder/"report.json")
            self.assertEqual((report["new_calls"], report["reused_calls"], report["completed"]), (12, 4, 11))
            self.assertIn(7, report["load_exceeded"])
            self.assertNotIn(7, report["screened"])
            self.assertEqual(len(report["equal_thrust_pairs"]), 4)
            self.assertIsNone(report["equal_thrust_pairs"][-1]["stored_Wh"])
            for name, count in (("cells", 16), ("effects", 20), ("pairs", 8)):
                with (folder/(name+".csv")).open() as file:
                    self.assertEqual(len(list(csv.DictReader(file))), count)
            rows = list(map(json.loads, gzip.decompress(data).splitlines()))
            with self.assertRaises(ValueError):
                h.summarize(refs, rows[::-1])
            rows[0]["hardware"]["phases"][-1]["residual_CdA_m2"] = .1
            with self.assertRaises(ValueError):
                h.summarize(refs, rows)
