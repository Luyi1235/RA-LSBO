"""Offline P0.3 tests. No RCAIDE calls, optimizer or upload."""
from contextlib import nullcontext
from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.x57_case_b_formal import check
from experiments.x57_case_c_payload.prepare import FROZEN
from . import cost, domain, physics, run, test_arch


class Cost(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = run.Problem(FROZEN, "unused")
        cls.plan = run.plan_for(cls.p, "offline", "cost", 12)

    def test_matrix_and_scope(self):
        self.assertEqual(self.plan["expected_calls"], 12)
        self.assertFalse(self.plan["arms"])
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN, "unused", "A"), "offline", "cost", 12)
        with self.assertRaises(ValueError):
            cost.controls(self.plan, self.p, b"wrong archive")
        points = self.plan["rosters"]["0"]["points"]
        self.assertEqual(len(points), 12)
        for i, x in enumerate(points, 1):
            pick = dict(candidate=x)
            task = run.request_for(self.p, self.plan, 0, "shared", i, pick)
            self.assertNotIn("allocation_probe", task)
            self.assertEqual(task["cost_probe"]["anchor"], cost.ANCHORS[(i-1)//3])
            nominal = self.p.request(pick, "offline", 0, "shared", i)
            self.assertNotIn("cost_probe", nominal)
            def ledger(t):
                return domain.expected(FROZEN, t)[t["design"]][t["mode"]]
            a, b = ledger(nominal), ledger(task)
            if task["cost_probe"]["retain_mass"]:
                self.assertEqual(a, b)
            else:
                self.assertAlmostEqual(a["propulsion_delta_kg"]-b["propulsion_delta_kg"],
                                       sum(task["installed"]["lift"].values()))
                self.assertLess(b["wing_kg"], a["wing_kg"])
                self.assertEqual(b["payload_kg"], 41.)
                if i <= 6:
                    self.assertAlmostEqual(b["mission_kg"], 1280.4232901491046, places=6)

    def test_schedule_changes_only_stopped_drag(self):
        from problems.x57 import dep_groups
        NS = SimpleNamespace
        x = self.plan["rosters"]["0"]["points"][0]
        for i in (1, 2, 3):
            task = run.request_for(self.p, self.plan, 0, "shared", i, dict(candidate=x))
            props = [NS(tag=k) for k in ("left", "right", "lift_prop_0", "lift_prop_1",
                                         "lift_prop_2", "lift_prop_3")]
            net = NS(propulsors=props, busses={"bus": NS()})
            def segment(tag):
                return NS(tag=tag, flight_dynamics=NS(), process=NS(post_process={}),
                          assigned_control_variables=NS(throttle=NS()),
                          analyses=NS(energy=NS(vehicle=NS(networks={"e": net}))))
            mission = NS(segments={k: segment(k) for k in dep_groups.SEGMENTS},
                         process=NS(initialize=NS(energy=lambda m: None)))
            with patch.object(physics, "apply_controls") as hook:
                physics.schedule(NS(missions=NS(base_mission=mission)), task,
                                 {"propulsion_research": {}}, {})
                mission.process.initialize.energy(mission)
            jobs = [call.args for call in hook.call_args_list]
            self.assertEqual([j[4] for j in jobs[:2]], [.93, .94])
            self.assertTrue(all(j[5] == 0. for j in jobs[:2]))
            area = .005096919921184081 if i == 1 else 0.
            self.assertEqual(len(jobs), 11)
            for j in jobs[2:]:
                self.assertEqual(j[4], 0.)
                self.assertAlmostEqual(j[5], area)

    def test_interaction(self):
        # Base 100 + mass 10 + drag 20 + interaction 4
        self.assertEqual(cost.contrast([134,120,110,100]),
                         dict(full_minus_neither=34,mass_effect=12,drag_effect=22,interaction=4))
        self.assertTrue(all(v is None for v in cost.contrast([134,None,110,100]).values()))
        with self.assertRaises(ValueError):
            cost.contrast([134,float("nan"),110,100])

    def controls(self):
        try:
            data = cost.load(run.core.HOME)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("P0.2 result commit unavailable")
        return cost.controls(self.plan, self.p, data)

    def test_archived_controls(self):
        controls = self.controls()
        self.assertEqual(list(controls), [1,2,7,8])
        r = deepcopy(controls[2])
        cell = cost.measure(r, 2, 1, 1)
        self.assertAlmostEqual(cell["stopped_Wh"], 45145.41589171)
        self.assertAlmostEqual(cell["active_Wh"]+cell["stopped_Wh"], cell["terminal_Wh"])
        with self.assertRaises(ValueError):
            cost.measure(r, 2, 0, 1)
        with self.assertRaises(ValueError):
            cost.measure(r, 2, 1, 0)
        r["worker_result"]["metrics"]["terminal_energy_Wh"] += 1
        with self.assertRaises(ValueError):
            cost.measure(r, 2, 1, 1)

    def test_pipeline(self):
        controls = self.controls()
        evaluate = run.base.evaluate
        fake = check.synthetic
        def synthetic(task):
            return fake(task, stop=task["task"]=="012")
        locks = SimpleNamespace(locked=lambda path:nullcontext())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "experiments.x57_five_method_paper.durable": locks}), \
                patch.object(check, "synthetic", synthetic), \
                patch.object(run.base, "evaluate", test_arch.Study.simulated_worker()):
            out = Path(tmp)/"cost"
            out.mkdir()
            campaign = run.Campaign(out, self.plan, self.p, None, False)
            campaign.source_rows = controls
            campaign.run(64)
            folder = out/"cost-n12"
            before = (folder/"calls.jsonl.gz").read_bytes()
            with patch.object(run.base, "evaluate", evaluate), patch.object(
                    subprocess, "run", side_effect=AssertionError("Redispatched settled task")):
                resumed = run.Campaign(out, self.plan, self.p, None, False)
                resumed.source_rows = controls
                resumed.run(64)
                self.assertEqual(resumed.before, 12)
            self.assertEqual(before, (folder/"calls.jsonl.gz").read_bytes())
            report = run.base.read(folder/"report.json")
            self.assertEqual((report["new_calls"],report["reused_calls"],report["complete_blocks"]), (12,4,3))
            with (folder/"cells.csv").open() as f:
                cells = list(csv.DictReader(f))
            self.assertEqual(len(cells), 16)
            self.assertEqual(cells[-1]["stored_Wh"], "")
            self.assertGreater(float(cells[-1]["stop_lower_Wh"]), 47000)
            with gzip.open(folder/"calls.jsonl.gz") as stream:
                rows = list(map(json.loads, stream))
            self.assertTrue(all(r["score"] is None and r["diagnostic_only"] for r in rows))
            self.assertEqual(len({r["call_id"] for r in rows}), 12)
            self.assertEqual(len({r["candidate_id"] for r in rows}), 4)
            with self.assertRaises(ValueError):
                cost.summarize(controls, rows[::-1])
