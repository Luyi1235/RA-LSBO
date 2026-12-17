"""No mission runs. Synthetic inverse, matrix, accounting and censoring tests."""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import sys
import gzip
import json
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from . import allocation, cost, current, run
from .test_arch import Study as _Fixture
from experiments.x57_case_c_payload.prepare import FROZEN

simulate = _Fixture.simulated_worker
del _Fixture


class Current(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = run.Problem(FROZEN, "unused", "B")
        cls.plan = run.plan_for(cls.p, "offline", "current", 12)
        cls.design = {k: dict(motor_design_current_A=10.) for k in ("main", "lift_prop_0")}

    def test_geometry(self):
        pts = self.plan["rosters"]["0"]["points"]
        old = allocation.matrix(self.p, run.probes(self.p)[5])
        self.assertEqual(self.plan["expected_calls"], 12)
        self.assertEqual(self.plan["direction"], "diagnostic")
        self.assertEqual(len(pts), 12)
        for i, x in enumerate(pts, 1):
            self.assertNotIn(x, old)
            task = run.request_for(self.p, self.plan, 0, "shared", i, dict(candidate=x))
            self.assertTrue(task["current_probe"])
            self.assertFalse({"nacelle_probe", "cost_probe", "allocation_probe"}.intersection(task))
            self.assertLessEqual(max(task["precheck"].values()), 0.)
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN, "unused", "A"), "offline", "current", 12)

    def pair(self, main, aux):
        components = [dict(tag=k, motor_current_A=10*r*r, shaft_W=100*r**3)
                      for k, r in zip(self.design, (main, aux))]
        power = sum(c["shaft_W"] for c in components)
        return dict(electrical=dict(terminal_power_W=power, within_reference_envelope=power <= 110.,
                                    soc=.19, components=components, required_max_throttle=.9))

    def test_inverse(self):
        point, info = current.solve(self.pair, self.design, .65, .8, 85., .19)
        self.assertEqual(info["status"], "ok")
        self.assertLessEqual(point["electrical"]["terminal_power_W"], 85.)
        self.assertLessEqual(info["achieved"], .65)
        self.assertLessEqual(.65-info["achieved"], current.TOL)
        self.assertLess(info["unused_W"], .2)
        self.assertFalse(info["probes"][0]["electrical"]["within_reference_envelope"])
        self.assertTrue(point["electrical"]["within_reference_envelope"])

    def test_unavailable(self):
        for target, cap, status in ((1.2, 85., "unbracketed"), (.8, 20., "no_main_point")):
            point, info = current.solve(self.pair, self.design, target, .8, cap, .19)
            self.assertIsNone(point)
            self.assertEqual(info["status"], status)
        with self.assertRaises(ValueError):
            current.solve(self.pair, self.design, .65, .8, 85., .20)

    def test_archived_controls(self):
        # Use only P0.2 reference modes. Never infer a third VLM response from archived data.
        try:
            data = cost.load(Path("D:/RA-LSBO"))
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("P0.2 archive unavailable")
        seen = 0
        for row in map(json.loads, gzip.decompress(data).splitlines()):
            expected = current.audit.inspect(row)
            if not expected["observed"]:
                continue
            result = deepcopy(row["worker_result"]["metrics"]["shadow_allocation"])
            for g in result["grids"]:
                g["current"] = dict(available=False)
            result.update(grouped_status="ok", status="unbracketed",
                          control=dict(target=expected["der_mean_aux_I_ratio"]))
            ratios = current.verify_control(row, result)
            self.assertEqual(ratios["grouped"][1], expected["grouped_aux_I_ratio"])
            self.assertNotIn("current", ratios)
            result["control"]["target"] += .001
            with self.assertRaises(ValueError):
                current.verify_control(row, result)
            seen += 1
        self.assertEqual(seen, 7)

    def test_summary(self):
        def grid(v):
            return dict(available=True, stall_mps=v, cl_off=1., cl_on=1.1, delta_cl=.1)
        grids = [dict(grid=n, common=grid(31.6), grouped=grid(31.5), current=grid(31.3))
                 for n in allocation.GRIDS]
        m = dict(shadow_current=dict(grids=grids, status="ok", control=dict(target=.85, status="ok")))
        r = dict(evaluation=1, candidate=self.plan["rosters"]["0"]["points"][0],
                 current_probe=True, diagnostic_only=True, score=None, kg_per_kWh=.87,
                 worker_result=dict(metrics=m), feedback=dict(optimization_loss=None, completion=True,
                 usable=False, objective_Wh=47000., outcome="completed_constraint_violation",
                 constraints=dict(stall_speed=.2, soc=-.01)))
        rows = [deepcopy(r) for _ in range(4)]
        rows[1]["feedback"]["constraints"]["soc"] = .01
        rows[2]["worker_result"]["metrics"]["shadow_current"]["grids"][1]["current"]["stall_mps"] = 31.5
        rows[3]["feedback"]["stall_quarantine"] = True
        with patch.object(current, "verify_control", return_value={}):
            report, files = current.summarize(rows)
        self.assertEqual(report["current_only_vs_common"], 1)
        self.assertEqual(report["official_usable"], 0)
        self.assertEqual(report["decisions"]["current"], {"pass": 3, "grid_sensitive": 1})
        self.assertEqual(len(files["power_split.csv"]), 36)

    def test_pipeline(self):
        from experiments.x57_case_b_formal import check
        fake = check.synthetic

        def fixture(task):
            raw = fake(task, stop=task["task"] == "012")
            if raw["solver_success"]:
                raw["metrics"]["shadow_current"] = dict(status="no_official_powered_point", grids=[])
            return raw

        locks = NS(locked=lambda path: nullcontext())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"experiments.x57_five_method_paper.durable": locks}), \
                patch.object(check, "synthetic", fixture), patch.object(run.base, "evaluate", simulate()):
            out = Path(tmp)/"current"
            out.mkdir()
            for _ in range(2):
                run.Campaign(out, self.plan, self.p, None, False).run(64)
            r = run.base.read(out/"current-n12"/"report.json")
            self.assertEqual(r["new_calls"], 12)
            self.assertEqual(r["statuses"], dict(no_official_powered_point=11, mission_incomplete=1))
            self.assertEqual(r["points"][-1]["current"], "unobserved")
            self.assertGreater(r["points"][-1]["lower_Wh"], 47000)
            self.assertIsNone(r["points"][-1]["stored_Wh"])
