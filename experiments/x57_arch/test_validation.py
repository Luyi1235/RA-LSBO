"""Offline P0.8 checks. Historical data and synthetic workers, no RCAIDE dispatch."""
from contextlib import nullcontext
from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from experiments.x57_case_b_formal import check
from experiments.x57_case_c_payload.prepare import FROZEN
from . import domain, run, survey, test_arch, validation as v


class Validation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = run.Problem(FROZEN, "unused")
        cls.plan = run.plan_for(cls.p, "offline", "validation", 12)
        cls.old = run.plan_for(cls.p, v.CODE, "survey", 12)

    def history(self):
        try:
            data06, data07 = survey.load(run.core.HOME), v.load(run.core.HOME)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("P0.6 or P0.7 data unavailable")
        plan = deepcopy(self.plan)
        v.attach(plan, self.p, self.old, data06, data07)
        return plan

    def test_design(self):
        self.assertEqual(self.plan["expected_calls"], 48)
        self.assertFalse(self.plan["arms"])
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN, "unused", "A"), "offline", "validation", 12)
        with self.assertRaises(ValueError):
            v.check_lock(self.plan)
        with self.assertRaises(ValueError):
            v.attach(self.plan, self.p, self.old, b"", b"bad archive")
        tasks = [run.request_for(self.p, self.plan, 0, "shared", i, dict(candidate=x))
                 for i, x in enumerate(self.plan["rosters"]["0"]["points"], 1)]
        self.assertEqual(len({t["candidate_id"] for t in tasks}), 36)
        self.assertEqual(len({t["key"] for t in tasks}), 48)
        for t in tasks[2:36:3]:
            self.assertTrue(t["current_probe"])
            self.assertEqual(t["hardware_probe"]["total_N"], 630.)
        for dep, full in zip(tasks[1:36:3], tasks[36:]):
            self.assertEqual(dep["point"], full["point"])
            self.assertEqual(dep["installed"], full["installed"])
            self.assertEqual(full["config"]["component_scaling"][v.EXPOSURE], 1.)
            full["config"]["component_scaling"][v.EXPOSURE] = .8
            self.assertEqual(dep["config"], full["config"])
        self.assertEqual(self.p.config["component_scaling"][v.EXPOSURE], .8)

    def test_native_exposure(self):
        from problems.x57 import component_scaling
        areas = []
        for i in (2, 37):
            x = self.plan["rosters"]["0"]["points"][i-1]
            t = run.request_for(self.p, self.plan, 0, "shared", i, dict(candidate=x))
            def prop(j):
                nacelle = NS(diameter=1., segments=[NS(width=.35, height=.35)], areas=NS(wetted=1.25))
                return NS(tag=str(j), nacelle=nacelle, motor=NS(no_load_current_A=1., no_load_current=1.,
                                                              design_current=200.))
            network = NS(propulsors=[prop(j) for j in range(6)])
            evaluator = NS(rebuild_propulsors=lambda *args: None, _network=lambda config: network)
            cfg = t["config"]["component_scaling"]
            diag = dict(component_scaling=dict(settings=cfg))
            component_scaling.install_geometry(evaluator, diag, cfg)
            evaluator.rebuild_propulsors(None, None, x["discrete"], x["continuous"])
            row = dict(worker_result=dict(metrics=diag), feedback=dict(completion=True))
            areas.append(v.wetted(t, row))
            self.assertAlmostEqual(areas[-1], sum(p.nacelle.areas.wetted for p in network.propulsors))
        self.assertEqual(areas, [6., 7.5])

    def test_lock(self):
        plan = self.history()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"plan.json"
            run.core.pin(path, plan)
            run.core.pin(path, self.history())
            self.assertEqual(run.base.read(path)["frozen_sha256"], plan["frozen_sha256"])
        gate = plan["frozen"]["gate"]
        tip, dep, dual = domain.LAYOUTS
        self.assertEqual([r["selected"] for r in gate], [dual, tip, dep, dep, tip, dep])
        self.assertAlmostEqual(gate[-2]["best_transfer_mae"], 33.146220793)
        self.assertAlmostEqual(gate[-1]["best_transfer_mae"], .116365245)
        plan["frozen"]["predictors"][0]["offset"] += 1.
        with self.assertRaises(ValueError):
            v.check_lock(plan)

    def test_holdout(self):
        frozen = self.history()["frozen"]
        cells = [dict(block=b, layout=f, variant="nominal", stored_Wh=45000.+b,
                      margin_mps=1.) for b, f in v.PRIMARY]
        def score():
            trials, scores, summary, points = v.evaluate(frozen, cells)
            self.assertEqual([len(x) for x in (trials, scores, summary, points)], [144, 12, 6, 72])
            return summary, [r for r in points if r["block"] == 1 and r["target"] == domain.DUAL]
        _, before = score()
        cells[2].update(stored_Wh=49000., margin_mps=-.1)
        summary, after = score()
        self.assertEqual([r["predicted"] for r in before], [r["predicted"] for r in after])
        self.assertEqual(summary[-1]["gate_false_pass"], 1)
        cells[0]["stored_Wh"] = None
        cells[2]["margin_mps"] = None
        summary, pts = score()
        self.assertEqual(summary[-2]["fallback"], 1)
        self.assertEqual(pts[0]["predicted"], pts[0]["baseline"])
        self.assertEqual(summary[-1]["omitted"], 1)
        self.assertIsNone(pts[1]["gate_error"])
        cells[-1]["variant"] = "dep_full"
        with self.assertRaises(ValueError):
            score()

    def test_pipeline(self):
        plan = self.history()
        ref = survey.controls(self.old, self.p, survey.load(run.core.HOME))[9]
        fake, evaluate = check.synthetic, run.base.evaluate
        def synthetic(t):
            raw = fake(t, stop=t["task"] == "048")
            if not raw["solver_success"]:
                return raw
            m = raw["metrics"]
            speed = m["stall_speed_mps"]
            if "hardware_probe" in t:
                old = ref["worker_result"]["metrics"]
                for k in ("shadow_current", "propulsion_research", "component_scaling",
                          "minimum_recorded_soc", "maximum_terminal_power_W"):
                    m[k] = deepcopy(old[k])
                for k in ("dry_clmax", "dry_stall_speed_mps", "electrical"):
                    m["simplified_powered_lift"][k] = deepcopy(old["simplified_powered_lift"][k])
                for g in m["shadow_current"]["grids"]:
                    g["common"]["stall_mps"] = speed
            else:
                pt = dict(available=True, cl_off=1., cl_on=1.1, delta_cl=.1, stall_mps=speed,
                          main_fraction=.5, terminal_W=10.)
                m["survey_common"] = dict(status="ok", grids=[
                    dict(grid=n, common=deepcopy(pt)) for n in (48, 40, 56)])
                cfg = t["config"]["component_scaling"]
                f = cfg[v.EXPOSURE]
                m["component_scaling"] = dict(settings=cfg, components=[
                    dict(tag=str(j), full_loft_wetted_m2=1., effective_wetted_m2=f, exposed_fraction=f)
                    for j in range(6)])
            return raw
        def enrich(t, audit):
            for ph, prev in zip(audit["phases"], ref["hardware"]["phases"]):
                ph.update(deepcopy(prev))
                ph["aero"]["wing_ref_m2"] = t["point"]["continuous"]["wing_area"]
        locks = NS(locked=lambda path: nullcontext())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "experiments.x57_five_method_paper.durable": locks}),                 patch.object(check, "synthetic", synthetic),                 patch.object(run.base, "evaluate", test_arch.Study.simulated_worker(enrich)):
            out = Path(tmp)/"validation"
            out.mkdir()
            def launch():
                run.Campaign(out, plan, self.p, None, False).run(64)
            launch()
            folder = out/"validation-n48"
            data = (folder/"calls.jsonl.gz").read_bytes()
            with patch.object(run.base, "evaluate", evaluate), patch.object(
                    subprocess, "run", side_effect=AssertionError("Duplicate charge")):
                launch()
            self.assertEqual(data, (folder/"calls.jsonl.gz").read_bytes())
            report = run.base.read(folder/"report.json")
            self.assertEqual((report["new_calls"], report["designs"], report["exposure_complete"]), (48, 36, 11))
            self.assertFalse(report["errors"])
            self.assertEqual(sum(x["n"] for x in report["families"]), 36)
            for name, count in (("matrix", 48), ("pairs", 36), ("families", 6), ("gate", 6),
                                ("predictions", 144), ("decisions", 72), ("transfer", 12), ("exposure", 12)):
                with (folder/(name+".csv")).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), count)
            rows = list(map(json.loads, gzip.decompress(data).splitlines()))
            self.assertTrue(all(r["score"] is None and r["feedback"]["optimization_loss"] is None for r in rows))
            rows[36]["worker_result"]["metrics"]["component_scaling"]["components"][0]["exposed_fraction"] = .8
            with self.assertRaisesRegex(ValueError, "installation"):
                v.summarize(plan, self.p, rows)
