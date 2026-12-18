"""P0.10–P0.12 offline checks. Synthetic changes to archived receipts are not energy predictions."""
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
import csv
import gzip
import io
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
from . import domain, exposure as e, hardware, run, test_arch


class Exposure(TestCase):
    stage = "exposure"
    main = 1.
    calls, complete, passes = 48, 45, 7
    period = "P0.10"

    @classmethod
    def setUpClass(cls):
        cls.p = run.Problem(FROZEN, "unused")
        cls.plan = run.plan_for(cls.p, "offline", cls.stage, 12)
        cls.controls = e.controls(cls.plan, cls.p, run.core.HOME)

    def task(self, i):
        x = self.plan["rosters"]["0"]["points"][i-1]
        return run.request_for(self.p, self.plan, 0, "shared", i, dict(candidate=x))

    def test_contract(self):
        self.assertEqual(self.plan["expected_calls"], self.calls)
        self.assertFalse(self.plan["arms"])
        self.assertEqual(len(self.controls[0]), self.calls*3)
        selected = None if self.stage == "breadth" else self.plan["chosen"]
        self.assertEqual(e.scores(self.controls[0], selected)[0]["screened"], self.passes)
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN, "unused", "A"), "offline", self.stage, 12)
        for i, ref in enumerate(self.controls[1], 1):
            t = self.task(i)
            self.assertEqual(t["atlas_probe"]["p09_i"], ref["evaluation"])
            self.assertEqual(t["point"], ref["candidate"])
            self.assertEqual(t["hardware_probe"], ref["hardware_probe"])
            self.assertEqual(t["config"]["component_scaling"]["leading_edge_exposed_fraction"], .8)
            self.assertEqual(t["atlas_probe"]["aux_exposed_fraction"], .8)
            self.assertEqual(t["atlas_probe"].get("main_exposed_fraction", 1.), self.main)
            self.assertEqual(self.plan["exposure"]["main_exposed_fraction"], self.main)
            self.assertEqual(t["installed"], hardware.check_task(t, domain.installed(t["point"], t["config"]["geometry"])))
            self.assertNotIn("cost_probe", t)
            self.assertNotIn("nacelle_probe", t)

    def test_native_geometry(self):
        from problems.x57 import component_scaling as cs
        t = self.task(1)
        old = self.controls[1][0]["worker_result"]["metrics"]["component_scaling"]["components"]
        props = []
        for v in old:
            d = v["applied_diameter_m"]
            nac = NS(tag=v["tag"], diameter=d, segments=[NS(width=d, height=d)],
                     areas=NS(wetted=v["full_loft_wetted_m2"]))
            props.append(NS(tag=v["tag"], nacelle=nac, motor=NS(no_load_current=1., design_current=200.)))
        evaluator = NS(_network=lambda config: NS(propulsors=props), rebuild_propulsors=lambda *args: None)
        diag = {"component_scaling": {}, "propulsion_research":
                self.controls[1][0]["worker_result"]["metrics"]["propulsion_research"]}
        with patch.object(cs, "install_geometry", cs.install_geometry):
            e.install(t)
            cs.install_geometry(evaluator, diag, t["config"]["component_scaling"])
            evaluator.rebuild_propulsors(None, None, t["candidate"]["discrete"], t["candidate"]["continuous"])
            self.assertEqual([r["exposed_fraction"] for r in diag["component_scaling"]["components"]],
                             [self.main]*2 + [.8]*4)
            for v, p in zip(old, props):
                expected = v["full_loft_wetted_m2"]*(.8 if p.tag.startswith("lift_prop_") else self.main)
                self.assertAlmostEqual(expected, p.nacelle.areas.wetted)
            with self.assertRaises(ValueError):
                evaluator.rebuild_propulsors(None, None, t["candidate"]["discrete"], t["candidate"]["continuous"])
        bad = deepcopy(t)
        bad["atlas_probe"]["aux_exposed_fraction"] = .64
        with self.assertRaises(ValueError):
            e.install(bad)

    def test_pipeline(self):
        _, refs = self.controls
        areas = {r["atlas_probe"]["variant"]: e.main_area(r) for r in refs if r["feedback"]["completion"]}
        original = run.base.evaluate
        def synthetic(t):
            raw = deepcopy(refs[int(t["task"])-1]["worker_result"])
            for item in raw["metrics"].get("component_scaling", {}).get("components", []):
                if self.main == .8 or item["tag"].startswith("lift_prop_"):
                    item.update(exposed_fraction=.8, nominal_exposed_fraction=1.,
                                effective_wetted_m2=.8*item["full_loft_wetted_m2"])
            return raw
        def enrich(t, audit):
            audit["phases"] = deepcopy(refs[int(t["task"])-1]["hardware"]["phases"])
            for phase in audit["phases"]:
                phase["aero"]["aux_wetted_m2"] *= .8
                if self.main == .8:
                    phase["aero"]["main_wetted_m2"] = .8*areas[t["atlas_probe"]["variant"]]
        locks = NS(locked=lambda path: nullcontext())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "experiments.x57_five_method_paper.durable": locks}), redirect_stdout(io.StringIO()), \
                patch.object(check, "synthetic", synthetic), \
                patch.object(run.base, "evaluate", test_arch.Study.simulated_worker(enrich)):
            out = Path(tmp)/self.stage
            out.mkdir()
            def launch():
                campaign = run.Campaign(out, self.plan, self.p, None, False)
                campaign.source_rows = self.controls
                campaign.run(64)
            launch()
            folder = out/(self.stage+"-n"+str(self.calls))
            data = (folder/"calls.jsonl.gz").read_bytes()
            with patch.object(run.base, "evaluate", original), patch.object(
                    subprocess, "run", side_effect=AssertionError("Duplicate charge")):
                launch()
            self.assertEqual(data, (folder/"calls.jsonl.gz").read_bytes())
            report = run.base.read(folder/"report.json")
            self.assertEqual(report["dual_before"], report["dual_after"])
            self.assertEqual((report["new_calls"], report["complete_pairs"], report["mean_delta_Wh"]), (self.calls, self.complete, 0.))
            self.assertFalse(report["errors"])
            if self.main == .8:
                self.assertEqual(report["reused_controls"], self.calls*2)
                with (folder/"competition.csv").open() as f:
                    self.assertEqual({v["period"] for v in csv.DictReader(f)}, {"P0.9", self.period})
            if self.stage == "breadth":
                self.assertEqual(report["coverage_before"], report["coverage_after"])
                self.assertEqual(report["coverage_after"]["screened"]["dual_without_tip"], [26,27,38,42,48,66])
                self.assertFalse(report["coverage_after"]["official_usable"]["dual_without_tip"])
            extra = ("coverage", 432) if self.stage == "breadth" else ("holdout", 288)
            for name, n in (("matrix", self.calls), ("pairs", self.calls), extra,
                            ("competition", 432 if self.stage == "breadth" else 96)):
                with (folder/(name+".csv")).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), n)
            rows = list(map(json.loads, gzip.decompress(data).splitlines()))
            self.assertTrue(all(r["score"] is None and r["feedback"]["optimization_loss"] is None for r in rows))
            for index in (0, next(j for j, v in enumerate(refs) if not v["feedback"]["completion"])):
                row = deepcopy(rows[index])
                row["hardware"]["phases"][0]["aero"]["aux_wetted_m2"] /= .8
                with self.assertRaises(ValueError):
                    e.audit(refs[index], row, reference_main=areas[refs[index]["atlas_probe"]["variant"]])
                if self.main == .8:
                    row = deepcopy(rows[index])
                    row["hardware"]["phases"][0]["aero"]["main_wetted_m2"] /= .8
                    with self.assertRaises(ValueError):
                        e.audit(refs[index], row, reference_main=areas[refs[index]["atlas_probe"]["variant"]])
            bad = deepcopy(rows[0])
            bad["worker_result"]["metrics"]["component_scaling"]["components"][0]["exposed_fraction"] = 1. if self.main == .8 else .8
            with self.assertRaises(ValueError):
                e.audit(refs[0], bad)


class Combined(Exposure):
    stage = "combined"
    period = "P0.11"
    main = .8

    def test_guard(self):
        self.assertEqual(self.plan["exposure"]["wingtip_fraction"], 1.)
        self.assertEqual(self.plan["exposure"]["leading_edge_fraction"], .8)
        for key, value in (("layout", domain.TIP), ("main_exposed_fraction", 1.)):
            t = deepcopy(self.task(1))
            t["atlas_probe"][key] = value
            with self.assertRaises(ValueError):
                e.install(t)

    def test_trim_geometry(self):
        from . import nacelle
        class Parasites(dict):
            total = .03
        para = Parasites()
        props = []
        for i, v in enumerate(self.controls[1][0]["worker_result"]["metrics"]["component_scaling"]["components"]):
            d = v["applied_diameter_m"]
            tag = f"research_nacelle_{i}"
            para[tag] = NS(total=.001, reference_area=3.141592653589793*d*d/4)
            nac = NS(tag=tag, diameter=d, has_pylon=False, areas=NS(wetted=.8*v["full_loft_wetted_m2"]))
            props.append(NS(tag=v["tag"], nacelle=nac))
        vehicle = NS(reference_area=14., wings=NS(main_wing=NS(areas=NS(reference=10.))),
                     networks=[NS(propulsors=props)])
        drag = NS(parasite=para, miscellaneous=NS(total=.002), induced=NS(total=.01), total=.042)
        seg = NS(analyses=NS(aerodynamics=NS(vehicle=vehicle)),
                 state=NS(conditions=NS(aerodynamics=NS(coefficients=NS(drag=drag)))))
        t = self.task(1)
        obs = nacelle.observe(seg, t)
        self.assertAlmostEqual(obs["main_wetted_m2"], .8*e.main_area(self.controls[1][0]))
        self.assertAlmostEqual(obs["aux_wetted_m2"], sum(p.nacelle.areas.wetted for p in props[2:]))
        props.pop(0)
        with self.assertRaises(ValueError):
            nacelle.observe(seg, t)


class Breadth(Combined):
    stage = "breadth"
    period = "P0.12"
    calls, complete, passes = 72, 52, 29

    def test_nominal(self):
        for i, s in enumerate(self.plan["slots"], 1):
            self.assertEqual((s["block"], s["p09_i"], s["variant"]), (i, 3*i, "ref"))
        for key, value in (("variant", "light"), ("p09_i", 6), ("nominal_panel", False)):
            task = deepcopy(self.task(1))
            task["atlas_probe"][key] = value
            with self.assertRaises(ValueError):
                e.install(task)

    def test_comparison(self):
        from . import breadth
        cells = deepcopy(self.controls[0])
        t, _, u = cells[:3]
        self.assertTrue(t["screened"] and u["screened"])
        u["kg_per_kWh"] = t["kg_per_kWh"]*1.02
        summary, details = breadth.compare(cells)
        self.assertEqual(summary["screened"]["dual_beats_tip"], 1)
        self.assertAlmostEqual(details[0]["dual_vs_tip_pct"], 2.)
        u["screened"] = False
        summary, details = breadth.compare(cells)
        self.assertIn(1, summary["screened"]["tip_without_dual"])
        self.assertIsNone(details[144]["dual_vs_tip_pct"])
        with self.assertRaises(ValueError):
            breadth.compare(cells[:-1])
