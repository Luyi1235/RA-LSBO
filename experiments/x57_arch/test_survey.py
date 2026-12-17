"""Matched survey regression. Archived anchors and mock workers only."""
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
from . import domain, hardware, run, survey as s, test_arch


class Survey(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = run.Problem(FROZEN, "unused")
        cls.plan = run.plan_for(cls.p, "offline", "survey", 12)

    def sources(self):
        try:
            data = s.load(run.core.HOME)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("P0.6 archive unavailable")
        return s.controls(self.plan, self.p, data)

    def test_matrix(self):
        plan = self.plan
        self.assertEqual((plan["expected_calls"], plan["total_budget"]), (34, 36))
        self.assertFalse(plan["arms"])
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN, "unused", "A"), "offline", "survey", 12)
        with self.assertRaises(ValueError):
            s.controls(plan, self.p, b"wrong")
        ids = set()
        for i, x in enumerate(plan["rosters"]["0"]["points"], 1):
            t = run.request_for(self.p, plan, 0, "shared", i, dict(candidate=x))
            ids.add(t["candidate_id"])
            self.assertTrue(t["survey_probe"])
            self.assertEqual(t["payload_kg"], 41. if i <= 18 else 55.)
            nominal = domain.installed(t["point"], t["config"]["geometry"])
            self.assertEqual(hardware.check_task(t, nominal), t["installed"])
            if i % 3 == 0:
                self.assertTrue(t["current_probe"])
                self.assertEqual(t["hardware_probe"]["total_N"], 630.)
                t["hardware_probe"]["each_N"] = 105.
                with self.assertRaises(ValueError):
                    hardware.check_task(t, nominal)
            else:
                self.assertNotIn("hardware_probe", t)
                self.assertNotIn("current_probe", t)
        self.assertEqual(len(ids), 36)

    def test_controls(self):
        refs = self.sources()
        self.assertEqual(set(refs), {3, 9})
        self.assertTrue(set(refs).isdisjoint(s.FRESH))
        for i in refs:
            v, grids = s.measure(refs[i])
            self.assertEqual(len(grids), 9)
            self.assertEqual(v["official_usable"], i == 9)
            self.assertTrue(v["screened"])
            self.assertAlmostEqual(v["max_aux_load_fraction"], .86380756544)
        damaged = deepcopy(refs[3])
        damaged["hardware"]["phases"][0]["drives"][0]["peak_W"] = 50000.
        self.assertFalse(s.measure(damaged)[0]["screened"])

    def test_p06_ledger(self):
        from . import current
        if not self.sources():
            self.fail("Missing controls")
        rows = list(map(json.loads, gzip.decompress(s.load(run.core.HOME)).splitlines()))
        report, _ = current.summarize(rows)
        cells = [hardware.cell(r, t, *hardware.CELLS[i]) for i, (r, t) in enumerate(zip(rows, report["points"]))]
        self.assertEqual(sum(r["official_usable"] for r in cells), 6)
        self.assertEqual(sum(r["screen_kg_per_kWh"] is not None for r in cells), 11)
        self.assertLess(max(r["max_load_fraction"] for r in cells), .864)
        self.assertAlmostEqual(cells[5]["stored_Wh"]-cells[2]["stored_Wh"], 1019.80067868)
        self.assertAlmostEqual(cells[11]["stored_Wh"]-cells[8]["stored_Wh"], 1025.89649948)
        self.assertEqual(max((c for c in cells if c["screen_kg_per_kWh"] is not None),
                             key=lambda c: c["screen_kg_per_kWh"])["i"], 3)

    def test_negative_transfer(self):
        cells = [dict(block=j, layout=family,
                      stored_Wh=(j*j if family == domain.TIP else s.BLOCKS[j-1]["wing_area"]),
                      margin_mps=None) for j, family in s.SLOTS]
        metric = s.transfer(cells)[0][0]
        self.assertLess(metric["mae_reduction"], 0.)
        self.assertGreater(metric["worse_folds"], 0)

    def test_common_hook(self):
        from problems.x57 import simplified_powered_lift as lift
        vehicle = NS(vehicle_configurations=None, results=None, analyses=None, summary=NS())
        diag = dict(maximum_terminal_power_W=10., minimum_recorded_soc=.2)
        cfg = dict(spanwise_panels=48, chordwise_panels=5, reference_alpha_deg=8.)
        def native(candidate, evaluator, diag, settings, report):
            n = settings["spanwise_panels"]
            speed = 31.5 if n == 56 else 31.
            candidate.summary.stall_speed, candidate.summary.cl_max_3d = speed, 2.
            report.update(applied=True, dry_clmax=1.9, dry_stall_speed_mps=33., speed_mps=31.4,
                          rpm_ratio=.7, delta_cl=.1, equivalent_stall_speed_mps=speed,
                          electrical=dict(within_reference_envelope=True, soc=.2,
                                          terminal_power_W=9., components=[]),
                          paired=dict(on=dict(wing_CL=1.1), off=dict(wing_CL=1.)))
        with patch.object(lift, "calculate", native):
            s.install()
            lift.calculate(vehicle, None, diag, cfg, {})
        self.assertEqual(vehicle.summary.stall_speed, 31.)
        self.assertEqual(diag["survey_common"]["status"], "ok")
        grids = diag["survey_common"]["grids"]
        self.assertEqual(s.allocation.decision(grids, "common"), "grid_sensitive")
        self.assertAlmostEqual(s.margin(grids, "common"), -.1)

    def test_transfer(self):
        cells = [dict(block=j, layout=family, stored_Wh=100*j*j+50*s.LAYOUTS.index(family),
                      margin_mps=None) for j, family in s.SLOTS]
        stats, folds = s.transfer(cells)
        self.assertEqual(len(folds), 144)
        self.assertEqual(stats[0]["n"], 12)
        self.assertEqual(stats[0]["transfer_mae"], 0.)
        self.assertGreater(stats[0]["mae_reduction"], 0.)
        self.assertEqual(stats[1]["n"], 0)
        self.assertIsNone(stats[1]["transfer_mae"])
        for r in folds:
            train = [int(k) for k in r["train_blocks"].split("|") if k]
            self.assertNotIn(r["block"], train)
            self.assertTrue(all(s.BLOCKS[k-1]["payload_kg"] == r["payload_kg"] for k in train))
        cells[1]["stored_Wh"] += 500.
        _, changed = s.transfer(cells)
        for k in ("transferred", "baseline"):
            self.assertEqual(folds[0][k], changed[0][k])
        cells[1]["stored_Wh"] = None
        self.assertEqual(s.transfer(cells)[0][0]["n"], 11)

    def test_pipeline(self):
        refs = self.sources()
        base = refs[9]
        fake, evaluate = check.synthetic, run.base.evaluate
        def synthetic(t):
            raw = fake(t, stop=t["task"] in ("035", "036"))
            if not raw["solver_success"]:
                return raw
            m = raw["metrics"]
            speed = m["stall_speed_mps"]
            if "hardware_probe" in t:
                old = base["worker_result"]["metrics"]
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
                if t["task"] == "001":
                    m["survey_common"]["grids"][-1]["common"]["stall_mps"] = 31.5
            return raw
        def enrich(t, audit):
            for ph, prev in zip(audit["phases"], base["hardware"]["phases"]):
                ph.update(deepcopy(prev))
                ph["aero"]["wing_ref_m2"] = t["point"]["continuous"]["wing_area"]
        locks = NS(locked=lambda path: nullcontext())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "experiments.x57_five_method_paper.durable": locks}), \
                patch.object(check, "synthetic", synthetic), \
                patch.object(run.base, "evaluate", test_arch.Study.simulated_worker(enrich)):
            out = Path(tmp)/"survey"
            out.mkdir()
            def launch():
                campaign = run.Campaign(out, self.plan, self.p, None, False)
                campaign.source_rows = refs
                campaign.run(64)
            launch()
            folder = out/"survey-n36"
            data = (folder/"calls.jsonl.gz").read_bytes()
            with patch.object(run.base, "evaluate", evaluate), patch.object(
                    subprocess, "run", side_effect=AssertionError("Duplicate charge")):
                launch()
            self.assertEqual(data, (folder/"calls.jsonl.gz").read_bytes())
            report = run.base.read(folder/"report.json")
            self.assertEqual((report["new_calls"], report["reused_calls"], report["designs"]), (34, 2, 36))
            self.assertFalse(report["errors"])
            for name, count in (("matrix", 36), ("pairs", 36), ("families", 6),
                                ("transfer", 12), ("folds", 144)):
                with (folder/(name+".csv")).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), count)
            rows = list(map(json.loads, gzip.decompress(data).splitlines()))
            self.assertEqual([r["evaluation"] for r in rows], s.FRESH)
            first = s.measure(rows[0])[0]
            self.assertTrue(first["official_usable"])
            self.assertFalse(first["screened"])
            for r in rows[-2:]:
                point = s.measure(r)[0]
                self.assertIsNone(point["stored_Wh"])
                self.assertIsNone(point["margin_mps"])
                self.assertIsNone(point["screen_kg_per_kWh"])
                self.assertGreater(point["lower_Wh"], 47000.)
            with self.assertRaises(ValueError):
                s.summarize(self.plan, self.p, refs, rows[::-1])
