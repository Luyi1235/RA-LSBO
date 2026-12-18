"""P0.15 ledger tests. Use P0.14 telemetry as fixtures, never as predictions at new areas."""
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
from . import area_trade as a, domain, hardware, run, test_arch


class Area(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = run.Problem(FROZEN, "unused")
        cls.plan = run.plan_for(cls.p, "offline", "area", 12)
        cls.prior, cls.rows, cls.tables = a.replay(cls.p, run.core.HOME)
        with patch.object(a, "replay", return_value=(cls.prior, cls.rows, cls.tables)):
            cls.reused = a.controls(cls.plan, cls.p, run.core.HOME)

    def test_archive(self):
        stats = a.review(self.rows, self.tables)
        self.assertEqual(stats["paired_10"], 13)
        self.assertEqual([v["block"] for v in stats["changes"]], [20, 39, 28, 40])
        self.assertEqual({v["old"] for v in stats["changes"]}, {"grid_sensitive"})
        self.assertAlmostEqual(stats["mean_gap"]["stored_Wh"], 1040.65271, places=4)
        self.assertAlmostEqual(sum(stats["mean_segment_Wh"].values()), stats["mean_gap"]["terminal_Wh"])
        self.assertAlmostEqual(stats["median_gap_pct"], 2.084334, places=5)

    def test_panel(self):
        self.assertFalse(self.plan["arms"])
        self.assertEqual(len(self.reused), 12)
        self.assertEqual(len(self.plan["slots"]), 132)
        self.assertEqual(json.loads(json.dumps(self.plan["variables"])), self.prior["variables"])
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN, "unused", "A"), "offline", "area", 12)
        for i, s in enumerate(self.plan["slots"], 1):
            x = self.plan["rosters"]["0"]["points"][i-1]
            task = run.request_for(self.p, self.plan, 0, "shared", i, dict(candidate=x))
            self.assertEqual(task["payload_kg"], 61.5)
            self.assertEqual(x["continuous"]["wing_area"], self.plan["blocks"][s["block"]-1]["wing"]["wing_area"])
            if s["layout"] == domain.DUAL:
                self.assertEqual(task["hardware_probe"], hardware.envelope_model(x))
                self.assertEqual(task["hardware_probe"]["total_N"], 630.)
                self.assertEqual(s["main_exposed_fraction"], .8)
            with patch.object(a.liftmap, "install") as install:
                a.install(task, {})
                install.assert_called_once()

    def test_equal_budget(self):
        records = [dict(v, kg_per_kWh=1. if v["layout"] == domain.TIP else 2.,
                        pass_8=False, pass_10=True, pass_12=True, joint=True)
                   for v in self.plan["slots"]+self.plan["reuse"]]
        results = a.compare(records)
        self.assertEqual(sum(v["winner"] is True for v in results), 24)
        records[0]["joint"] = None
        results = a.compare(records)
        self.assertFalse(any(v["winner"] for v in results if v["anchor"] == 22 and v["rule"] == "joint"))
        with self.assertRaises(ValueError):
            a.compare(records[:-1])

    def test_pipeline(self):
        fake, original = check.synthetic, run.base.evaluate
        def ref(t):
            s = t["atlas_probe"]
            if s["profile"] in ("compact4", "compact8"):
                return self.rows[36 if s["profile"] == "compact4" else 41]
            return next(r for r in self.rows if r["atlas_probe"]["block"] == s["anchor"]
                        and r["atlas_probe"]["layout"] == s["layout"])
        def synthetic(t):
            if t["task"] in ("009", "115"):
                return fake(t, stop=True)
            raw = deepcopy(ref(t)["worker_result"])
            raw["constraints"].update(t["precheck"])
            return raw
        def enrich(t, audit):
            for ph, old in zip(audit["phases"], ref(t)["hardware"]["phases"]):
                ph.update(deepcopy(old))
                ph["aero"]["wing_ref_m2"] = t["point"]["continuous"]["wing_area"]
        locks = NS(locked=lambda path: nullcontext())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "experiments.x57_five_method_paper.durable": locks}), redirect_stdout(io.StringIO()), \
                patch.object(check, "synthetic", synthetic), \
                patch.object(run.base, "evaluate", test_arch.Study.simulated_worker(enrich)):
            out = Path(tmp)/"area"
            out.mkdir()
            def launch():
                c = run.Campaign(out, self.plan, self.p, None, False)
                c.source_rows = self.reused
                c.run(64)
            launch()
            folder = out/"area-n132"
            report = run.base.read(folder/"report.json")
            self.assertFalse(report["errors"])
            self.assertEqual(report["energy_stops"], 2)
            self.assertEqual(report["new_calls"], 132)
            for name, count in (("matrix", 132), ("area", 144), ("best", 48)):
                with (folder/(name+".csv")).open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), count)
            data = (folder/"calls.jsonl.gz").read_bytes()
            self.assertEqual(len(gzip.decompress(data).splitlines()), 132)
            with patch.object(run.base, "evaluate", original), patch.object(
                    subprocess, "run", side_effect=AssertionError("Duplicate charge")):
                launch()
            self.assertEqual(data, (folder/"calls.jsonl.gz").read_bytes())
