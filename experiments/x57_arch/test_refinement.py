"""Replay historical missions and synthetic fine grids. No physical predictions."""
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
from . import domain, exposure, hardware, refinement as q, run, test_arch


class Refinement(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = run.Problem(FROZEN, "unused")
        cls.plan = run.plan_for(cls.p, "offline", "refinement", 12)
        base, dual, _, _ = q.replay(cls.p, run.core.HOME)
        cls.base = base
        original = list(map(json.loads, gzip.decompress(exposure.read(run.core.HOME, "calls.jsonl.gz")).splitlines()[:216]))
        cls.refs = {(r["atlas_probe"]["block"], r["atlas_probe"]["layout"]): r for r in original+dual}

    def task(self, i):
        x = self.plan["rosters"]["0"]["points"][i-1]
        return run.request_for(self.p, self.plan, 0, "shared", i, dict(candidate=x))

    def test_roster(self):
        self.assertEqual(self.plan["expected_calls"], 60)
        self.assertFalse(self.plan["arms"])
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN, "unused", "A"), "offline", "refinement", 12)
        for i in range(1, 61):
            t = self.task(i)
            s = t["atlas_probe"]
            self.assertEqual(s["variant"], "ref" if i <= 36 else "envelope")
            if s["layout"] != domain.DUAL:
                self.assertNotIn("hardware_probe", t)
                continue
            h = t["hardware_probe"]
            self.assertEqual(h["each_N"]*t["point"]["discrete"]["lift_count"], 630.)
            self.assertEqual(s["main_exposed_fraction"], .8)
            self.assertEqual(hardware.envelope_model(t["point"]), h)
            self.assertLessEqual(h["motor_each_kg"], hardware.SPEC["motor_kg"])
        self.assertLess(hardware.power_estimate(157.5, .69), hardware.power_estimate(157.5, .45))
        self.assertEqual(self.task(3)["hardware_probe"], self.refs[26, domain.DUAL]["hardware_probe"])
        bad = deepcopy(self.task(40))
        bad["hardware_probe"]["each_N"] *= 2
        with self.assertRaises(ValueError):
            q.install(bad, {})

    def test_grid_hook(self):
        from problems.x57 import simplified_powered_lift as lift
        settings = dict(spanwise_panels=48, chordwise_panels=5, reference_alpha_deg=8.)
        candidate = NS(analyses=None, results=None, vehicle_configurations=None, summary=NS())
        diag = dict(maximum_terminal_power_W=20., minimum_recorded_soc=.2)
        seen = diag["seen"] = []
        def native(c, ev, diag, config, report):
            diag["seen"].append((config["spanwise_panels"],config["chordwise_panels"]))
            speed = 31.5 if diag["seen"][-1] == (64, 7) else 31.
            c.summary.stall_speed, c.summary.cl_max_3d = speed, 2.
            report.update(applied=True, dry_clmax=1.9, dry_stall_speed_mps=33., speed_mps=31.4,
                          rpm_ratio=.7, delta_cl=.1, equivalent_stall_speed_mps=speed,
                          electrical=dict(within_reference_envelope=True, soc=.2,
                                          terminal_power_W=9., components=[]),
                          paired=dict(on=dict(wing_CL=1.1), off=dict(wing_CL=1.)))
        with patch.object(lift, "calculate", native):
            q.install(self.task(1), {})
            lift.calculate(candidate, None, diag, settings, {})
        self.assertEqual(seen, [(48,5),(40,5),(56,5),(64,5),(64,7)])
        self.assertEqual(candidate.summary.stall_speed, 31.)
        raw = diag["survey_common"]
        self.assertEqual(q.refined(raw, "common")[0], "grid_sensitive")
        raw["refined"][1]["common"]["terminal_W"] += 1.
        with self.assertRaises(ValueError):
            q.refined(raw, "common")

    def test_pipeline(self):
        fake, original = check.synthetic, run.base.evaluate
        def ref(t):
            s = t["atlas_probe"]
            return self.refs[s["block"], s["layout"]]
        def synthetic(t):
            if t["point"]["discrete"]["prop_layout"] == domain.DUAL and t["point"]["discrete"]["lift_count"] > 4:
                return fake(t, stop=True)
            raw = deepcopy(ref(t)["worker_result"])
            raw["constraints"].update(t["precheck"])
            key = "shadow_current" if "hardware_probe" in t else "survey_common"
            obs = raw["metrics"][key]
            nominal = next(v for v in obs["grids"] if v["grid"] == 48)
            obs["refined"] = [dict(deepcopy(nominal), grid=label) for label in ("64x5","64x7")]
            if t["task"] == "003":
                obs["refined"][1]["current"]["stall_mps"] = 31.5
            if t["task"] == "004":
                obs["refined"][0]["common"]["stall_mps"] = 31.
            return raw
        def enrich(t, audit):
            for ph, old in zip(audit["phases"], ref(t)["hardware"]["phases"]):
                if t["point"]["discrete"]["lift_count"] == 4:
                    ph.update(deepcopy(old))
                else:
                    for drive in ph["drives"]:
                        drive.update(peak_W=1000.,peak_Nm=2.)
                    ph["aero"] = deepcopy(old["aero"])
                if not ph["command"]:
                    ph["residual_CdA_m2"] = t["hardware_probe"]["folded_m2"]
        locks = NS(locked=lambda path: nullcontext())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "experiments.x57_five_method_paper.durable": locks}), redirect_stdout(io.StringIO()), \
                patch.object(check, "synthetic", synthetic), \
                patch.object(run.base, "evaluate", test_arch.Study.simulated_worker(enrich)):
            out = Path(tmp)/"refinement"
            out.mkdir()
            def launch():
                c = run.Campaign(out, self.plan, self.p, None, False)
                c.source_rows = self.base
                c.run(64)
            launch()
            folder = out/"refinement-n60"
            report = run.base.read(folder/"report.json")
            self.assertFalse(report["errors"] or report["replay_drift"])
            self.assertEqual(report["focus_retained"], list(q.ONLY[2:]))
            self.assertEqual(report["focus_dual_sensitive"], [26])
            self.assertEqual(report["focus_tip_sensitive"], [27])
            self.assertEqual(report["hardware_completed"], 8)
            for name, count in (("matrix", 60), ("matched", 12), ("refined", 128)):
                with (folder/(name+".csv")).open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), count)
            data = (folder/"calls.jsonl.gz").read_bytes()
            with patch.object(run.base, "evaluate", original), patch.object(
                    subprocess, "run", side_effect=AssertionError("Duplicate charge")):
                launch()
            self.assertEqual(data, (folder/"calls.jsonl.gz").read_bytes())
