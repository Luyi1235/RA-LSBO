"""Archived mission replay and synthetic angle sweeps only."""
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
import csv
import gzip
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments.x57_case_b_formal import check
from experiments.x57_case_c_payload.prepare import FROZEN
from . import allocation, domain, exposure, liftmap as a, refinement as q, run, test_arch


class LiftMap(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = run.Problem(FROZEN, "unused")
        cls.plan = run.plan_for(cls.p, "offline", "liftmap", 12)
        cls.base, dual, _, _ = q.replay(cls.p, run.core.HOME)
        original = list(map(json.loads, gzip.decompress(exposure.read(run.core.HOME, "calls.jsonl.gz")).splitlines()[:216]))
        cls.refs = {(r["atlas_probe"]["block"], r["atlas_probe"]["layout"]): r for r in original+dual}

    def task(self, i):
        x = self.plan["rosters"]["0"]["points"][i-1]
        return run.request_for(self.p, self.plan, 0, "shared", i, dict(candidate=x))

    def test_contract(self):
        a.check_plan(self.plan)
        prev = run.plan_for(self.p, "offline", "refinement", 12)
        self.assertEqual(prev["variables"], self.plan["variables"])
        self.assertEqual(prev["rosters"]["0"]["points"], self.plan["rosters"]["0"]["points"][:60])
        self.assertEqual(self.plan["expected_calls"], 72)
        self.assertEqual(len({v["physical_id"] for v in self.plan["slots"]}), 72)
        bad = deepcopy(self.plan)
        bad["slots"][61]["block"] = 22
        with self.assertRaises(ValueError):
            a.check_plan(bad)
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN, "unused", "A"), "offline", "liftmap", 12)

    @staticmethod
    def sample(m, dual):
        raw = m["shadow_current" if dual else "survey_common"]
        nominal = next(v for v in raw["grids"] if v["grid"] == 48)
        raw["refined"] = [dict(deepcopy(nominal), grid=label) for label in ("64x5", "64x7")]
        s = m["simplified_powered_lift"]
        samples = []
        for mode in (("common", "current") if dual else ("common",)):
            e = s["electrical"] if mode == "common" else raw["control"]["electrical"]
            for alpha in a.ANGLES:
                grids = deepcopy(a.references(raw, mode))
                if alpha > 8:
                    for v in grids.values():
                        v["delta_cl"] += (alpha-8)*.01
                        v.update(cl_on=v["cl_off"]+v["delta_cl"],
                                 stall_mps=s["dry_stall_speed_mps"]*math.sqrt(
                                     s["dry_clmax"]/(s["dry_clmax"]+v["delta_cl"])))
                samples.append(dict(mode=mode, alpha_deg=alpha, scale=1., available=True, grids=grids,
                                    main_fraction=nominal[mode]["main_fraction"], forces=None,
                                    aux_fraction=nominal[mode]["aux_fraction"], electrical=deepcopy(e),
                                    cap_W=e["terminal_power_W"]))
        m["angle_transfer"] = dict(samples=samples, status="ok")

    def test_sensitivity(self):
        r = deepcopy(self.refs[40, domain.DUAL])
        m = r["worker_result"]["metrics"]
        self.sample(m, True)
        cell = self.base[40, domain.DUAL]
        detail, stats = a.analyze(r, cell)
        self.assertEqual(len(detail), 30)
        self.assertAlmostEqual(stats[1]["midpoint_max_error"], 0.)
        self.assertTrue(stats[1]["robust_new"])
        last = m["angle_transfer"]["samples"][-1]
        last["electrical"]["terminal_power_W"] *= 2.
        with self.assertRaises(ValueError):
            a.analyze(r, cell)
        last["available"] = False
        self.assertIsNone(a.analyze(r, cell)[1][1]["robust_new"])

    def test_collect(self):
        from problems.x57 import simplified_powered_lift as lift
        # Exercise the wrapper with a private, fixed operating point and a synthetic VLM.
        def native(c, ev, diag, settings, report):
            point, _ = choose_operating_point(None, 100.)
            delta = settings["reference_alpha_deg"]*.01
            c.summary.stall_speed = 30.
            report.update(applied=True, electrical=point["electrical"], rpm_ratio=point["rpm_ratio"],
                          delta_cl=delta, paired=dict(on=dict(wing_CL=1+delta), off=dict(wing_CL=1.)),
                          equivalent_stall_speed_mps=30.)
        def original(c, ev, diag, settings, report):
            c.summary.cl_max_3d, c.summary.stall_speed = 2., 31.
            report.update(dry_clmax=1.9, dry_stall_speed_mps=33., electrical=dict(terminal_power_W=100.))
            base = dict(main_fraction=.6, aux_fraction=.6, terminal_W=100., delta_cl=.08)
            diag["survey_common"] = dict(status="ok",
                grids=[dict(grid=n, common=base) for n in allocation.GRIDS],
                refined=[dict(grid=f"{n}x{ch}", common=base) for n, ch in q.EXTRA])
        def model(c, ev, diag, settings, cap, **kwargs):
            self.assertFalse(kwargs["der_weights"])
            angle = math.radians(settings["reference_alpha_deg"])
            co, si = math.cos(angle), math.sin(angle)
            body = NS(transform_to_inertial=np.array([[[co,0,si],[0,1,0],[-si,0,co]]]))
            state = NS(frames=NS(body=body), energy=NS(converters={"r":NS(thrust=[[100.,0.,0.]])}))
            def pair(main, aux):
                self.assertEqual(main, aux)
                power = (100. if settings["reference_alpha_deg"] == 8 else 110.)*(main/.6)
                return dict(conditions=state, electrical=dict(terminal_power_W=power, components=[],
                                                              within_reference_envelope=True))
            return pair, [NS(tag="main", rotor=NS(tag="r"))], None
        def setup(*args, **kwargs):
            lift.calculate = original
        c = NS(analyses=None, results=None, vehicle_configurations=None, summary=NS())
        diag = {}
        with patch.object(lift, "calculate", native), patch.object(q, "install", setup), \
             patch.object(allocation, "operating_model", model):
            a.install(self.task(1), {})
            lift.calculate(c, None, diag, dict(reference_alpha_deg=8.), {})
        self.assertEqual(c.summary.stall_speed, 31.)
        sample = diag["angle_transfer"]["samples"][-1]
        self.assertLess(sample["scale"], 1.)
        self.assertAlmostEqual(sample["forces"][0]["up_N"], 100*math.sin(math.radians(12)))
        self.assertEqual(len(sample["grids"]), 5)
        self.assertAlmostEqual(sample["grids"]["64x7"]["delta_cl"], .12)

    def test_pipeline(self):
        fake, original = check.synthetic, run.base.evaluate
        def ref(t):
            s = t["atlas_probe"]
            return self.refs[s["block"], s["layout"]]
        def synthetic(t):
            if t["atlas_probe"]["variant"] == "envelope":
                return fake(t, stop=True)
            raw = deepcopy(ref(t)["worker_result"])
            raw["constraints"].update(t["precheck"])
            self.sample(raw["metrics"], "hardware_probe" in t)
            return raw
        def enrich(t, audit):
            for ph, old in zip(audit["phases"], ref(t)["hardware"]["phases"]):
                if t["atlas_probe"]["variant"] == "ref":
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
            out = Path(tmp)/"liftmap"
            out.mkdir()
            def launch():
                c = run.Campaign(out, self.plan, self.p, None, False)
                c.source_rows = self.base
                c.run(64)
            launch()
            folder = out/"liftmap-n72"
            report = run.base.read(folder/"report.json")
            self.assertFalse(report["errors"] or report["replay_drift"])
            self.assertEqual(report["unavailable"], list(range(37,61)))
            self.assertIn(40, report["nominal"][domain.DUAL]["robust_new"])
            for name, count in (("matrix", 72), ("matched", 16), ("angles", 960), ("transfer", 64), ("paired_angles", 48)):
                with (folder/(name+".csv")).open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), count)
            data = (folder/"calls.jsonl.gz").read_bytes()
            with patch.object(run.base, "evaluate", original), patch.object(
                    subprocess, "run", side_effect=AssertionError("Duplicate charge")):
                launch()
            self.assertEqual(data, (folder/"calls.jsonl.gz").read_bytes())
