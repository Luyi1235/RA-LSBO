"""P0.9 offline tests. No RCAIDE worker is launched."""
from collections import Counter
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
from ra_lsbo.budget import digest
from . import atlas as a, domain, hardware, run, survey, test_arch


class Atlas(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = run.Problem(FROZEN, "unused")
        cls.plan = run.plan_for(cls.p, "offline", "atlas", 12)

    def test_roster(self):
        plan = self.plan
        self.assertEqual(plan["expected_calls"], 648)
        self.assertEqual(plan["checkpoints"], [216, 504, 648])
        self.assertEqual(len(plan["slots"]), 504)
        self.assertEqual(len(plan["confirmation_pool"]), 336)
        self.assertFalse(plan["arms"])
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN, "unused", "A"), "offline", "atlas", 12)
        validation = run.plan_for(self.p, "offline", "validation", 12)
        prior = {digest(x) for x in validation["rosters"]["0"]["points"]}
        points = plan["rosters"]["0"]["points"]
        self.assertFalse(prior.intersection(digest(x) for x in points))
        self.assertEqual(Counter(s["layout"] for s in plan["slots"]), dict.fromkeys(domain.LAYOUTS, 168))
        blocks = plan["blocks"]
        self.assertEqual(Counter(b["group"] for b in blocks),
                         dict(panel=16, bridge=24, core=8, wide=24, holdout=16))
        def shape(b):
            return digest({k: v for k, v in b["wing"].items() if k != "payload_kg"})
        self.assertFalse({shape(b) for b in blocks[:72]} & {shape(b) for b in blocks[72:]})
        self.assertEqual(len({shape(b) for b in blocks}), 72)
        for group in ("panel", "holdout"):
            wings = [b["wing"] for b in blocks if b["group"] == group]
            self.assertEqual(Counter(w["payload_kg"] for w in wings), {55.: 8, 61.5: 8})
            self.assertEqual(Counter(w["has_winglet"] for w in wings), {"yes": 8, "no": 8})
            self.assertEqual(len({w["wing_airfoil"] for w in wings}), 5)
            self.assertLess(min(w["wing_area"] for w in wings), 10.45)
            self.assertGreater(max(w["wing_area"] for w in wings), 11.8)

    def test_physics(self):
        tasks = {}
        for i, x in enumerate(self.plan["rosters"]["0"]["points"], 1):
            t = run.request_for(self.p, self.plan, 0, "shared", i, dict(candidate=x))
            nominal = domain.installed(x, self.p.config["geometry"])
            self.assertEqual(hardware.check_task(t, nominal), t["installed"])
            spec = t["atlas_probe"]
            if spec["layout"] == a.DUAL and spec["block"] == 1:
                tasks[spec["variant"]] = t
        self.assertEqual(len(tasks), 7)
        ref, light = tasks["ref"], tasks["light"]
        self.assertEqual(ref["point"], light["point"])
        self.assertNotEqual(ref["atlas_probe"]["physical_id"], light["atlas_probe"]["physical_id"])
        self.assertEqual(ref["hardware_probe"], hardware.survey_model(ref["point"]))
        self.assertEqual(light["hardware_probe"]["each_N"], 105.)
        self.assertEqual(tasks["eight"]["hardware_probe"]["each_N"], 78.75)
        self.assertLess(light["installed"]["delta_kg"], ref["installed"]["delta_kg"])
        self.assertEqual(light["hardware_probe"]["folded_m2"], ref["hardware_probe"]["folded_m2"])
        light["hardware_probe"]["total_N"] = 630.
        with self.assertRaises(ValueError):
            hardware.check_task(light, domain.installed(light["point"], self.p.config["geometry"]))

    def test_selection(self):
        cells = []
        for slot in self.plan["slots"]:
            index = list(a.CATALOG[slot["layout"]]).index(slot["variant"])
            ok = (index == 3 or (index == 4 and slot["block"] < 13))
            cells.append(dict(**slot, screened=ok, kg_per_kWh=1.+index/10 if ok else None))
        choices, stats = a.select(cells)
        self.assertEqual(len(stats), 21)
        for f, selected in choices.items():
            self.assertEqual(selected, ["ref", *list(a.CATALOG[f])[3:5]])
        with self.assertRaises(ValueError):
            a.select(cells + [dict(block=73)])
        with self.assertRaises(ValueError):
            a.select(cells[:-1])
        with TemporaryDirectory() as folder:
            plan = deepcopy(self.plan)
            path = Path(folder)/"decision.json"
            a.freeze(plan, cells, run.core.pin, path)
            self.assertEqual(len(plan["slots"]), 648)
            self.assertEqual(len({s["physical_id"] for s in plan["slots"]}), 648)
            cells[-1]["screened"] = True
            cells[-1]["kg_per_kWh"] = 3.
            with self.assertRaises(ValueError):
                a.freeze(deepcopy(self.plan), cells, run.core.pin, path)

    def test_pipeline(self):
        try:
            data = survey.load(run.core.HOME)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("Missing P0.6 archive")
        archived = list(map(json.loads, gzip.decompress(data).splitlines()))
        refs = {4: archived[8], 8: archived[11]}
        fake = check.synthetic
        def synthetic(t):
            raw = fake(t, stop=t["task"] in ("001", "003", "350", "648"))
            if not raw["solver_success"]:
                return raw
            m = raw["metrics"]
            speed = m["stall_speed_mps"]
            if "hardware_probe" in t:
                spec = t["hardware_probe"]
                old = refs[t["point"]["discrete"]["lift_count"]]["worker_result"]["metrics"]
                for k in ("shadow_current", "propulsion_research", "component_scaling",
                          "minimum_recorded_soc", "maximum_terminal_power_W"):
                    m[k] = deepcopy(old[k])
                for k in ("dry_clmax", "dry_stall_speed_mps", "electrical"):
                    m["simplified_powered_lift"][k] = deepcopy(old["simplified_powered_lift"][k])
                for g in m["shadow_current"]["grids"]:
                    g["common"]["stall_mps"] = speed
                for v in m["propulsion_research"]["components"]:
                    if v["tag"].startswith("lift_prop_"):
                        v.update(rotor_design_thrust_N=spec["each_N"], rotor_design_power_W=spec["predicted_W"])
            else:
                pt = dict(available=True, cl_off=1., cl_on=1.1, delta_cl=.1, stall_mps=speed,
                          main_fraction=.5, terminal_W=10.)
                m["survey_common"] = dict(status="ok", grids=[
                    dict(grid=n, common=deepcopy(pt)) for n in (48, 40, 56)])
            return raw
        def enrich(t, audit):
            old = refs[t["point"]["discrete"]["lift_count"]]
            for ph, prev in zip(audit["phases"], old["hardware"]["phases"]):
                ph.update(deepcopy(prev))
                ph["aero"]["wing_ref_m2"] = t["point"]["continuous"]["wing_area"]
        locks = NS(locked=lambda path: nullcontext())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "experiments.x57_five_method_paper.durable": locks}), redirect_stdout(io.StringIO()), \
                patch.object(check, "synthetic", synthetic), \
                patch.object(run.base, "evaluate", test_arch.Study.simulated_worker(enrich)):
            root = Path(tmp)/"atlas"
            root.mkdir()
            def launch():
                run.Campaign(root, deepcopy(self.plan), self.p, None, False).run(64)
            original = run.Campaign.save
            def interrupt(campaign, n, *args):
                original(campaign, n, *args)
                if n == 504:
                    raise InterruptedError()
            with patch.object(run.Campaign, "save", interrupt), self.assertRaises(InterruptedError):
                launch()
            self.assertEqual(len(list(root.glob("tasks/*/*/*/started.json"))), 504)
            decision = (root/"decision.json").read_bytes()
            with patch.object(run.base, "evaluate", wraps=run.base.evaluate) as dispatch:
                launch()
                self.assertEqual(dispatch.call_count, 144)
            self.assertEqual((root/"decision.json").read_bytes(), decision)
            folder = root/"atlas-n648"
            report = run.base.read(folder/"report.json")
            self.assertEqual(report["counts"], dict.fromkeys(a.LAYOUTS, 216))
            self.assertEqual(report["new_calls"], 648)
            self.assertEqual(report["outcomes"]["engineering_energy_stop"], 4)
            self.assertFalse(report["errors"])
            for name, count in (("matrix", 648), ("holdout", 144), ("selection", 21), ("competition", 264), ("contrasts", 384)):
                with (folder/(name+".csv")).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), count)
            self.assertEqual(len(list(folder.glob("*.svg"))), 6)
            with gzip.open(folder/"calls.jsonl.gz") as f:
                for i, line in enumerate(f, 1):
                    r = json.loads(line)
                    self.assertEqual(r["evaluation"], i)
                    self.assertIsNone(r["score"])
                    self.assertIsNone(r["feedback"]["optimization_loss"])
                self.assertEqual(i, 648)
