import ast
from copy import deepcopy
import csv
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from statistics import mean
from types import SimpleNamespace as NS

import numpy as np
from experiments.x57_case_c_payload.prepare import FROZEN
from experiments.x57_stall_probe.test_probe import Proxy
from experiments.x57_stall_validation import run
from ra_lsbo.x57_energy_stop import MISSION_SEGMENTS


def fake_trace():
    ref = run.read(run.ENTRY.with_name("probe.json"))["results"][1]
    extra = deepcopy(ref["grids"][2])
    extra.update(span=64,chord=6)
    ref["grids"].append(extra)
    return ref


class Tests(unittest.TestCase):
    def test_references(self):
        with TemporaryDirectory() as folder:
            refs = run.tasks(run.X57LiveProblem(FROZEN,run.CONFIG,Path(folder)))
        self.assertEqual(len(refs),36)
        self.assertEqual(sum(n["usable"] and not h["usable"] for n,h in zip(refs[12::2],refs[13::2])),5)

    def test_held_out(self):
        trace = fake_trace()
        first = run.summarize(trace)
        self.assertTrue(first["split"] and first["changed"])
        self.assertAlmostEqual(first["median3"],32.15628883)
        trace["grids"][3].update(equivalent_stall_speed_mps=30.,powered_stall_constraint=-1.4)
        second = run.summarize(trace)
        self.assertEqual(first["median3"],second["median3"])
        self.assertTrue(second["median_check_disagree"])

    def test_invalid(self):
        trace = fake_trace()
        trace["grids"][1]["rpm_ratio"] += .001
        self.assertFalse(run.summarize(trace)["valid"])
        trace = fake_trace()
        trace["grids"][3]["systems"][1]["rcond1"] = 0
        self.assertFalse(run.summarize(trace)["valid"])

    def test_mesh_dispatch(self):
        mod = NS(np=np)
        calls = []
        def native(c, ev, d, s, r):
            calls.append((s["spanwise_panels"],s["chordwise_panels"]))
            self.assertEqual(c.summary.stall_speed,34)
            mod.np.linalg.solve(np.eye(3),np.ones((3,1)))
            c.summary.stall_speed = s["spanwise_panels"]
        lift = NS(calculate=native)
        c = NS(summary=NS(stall_speed=34,cl_max_3d=2))
        run.probe.instrument(mod,lift,Proxy,[],run.MESHES)
        lift.calculate(c,None,{},dict(spanwise_panels=48,chordwise_panels=5),{})
        self.assertEqual(tuple(calls),run.MESHES)
        self.assertEqual(c.summary.stall_speed,48)
        self.assertIs(mod.np,np)

    def test_full_report(self):
        refs = run.read(run.ENTRY.with_name("refs.json"))
        rows = []
        for ref in refs:
            row = fake_trace()
            row["i"] = ref["i"]
            if ref["group"] == "payload":
                m = ref["mass_kg"]
                row["mass_audit"] = dict(mass=dict(mission_kg=m),
                    segments=[dict(tag=t,minimum_kg=m,maximum_kg=m) for t in MISSION_SEGMENTS])
            rows.append(row)
        rep = run.report(refs,rows)
        self.assertEqual(rep["paired_checks"],144)
        self.assertTrue(rep["verified"])
        self.assertEqual(len(rep["payload_pairs"]),12)
        rows[12]["mass_audit"]["segments"][0]["maximum_kg"] += 1
        self.assertFalse(run.report(refs,rows)["verified"])

    def test_prequential(self):
        with run.ENTRY.with_name("replay.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows),46)
        self.assertLess(max(abs(float(r["archived"])-float(r["prob_48"])) for r in rows),1e-6)
        late = [r for r in rows if r["observed_g"] and int(r["i"])>=33]
        self.assertEqual(len(late),30)
        for k in ("prob_40","prob_56"):
            self.assertLess(mean(float(r[k]) for r in late),.001)

    def test_py39(self):
        for p in [run.ENTRY.parent,run.probe.ENTRY.parent]:
            for path in p.glob("*.py"):
                ast.parse(path.read_text(encoding="utf8"),feature_version=9)
