"""Offline tests with real controls and synthetic treatment flights."""
from contextlib import nullcontext
from copy import deepcopy
import csv
import gzip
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
from . import cost, nacelle as n, run, test_arch


class Nacelle(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = run.Problem(FROZEN, "unused")
        cls.plan = run.plan_for(cls.p, "offline", "nacelle", 12)

    def sources(self):
        try:
            data = cost.load(run.core.HOME), n.load(run.core.HOME)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("Fetch P0.2 and P0.3 result branches")
        return n.controls(self.plan, self.p, *data)

    def task(self, j):
        x = self.plan["rosters"]["0"]["points"][j-1]
        return run.request_for(self.p, self.plan, 0, "shared", j, dict(candidate=x))

    def test_design(self):
        self.assertEqual(self.plan["expected_calls"], 12)
        self.assertFalse(self.plan["arms"])
        with self.assertRaises(ValueError):
            run.plan_for(run.Problem(FROZEN,"unused","A"), "test", "nacelle", 12)
        with self.assertRaises(ValueError):
            n.controls(self.plan, self.p, b"bad", b"wrong")
        pairs = set()
        for j, (i,name) in enumerate(n.CELLS, 1):
            t = self.task(j)
            k = int(name == "exposed80")
            self.assertEqual(t["cost_probe"], dict(anchor=i,retain_mass=k,retain_drag=k))
            self.assertEqual(t["nacelle_probe"], name)
            self.assertNotIn("allocation_probe", t)
            pairs.add((t["candidate_id"], name))
        self.assertEqual(len(pairs), 12)

    def test_archive(self):
        full, clean = self.sources()
        for a,b,g in ((1,2,862.195353958),(7,8,870.648691808)):
            self.assertEqual(clean[a]["mass"]["mission_kg"],clean[b]["mass"]["mission_kg"])
            self.assertGreater(full[b]["mass"]["mission_kg"],full[a]["mass"]["mission_kg"])
            self.assertAlmostEqual(clean[b]["feedback"]["objective_Wh"]-
                                   clean[a]["feedback"]["objective_Wh"],g, places=6)

    def geometry(self):
        tags = ["main_0","main_1"]+[f"lift_prop_{i}" for i in range(4)]
        props = [NS(tag=t,nacelle=NS(tag="n"+t,areas=NS(wetted=1.),diameter=.2,has_pylon=True))
                 for t in tags]
        rows = [dict(tag=t, exposed_fraction=1., full_loft_wetted_m2=1.,
                     effective_wetted_m2=1.) for t in tags]
        return props,rows

    def test_exposure(self):
        for fraction in (0., .8, 1.):
            props, rows = self.geometry()
            n.apply_exposure(props,rows,4,fraction)
            self.assertEqual([p.nacelle.areas.wetted for p in props],[1.,1.]+[fraction]*4)
            self.assertEqual([r["effective_wetted_m2"] for r in rows],[1.,1.]+[fraction]*4)
        with self.assertRaises(ValueError):
            n.apply_exposure(props,rows,8,1.)

    def test_installed_hooks(self):
        from problems.x57 import component_scaling as cs, propulsion_research as pr
        props, rows = self.geometry()
        v = NS(reference_area=14.76, wings=NS(main_wing=NS(areas=NS(reference=10.25))),
               networks=[NS(propulsors=props)])
        class Components(dict):
            total = np.array([.03])
        shared = np.array([.01])
        para = Components({p.nacelle.tag+s:NS(total=shared,reference_area=math.pi*.2**2/4)
                           for p in props for s in ("","_pylon")})
        drag = NS(parasite=para, miscellaneous=NS(total=.002), induced=NS(total=.01), total=.042)
        state = NS(conditions=NS(aerodynamics=NS(coefficients=NS(drag=drag))))
        seg = NS(analyses=NS(aerodynamics=NS(vehicle=v)),state=state)
        t = self.task(1)
        with patch.object(cs,"install_geometry",lambda *args:None), \
                patch.object(pr,"corrected_parasite_total",lambda native,s,c,g:native(s,c,g)):
            n.install(t)
            ev = NS(_network=lambda cfg:cfg.networks[0], rebuild_propulsors=lambda *a:None)
            cs.install_geometry(ev,{"component_scaling":{"components":rows}}, {})
            ev.rebuild_propulsors(v,None,{}, {})
            pr.corrected_parasite_total(lambda *a:None,state,None,v)
        for key,value in para.items():
            self.assertEqual(value.total[0], .01 if "main" in key else 0.)
        trace = n.observe(seg,t)
        self.assertEqual(trace["nacelle_CdA_m2"],0.)
        self.assertEqual(trace["max_frontal_rel_error"],0.)
        self.assertEqual(trace["aux_wetted_m2"],4.)
        self.assertEqual(trace["vehicle_ref_m2"],14.76)
        self.assertEqual(trace["wing_ref_m2"],10.25)

    def test_pipeline(self):
        controls = self.sources()
        fake, evaluate = check.synthetic, run.base.evaluate
        def synthetic(task):
            raw = fake(task,stop=task["task"]=="012")
            group = controls[0][task["cost_probe"]["anchor"]]
            cs = deepcopy(group["worker_result"]["metrics"]["component_scaling"])
            f = n.MODES[task["nacelle_probe"]][1]
            for c in cs["components"]:
                if c["tag"].startswith("lift_prop_"):
                    c.update(exposed_fraction=f,effective_wetted_m2=f*c["full_loft_wetted_m2"])
            raw["metrics"]["component_scaling"] = cs
            return raw
        def enrich(t,audit):
            _,f,cut = n.MODES[t["nacelle_probe"]]
            for p in audit["phases"]:
                p["aero"] = dict(wing_ref_m2=t["point"]["continuous"]["wing_area"],
                                 vehicle_ref_m2=14.76,max_frontal_rel_error=0.,
                                 aux_wetted_m2=t["point"]["discrete"]["lift_count"]*f*.2966517635100071,
                                 nacelle_CdA_m2=0. if cut else .01*f,pylon_CdA_m2=0.)
        locks = NS(locked=lambda path:nullcontext())
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "experiments.x57_five_method_paper.durable":locks}), \
                patch.object(check,"synthetic",synthetic), \
                patch.object(run.base,"evaluate",test_arch.Study.simulated_worker(enrich)):
            out = Path(tmp)/"nacelle"
            out.mkdir()
            def launch():
                c = run.Campaign(out,self.plan,self.p,None,False)
                c.source_rows = controls
                c.run(64)
            launch()
            folder = out/"nacelle-n12"
            data = (folder/"calls.jsonl.gz").read_bytes()
            with patch.object(run.base,"evaluate",evaluate), patch.object(
                    subprocess,"run",side_effect=AssertionError("Duplicate charge")):
                launch()
            self.assertEqual(data,(folder/"calls.jsonl.gz").read_bytes())
            report = run.base.read(folder/"report.json")
            self.assertEqual((report["new_calls"],report["reused_calls"],report["completed"]),(12,8,11))
            with (folder/"cells.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),20)
            self.assertIsNone(report["stored_gaps"][1]["exposure_saving"])
            for g in report["stored_gaps"]:
                self.assertAlmostEqual(g["parasite_effect"]+g["other_wetted_effect"]+g["remainder"],g["clean"])
            rows = list(map(json.loads,gzip.decompress(data).splitlines()))
            with self.assertRaises(ValueError):
                n.summarize(controls,rows[::-1])
            rows[0]["hardware"]["phases"][0]["aero"]["nacelle_CdA_m2"]=.1
            with self.assertRaises(ValueError):
                n.summarize(controls,rows)
