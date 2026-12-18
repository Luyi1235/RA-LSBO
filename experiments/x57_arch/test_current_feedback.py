"""No dispatch. Check the 8 degree selection, immutable source and sequential replay."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from experiments.x57_case_c_payload.prepare import FROZEN
from . import current_feedback as cf, refinement, run, test_arch


class CurrentFeedback(TestCase):
    @classmethod
    def setUpClass(cls):
        name = refinement.FOLDER
        local = run.core.HOME/"runs"/name[:-4]/name/"calls.jsonl.gz"
        data = local.read_bytes() if local.exists() else subprocess.check_output([
            "git","-C",str(run.ENTRY.parents[2]),"cat-file","blob",
            refinement.SOURCE+":results/"+name+"/calls.jsonl.gz"])
        if hashlib.sha256(data).hexdigest()!="9e9a70ac3e43bd01ac47e342449ec5a3ee5ae0da7cc6f1aec488a85356775578":
            raise ValueError("Changed P0.12 archive")
        cls.rows = list(map(json.loads,gzip.decompress(data).splitlines()))

    def test_relabel(self):
        from ra_lsbo.x57_residual import screened
        before = deepcopy(self.rows)
        after = [cf.apply(r) for r in self.rows]
        self.assertEqual(self.rows,before)
        self.assertEqual(len(after),72)
        self.assertEqual(sum(r["feedback"]["usable"] for r in before),30)
        self.assertEqual(sum(r["feedback"]["usable"] for r in after),41)
        for old,row in zip(before,after):
            self.assertEqual(screened(row),row)
            f,g = old["feedback"], row["feedback"]
            self.assertEqual(f["objective_Wh"],g["objective_Wh"])
            self.assertEqual(f["completion"],g["completion"])
            if not f["completion"]:
                self.assertEqual(row,old)
                continue
            self.assertEqual(row["low_speed"]["selected"],"current")
            self.assertEqual(dict(g["constraints"],stall_speed=f["constraints"]["stall_speed"]),f["constraints"])
            self.assertEqual(row["worker_result"]["constraints"]["stall_speed"],g["constraints"]["stall_speed"])

    def test_controls(self):
        original = next(r for r in self.rows if r["feedback"]["usable"])
        def controlled():
            r = deepcopy(original)
            return r,r["worker_result"]["metrics"]["shadow_current"]
        row,s = controlled()
        s["status"]="unbracketed"
        self.assertEqual(cf.apply(row)["low_speed"]["selected"],"common")
        row,s = controlled()
        s["status"]="error"
        self.assertFalse(cf.apply(row)["feedback"]["usable"])
        row,s = controlled()
        row["hardware_probe"]["screen_W"]=1.
        self.assertEqual(cf.apply(row)["feedback"]["stall_quarantine"],"current_drive_limit")
        row,s = controlled()
        s["cap_W"]+=10
        with self.assertRaises(ValueError):
            cf.apply(row)
        row,s = controlled()
        v = next(g["current"] for g in s["grids"] if g["grid"]==48)
        v["stall_mps"] -= .01
        with self.assertRaises(ValueError):
            cf.apply(row)
        # A less favorable valid Current reading must also replace Common.
        row,s = controlled()
        native = row["worker_result"]["metrics"]["simplified_powered_lift"]
        v = next(g["current"] for g in s["grids"] if g["grid"]==48)
        v.update(delta_cl=0.,cl_on=v["cl_off"],stall_mps=native["dry_stall_speed_mps"])
        self.assertAlmostEqual(cf.apply(row)["feedback"]["constraints"]["stall_speed"],
                               native["dry_stall_speed_mps"]-31.4)


class Replay(TestCase):
    def test_verified_source(self):
        p = run.Problem(FROZEN,"unused")
        plan = run.plan_for(p,"new","qualify",12)
        x = plan["rosters"]["0"]["points"][2]
        pick = dict(candidate=x,proposal={},phase="initial")
        t = run.request_for(p,plan,0,"shared",3,pick)
        old = dict(t,code=cf.SOURCE,case_b_installation=dict(t["case_b_installation"],
                   official="common",current="diagnostic_only"))
        with TemporaryDirectory() as tmp:
            work = Path(tmp)/"x57-arch-b-qualify-new"
            parent = Path(tmp)/("x57-arch-b-qualify-"+cf.SOURCE[:10])/"tasks/0/shared"
            (parent/"003").mkdir(parents=True)
            test_arch.Study.simulated_worker()(parent,old,p.required_constraints,
                   run.expected(p.base,old),Event(),run.ENTRY,run.validate)
            with patch.object(run.base,"evaluate",side_effect=AssertionError("Repeated launch")):
                campaign = run.Campaign(work,plan,p,None,False)
                row = campaign.init_point(0,3)
                self.assertEqual(row["replayed_from"]["code"],cf.SOURCE)
                self.assertEqual(row,run.verified(work,p,plan,0,"shared",3))
                self.assertEqual(row,campaign.init_point(0,3))
            different = deepcopy(t)
            different["point"]["continuous"]["wing_area"]+=.1
            self.assertIsNone(run.reuse_observation(work,p,plan,different,pick,work/"fresh"))
            bad = dict(t,contract="wrong")
            with self.assertRaises(ValueError):
                run.reuse_observation(work,p,plan,bad,pick,work/"fresh")
            with (parent/"003"/"response.json").open("ab") as out:
                out.write(b" ")
            with self.assertRaises(ValueError):
                run.verified(work,p,plan,0,"shared",3)
