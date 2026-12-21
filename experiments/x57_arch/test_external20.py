"""Offline accounting, protocol, export and native adapter tests. No solver calls."""
import csv
import gzip
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.x57_case_c_payload.prepare import FROZEN
from . import external20 as e, policies


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {c: e.make_plan(FROZEN, c, "fixture", 90) for c in "AB"}

    def test_matrix(self):
        plan = e.estimate(90, 64)
        self.assertEqual(plan["calls"], 10304)
        self.assertEqual(plan["cumulative"], {"16": 1664, "32": 4544, "48": 7424, "64": 10304})
        self.assertEqual(set(e.wave(0)) | set(e.wave(1)), set(e.SEEDS))
        self.assertFalse(set(e.wave(0)) & set(e.wave(1)))
        for k in (0, 1):
            self.assertEqual(2*sum(len(e.active(s)) for s in e.wave(k)), 90)
            self.assertEqual(2*e.calls(e.wave(k), 64), 5152)
        for s in e.OLD:
            self.assertEqual(e.active(s), (e.ARCH,))
        for s in e.NEW:
            self.assertEqual(e.active(s), (e.METHOD, *e.run.EXTERNAL, e.ARCH))
        with redirect_stdout(io.StringIO()), patch.object(e.base, "verify_base") as verify:
            e.main([])
            verify.assert_not_called()

    def test_frozen_protocol(self):
        for case, (p, plan) in self.cases.items():
            _, original = e.server.make_plan(FROZEN, case, "fixture", 72)
            e.audit_plan(plan, original)
            with self.assertRaises(ValueError):
                e.audit_plan(plan, dict(original, dispatch_cap_Wh=45000))
            for s in e.SEEDS:
                points = plan["rosters"][str(s)]["points"]
                self.assertEqual(len(points), 8)
                if s in e.OLD:
                    self.assertEqual(points, original["rosters"][str(s)]["points"])
                for i, x in enumerate(points, 1):
                    task = e.run.request_for(p, plan, s, "shared", i, dict(candidate=x))
                    self.assertEqual(policies.acceptance_cap(task), 47000)
                    self.assertTrue(max(task["precheck"].values()) <= 0)
            self.assertEqual(plan["stage"], "external")
            self.assertFalse(set(plan["arms"]) & set(e.run.ARMS[1:]))

    def test_no_relaunch_of_old_slots(self):
        campaign = e.Campaign.__new__(e.Campaign)
        for arm in ("shared", *e.ARMS[:-1], *e.run.ARMS[1:]):
            with self.assertRaises(ValueError):
                campaign.evaluate(e.OLD[0], arm, 1 if arm == "shared" else 9, {})

    def test_ineligible_feedback_is_not_usable(self):
        for case, (p, plan) in self.cases.items():
            s = e.NEW[0]
            for i in (1, 3, 4):
                x = plan["rosters"][str(s)]["points"][i-1]
                r = policies.fixture(p, s, "shared", i, dict(candidate=x, phase="initial", proposal={}), False)
                r = r if case == "A" else e.r4.objective(r)
                e.audit_row(plan, r, s, "shared", i)
                self.assertEqual(r["feedback"]["usable"], i == 1)
                if i == 4:
                    with self.assertRaises(ValueError):
                        e.audit_row(plan, dict(r, score=47000), s, "shared", i)
                else:
                    self.assertEqual(r["feedback"]["optimization_loss"], -r["score"])

    def test_new_calls_and_resume(self):
        """Use the real batch scheduler with an in-memory physical boundary."""
        class Dry:
            def __init__(self, case):
                self.done, self.blocked, self.histories, self.live = set(), {}, {}, {}
                self.p = type("P", (), dict(case=case))
                self.guard = e.core.Lock()
                self.active = set()
                self.stop = e.core.Event()
                self.dispatches = 0

            def independent(self, s, a, fn, *args):
                fn(*args)

            def progress(self):
                pass

            def init_point(self, s, i):
                assert s in e.NEW
                self.done.add(f"{s}/shared/{i:03d}")

            def read_start(self, s):
                assert all(f"{s}/shared/{i:03d}" in self.done for i in range(1, 9))

            def trajectory(self, s, a, end):
                assert a in e.active(s)
                with self.guard:
                    for i in range(9, end+1):
                        key = f"{s}/{a}/{i:03d}"
                        if key not in self.done:
                            self.dispatches += 1
                            self.done.add(key)

        def stub(c, n, seeds):
            assert all(e.settled(c, s, a, n) for s in seeds for a in e.active(s))
            return [(2*i, 1) for i in range(e.calls(seeds, n))] + [
                (2*i+1, -1) for i in range(e.calls(seeds, n))]

        cs = [Dry(c) for c in "AB"]
        with TemporaryDirectory() as tmp, patch.object(e, "export", stub), redirect_stdout(io.StringIO()):
            e.execute(cs, Path(tmp), 90, 16)
            self.assertEqual(sum(len(c.done) for c in cs), 1664)
            e.execute(cs, Path(tmp), 90, 64)
            e.execute(cs, Path(tmp), 90, 64, summarize=True)
            self.assertEqual(sum(len(c.done) for c in cs), 10304)
            self.assertEqual(sum(c.dispatches for c in cs), 10080)

    def test_archive_and_merge(self):
        """Synthetic N64 inputs for the three separate old ledgers and two new cases."""
        for case, (p, plan) in self.cases.items():
            seed = e.OLD[0]
            x = plan["rosters"][str(seed)]["points"][0]
            sample = policies.fixture(p, seed, "shared", 1, dict(candidate=x, phase="initial", proposal={}), False)
            if case == "B":
                sample = e.r4.objective(sample)

            def row(s, a, i):
                key = f"{s}/{a}/{i:03d}"
                pos = e.SEEDS.index(s)*1000 + (0 if a == "shared" else e.ARMS.index(a)+1)*100 + i
                point = plan["rosters"][str(s)]["points"][i-1] if i <= 8 else x
                return dict(sample, seed=s, arm=a, evaluation=i, call_id=key, candidate=point,
                            candidate_id=key, started_at_utc=pos*2, finished_at_utc=pos*2+1,
                            proposal=dict(charged_before=i-1, native_surrogate_trained=True,
                                          native_asks=1, from_native_population=False,
                                          precheck_rejections=[]))

            with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                root = Path(tmp)
                for src in (["A"] if case == "A" else ["B", "BX"]):
                    folder = root/e.SOURCES[src][0]
                    folder.mkdir(parents=True)
                    e.base.write(folder/"plan.json", dict(plan, seeds=e.OLD))
                    methods = {"A": ("shared", *e.ARMS[:-1]), "B": ("shared", e.METHOD),
                               "BX": e.EXTERNAL}[src]
                    with gzip.open(folder/"calls.jsonl.gz", "wt", encoding="utf-8") as out:
                        for s in e.OLD:
                            for a in methods:
                                for i in (range(1, 9) if a == "shared" else range(9, 65)):
                                    out.write(json.dumps(row(s, a, i))+"\n")
                c = e.Campaign(root/"out", p, dict(plan, external_python=sys.executable), root)
                self.assertEqual(len(c.initial), 6)
                self.assertEqual(len(c.old_results), 1680)
                with patch.object(e.run, "verified", lambda root, p, plan, s, a, i: row(s, a, i)):
                    e.export(c, 16, e.wave(0))
                    e.export(c, 16, e.SEEDS)
                    e.export(c, 16, e.SEEDS)
                    e.export(c, 64, e.SEEDS)
                final = c.out/"all20-n64"
                self.assertEqual(e.base.read(final/"report.json")["new_calls"], 5152)
                with (final/"external_checkpoints.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 480)
                folder = c.out/"all20-n16"
                report = e.base.read(folder/"report.json")
                self.assertEqual(report["new_calls"], 832)
                self.assertEqual(len(report["paired"]), 5)
                self.assertEqual({r["pairs"] for r in report["independent"]}, {14})
                with gzip.open(folder/"calls.jsonl.gz") as f:
                    self.assertEqual(sum(1 for _ in f), 832)
                with (folder/"external_trajectories.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 1920)
                with patch.dict(e.SOURCES, {"A": e.SOURCES["A" if case=="A" else "B"]}, clear=True):
                    with self.assertRaises(ValueError):
                        e.materialize(root)


class Native(unittest.TestCase):
    def test_all_stops_and_no_free_tell(self):
        from . import archsbo20 as native
        import numpy as np
        p, plan = e.server.make_plan(FROZEN, "A", "fixture", 90)
        s = e.OLD[1]
        rows = []
        for i, x in enumerate(plan["rosters"][str(s)]["points"], 1):
            r = policies.fixture(p, s, "shared", 4, dict(candidate=x, phase="initial", proposal={}), True)
            r.update(evaluation=i, call_id=f"{s}/shared/{i:03d}")
            view = e.arch_input(r)
            self.assertNotIn("worker_result", view)
            self.assertTrue(np.isnan(native.outputs(p, view)[0][0]))
            self.assertIsNone(view["feedback"]["constraints"]["usable_energy"])
            rows.append(view)
        a = native.Policy(p, s, rows)
        with patch.object(a.opt, "tell", wraps=a.opt.tell) as tell:
            original = a.screened
            first = [True]

            def refuse_first(v):
                x, key, valid = original(v)
                if first:
                    first.pop()
                    return x, key, False
                return x, key, valid

            with patch.object(a, "screened", side_effect=refuse_first):
                pick = a.ask()
            self.assertGreaterEqual(len(pick["proposal"]["precheck_rejections"]), 1)
            self.assertFalse(pick["proposal"]["native_surrogate_trained"])
            tell.assert_not_called()
            with self.assertRaises(ValueError):
                a.ask()
            r = e.arch_input(policies.fixture(p, s, e.ARCH, 9, pick, False))
            with self.assertRaises(ValueError):
                a.tell(dict(r, seed=s+1))
            a.tell(r)
            self.assertEqual(tell.call_count, 1)
            self.assertEqual(a.opt.evaluator.n_eval, 9)
