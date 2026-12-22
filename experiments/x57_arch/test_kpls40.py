"""Offline tests. No physical evaluator, real experiment folder or GitHub access."""
from contextlib import redirect_stdout
import csv
import gzip
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.x57_case_c_payload.prepare import FROZEN
from . import archsbo40 as z, external20 as x, policies


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for case in "AB":
            _, src = x.make_plan(FROZEN, case, z.CODE, 90)
            cls.cases[case] = z.make_plan(FROZEN, case, "test", Path(sys.executable), src)

    def test_matrix(self):
        self.assertEqual([2*z.calls(n) for n in z.NODES], [320, 960, 1600, 2240])
        self.assertEqual(z.ARMS[:-1], x.ARMS[:-1])
        self.assertNotIn(x.ARCH, z.ARMS)
        for p, plan in self.cases.values():
            self.assertEqual(plan["arms"], [z.ARM])
            self.assertEqual(plan["dispatch_cap_Wh"], 47000)
            self.assertEqual(plan["expected_calls"], 1120)
            for s in z.SEEDS:
                point = plan["rosters"][str(s)]["points"][0]
                task = z.run.request_for(p, plan, s, z.ARM, 9, dict(candidate=point))
                self.assertEqual(policies.acceptance_cap(task), 47000)
        c = z.Campaign.__new__(z.Campaign)
        for a, i in [("shared", 1), (z.ARM, 8), (z.ARM, 65), (x.ARCH, 9), (x.METHOD, 9)]:
            with self.assertRaises(ValueError):
                c.evaluate(z.SEEDS[0], a, i, {})
        with redirect_stdout(io.StringIO()), patch.object(z.base, "verify_base") as verify:
            z.main([])
            verify.assert_not_called()

    def test_cores_and_resume(self):
        topology = {i: ((i%40)//20, i%20) for i in range(80)}
        cores = z.select_cores(topology)
        self.assertEqual(len({topology[c] for c in cores}), 40)
        with self.assertRaises(ValueError):
            z.select_cores({i: topology[i] for i in range(39)})
        cs = [SimpleNamespace(p=p, trajectory=None, done=set()) for p, _ in self.cases.values()]
        jobs = z.slots(cs, cores, 64)
        self.assertEqual(len(jobs), 40)
        self.assertEqual({(c.p.case, s) for c, s, _, _, _ in jobs}, {(k, s) for k in "AB" for s in z.SEEDS})
        self.assertEqual({args[1] for _, _, _, _, args in jobs}, set(cores))
        for c, s, a, _, args in jobs:
            self.assertEqual((a, args[-1]), (z.ARM, 64))
            self.assertFalse(x.settled(c, s, a, 64))
            c.done.update(f"{s}/{a}/{i:03d}" for i in range(9, 65))
            self.assertTrue(x.settled(c, s, a, 64))

    def test_pool_isolation(self):
        # A real 40-thread rendezvous at a fake solver boundary.
        barrier = Barrier(40, timeout=15)
        seen = set()
        lock = Lock()
        class Dry(z.Campaign):
            def __init__(self, case):
                self.out = Path(tmp)/case
                self.out.mkdir()
                self.p = SimpleNamespace(case=case)
                self.guard, self.stop, self.active = Lock(), Event(), set()
                self.blocked, self.isolate = {}, True

            def progress(self):
                assert not self.active

            def trajectory(self, seed, cpu, end):
                with lock:
                    seen.add((self.p.case, seed, cpu, end))
                barrier.wait()
                if cpu == 3:
                    raise RuntimeError("synthetic interruption")
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            cs = [Dry(case) for case in "AB"]
            x.server.batch(cs, z.slots(cs, list(range(40)), 64), 40)
            self.assertEqual(len(seen), 40)
            self.assertEqual([len(c.blocked) for c in cs], [1, 0])
            self.assertTrue(all(not c.active for c in cs))

    def test_replay_and_export(self):
        for case, (p, plan) in self.cases.items():
            seed = z.SEEDS[0]
            pt = plan["rosters"][str(seed)]["points"][0]
            sample = policies.fixture(p, seed, "shared", 1, dict(candidate=pt, phase="initial", proposal={}), False)
            if case == "B":
                sample = x.r4.objective(sample)
            sample.pop("worker_result", None)

            def row(s, a, i):
                key = f"{s}/{a}/{i:03d}"
                t = z.SEEDS.index(s)*100+i
                point = plan["rosters"][str(s)]["points"][i-1] if i <= 8 else pt
                return dict(sample, seed=s, arm=a, evaluation=i, call_id=key, candidate=point,
                            candidate_id=key, started_at_utc=t*2, finished_at_utc=t*2+1,
                            proposal=dict(charged_before=i-1, n_complete=i-1,
                                          kpls_components=z.components(i-1), native_surrogate_trained=True,
                                          native_asks=1, from_native_population=False, random_fallback=False,
                                          fallback=None, precheck_rejections=[]))

            def line(s, a, i):
                return (json.dumps(dict(key=f"case{case}/{s}/{a}/{i:03d}", row=row(s, a, i)))+"\n").encode()
            data = b"".join(line(s, a, i) for s in z.SEEDS for a in ("shared", *z.ARMS[:-1])
                            for i in (range(1, 9) if a == "shared" else range(9, 65)))
            def read(name):
                if name.endswith("report.json"):
                    return json.dumps(dict(case="case"+case, code=z.CODE, seeds=z.SEEDS,
                                           arms=z.ARMS[:-1], archive_shards={"data": 5760}))
                return gzip.compress(data, compresslevel=1)
            with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                c = z.Campaign(Path(tmp), p, plan, read)
                self.assertEqual((len(c.initial), len(c.old_results)), (20, 5600))
                self.assertEqual(len(c.message(seed)["initial"]), 8)
                self.assertNotIn("proposal", c.message(seed)["initial"][0])
                def verified(root, p, plan, s, a, i):
                    self.assertEqual(a, z.ARM)
                    self.assertGreaterEqual(i, 9)
                    record = row(s, a, i)
                    if (s, i) == (seed, 10):
                        record["proposal"].update(
                            native_asks=100, random_fallback=True,
                            precheck_rejections=[dict(duplicate=True, failed=[])]*100,
                            fallback=dict(stream=z.fallback_seed(case, s, i),
                                          candidate_id=record["candidate_id"], screened_out=1, duplicates=0))
                    return record
                with patch.object(z.run, "verified", verified):
                    z.export(c, 16)
                    z.export(c, 16)
                    z.export(c, 64)
                out = c.out/"all20-n64"
                self.assertEqual(z.base.read(out/"report.json")["new_calls"], 1120)
                self.assertEqual(z.base.read(out/"report.json")["random_fallbacks"], 1)
                with (out/"archsbo_audit.csv").open() as f:
                    flagged = [r for r in csv.DictReader(f) if r["random_fallback"] == "True"]
                    self.assertEqual([(r["evaluation"], r["refused"]) for r in flagged], [("10", "100")])
                with (out/"external_checkpoints.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 480)
                with gzip.open(out/"calls.jsonl.gz") as f:
                    self.assertEqual(sum(1 for _ in f), 1120)
                self.assertEqual((out/"raw_checkpoints.csv").exists(), case == "B")
                data = line(seed, "shared", 1)*2
                with self.assertRaises(ValueError):
                    z.history(plan, read)


class Native(unittest.TestCase):
    def test_native_gate(self):
        from . import archsbo_kpls as native, archsbo20 as old
        from pymoo.core.repair import NoRepair
        self.assertEqual([native.components(n) for n in (0, 1, 2, 5, 10, 11, 40)], [1, 1, 1, 4, 9, 10, 10])
        p, plan = x.server.make_plan(FROZEN, "A", "fixture", 40)
        seed = z.OLD[1]
        rows = []
        for i, point in enumerate(plan["rosters"][str(seed)]["points"], 1):
            row = policies.fixture(p, seed, "shared", 4, dict(candidate=point, phase="initial", proposal={}), True)
            rows.append(x.arch_input(dict(row, evaluation=i)))
        pol = native.Policy(p, seed, rows)
        infill = pol.opt.infill_obj
        self.assertIs(type(infill._get_infill_repair()), NoRepair)
        self.assertNotIsInstance(infill.repair, old.Screen)
        self.assertFalse(infill._model_is_hierarchical)
        self.assertEqual(pol.valid, 0)
        self.assertFalse(native.Policy(p, seed, rows).check_fit()["trained"])
        # Force refusal only at final admission. Ask and correction remain native.
        original = p.precheck
        checks = []
        def refuse_first(point):
            checks.append(point)
            return {"test": 1} if len(checks) == 1 else original(point)
        with patch.object(pol.opt, "tell", wraps=pol.opt.tell) as tell:
            with patch.object(p, "precheck", side_effect=refuse_first):
                pick = pol.ask()
            q = pick["proposal"]
            z.audit_proposal(q, 9)
            self.assertFalse(q["from_native_population"])
            self.assertEqual(q["native_asks"], len(checks))
            self.assertGreaterEqual(len(checks), 2)
            self.assertFalse(q["native_surrogate_trained"])
            self.assertEqual(q["precheck_rejections"][0]["failed"], ["test"])
            self.assertEqual(q["kpls_components"], 1)
            tell.assert_not_called()
            with self.assertRaises(ValueError):
                pol.ask()
            pol.tell(x.arch_input(policies.fixture(p, seed, z.ARM, 9, pick, False)))
            self.assertEqual(tell.call_count, 1)
            self.assertEqual(pol.opt.evaluator.n_eval, 9)


    def test_fallback_on_100th_refusal_only(self):
        from contextlib import redirect_stderr
        from . import archsbo_kpls as native
        import numpy as np
        for case in "AB":
            p, plan = x.server.make_plan(FROZEN, case, "fixture", 40)
            seed = z.OLD[0]
            rows = []
            for i, point in enumerate(plan["rosters"][str(seed)]["points"], 1):
                row = policies.fixture(p, seed, "shared", 4, dict(candidate=point, phase="initial", proposal={}), True)
                rows.append(x.arch_input(dict(row, evaluation=i)))
            pol = native.Policy(p, seed, rows)
            expected, _, provenance = pol.random_point()
            # Warm up the real native state. Repeat a known ID to force 100
            # rejections without spending 100 expensive searches in this test.
            pol.opt.ask()
            duplicate = native.Population.new(X=np.array([pol.schema.encode(rows[0]["candidate"])]))
            with redirect_stderr(io.StringIO()), patch.object(pol.opt, "ask", return_value=duplicate) as ask, \
                    patch.object(pol.opt, "tell", wraps=pol.opt.tell) as tell:
                pick = pol.ask()
                self.assertEqual(ask.call_count, 100)
                self.assertEqual(pol.opt.evaluator.n_eval, 8)
                tell.assert_not_called()
                q = pick["proposal"]
                self.assertTrue(q["random_fallback"])
                self.assertEqual(q["fallback"], provenance)
                self.assertEqual(pick["candidate"], expected)
                key = p.space.key(p.candidate_class(**expected))
                z.audit_proposal(q, 9, case, seed, key)
                with self.assertRaises(ValueError):
                    z.audit_proposal(q, 9, case, seed+1, key)
                self.assertNotIn(key, pol.seen)
                row = policies.fixture(p, seed, z.ARM, 9, pick, False)
                if case == "B":
                    row = x.r4.objective(row)
                pol.tell(x.arch_input(row))
                self.assertEqual(tell.call_count, 1)
                self.assertEqual(pol.opt.evaluator.n_eval, 9)
                self.assertIn(key, pol.seen)
            with patch.object(pol, "random_point", side_effect=AssertionError("Sticky fallback")):
                normal = pol.ask()
                self.assertFalse(normal["proposal"]["random_fallback"])
                z.audit_proposal(normal["proposal"], 10)
            # On a second cold policy, the last allowed native proposal passes.
            pol = native.Policy(p, seed, rows)
            pol.opt.ask()
            legal = native.Population.new(X=np.array([pol.schema.encode(expected)]))
            with redirect_stderr(io.StringIO()), patch.object(pol.opt, "ask", side_effect=[duplicate]*99+[legal]), \
                    patch.object(pol, "random_point", side_effect=AssertionError("Early fallback")):
                q = pol.ask()["proposal"]
                self.assertEqual(q["native_asks"], 100)
                self.assertFalse(q["random_fallback"])
                z.audit_proposal(q, 9)

class Watchdog(unittest.TestCase):
    def test_hang_without_reply(self):
        with TemporaryDirectory() as tmp:
            script = Path(tmp)/"sleep.py"
            script.write_text("import time\ntime.sleep(60)\n")
            with self.assertRaises(z.watch.OptimizerTimeout):
                with z.watch.service(script, sys.executable, Path(tmp)/"err", {"seed": 1}, None,
                                     idle=.25, slot=2):
                    self.fail("Hung seed passed preflight")

    def test_continuous_rejection_and_next_step(self):
        with TemporaryDirectory() as tmp:
            script = Path(tmp)/"reject.py"
            script.write_text("""import json, sys
json.loads(input())
print('{"ready":true}')
assert json.loads(input())["ask"]
for i in range(1, 101):
    print(json.dumps(dict(gate_attempt=i, evaluation=9)))
print('{"random_fallback":true}')
assert json.loads(input())["previous"] == "settled"
print('{"candidate":1}')
""")
            seen = []
            with z.watch.service(script, sys.executable, Path(tmp)/"err", {"seed": 1},
                                 seen.append, idle=3, slot=5) as (ready, ask):
                self.assertTrue(ready["ready"])
                self.assertTrue(ask({"ask": True}, 9)["random_fallback"])
                self.assertEqual(ask({"ask": True, "previous": "settled"}, 10)["candidate"], 1)
                self.assertEqual(len(seen), 100)

    def test_slow_ask_with_progress_still_has_deadline(self):
        with TemporaryDirectory() as tmp:
            script = Path(tmp)/"slow.py"
            script.write_text("""import json, time
input()
print('{"ready":true}')
input()
for i in range(1, 101):
    print(json.dumps(dict(gate_attempt=i, evaluation=9)))
    time.sleep(.1)
""")
            with self.assertRaises(z.watch.OptimizerTimeout):
                with z.watch.service(script, sys.executable, Path(tmp)/"err", {"seed": 1},
                                     lambda _: None, idle=2, slot=.6) as (_, ask):
                    ask({"ask": True}, 9)
