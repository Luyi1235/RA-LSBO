"""Offline protocol checks. No simulator, Git fetch or remote writes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from contextlib import redirect_stdout
import io

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.x57_energy_stop import dispatch_cap
from . import policies, run, server_r9 as server


class ServerProtocol(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.pa = server.make_plan(FROZEN, "A", "fixture", 72)
        cls.b, cls.pb = server.make_plan(FROZEN, "B", "fixture", 72)

    def test_count_and_pairing(self):
        info = server.estimate("AB", server.WORKERS, 64)
        self.assertEqual((info["workers"], info["parallel_trajectories"]), (72, 72))
        self.assertEqual((info["optimization_calls"], info["qualification_calls"]), (4080, 12))
        self.assertEqual(self.pa["expected_calls"], 2736)
        self.assertEqual(self.pb["expected_calls"], 1344)
        self.assertEqual(self.pa["seeds"], self.pb["seeds"])
        self.assertEqual(len(set(self.pa["arms"])), 8)
        self.assertEqual(self.pa["method_labels"][policies.COMPLETE], "A1")
        self.assertNotIn(run.ARMS[1], self.pa["arms"])
        self.assertEqual(self.pb["arms"], run.EXTERNAL)
        self.assertEqual(server.estimate("B", 72, 16)["parallel_trajectories"], 24)
        self.assertEqual(run.MAX_WORKERS, 12)

    def test_physics_and_reference(self):
        seed = run.SEEDS[0]
        original = run.Problem(FROZEN, "unused", "B", revision=run.R3)
        run.r4.enable(original, r9=True)
        old = run.plan_for(original, server.SOURCE, "ablation", 12)
        for key in ("schema_id", "r9", "study", "case_b_installation", "low_speed", "rosters"):
            self.assertEqual(old[key], self.pb[key])
        for p, plan in ((self.a, self.pa), (self.b, self.pb)):
            for i, point in enumerate(plan["rosters"][str(seed)]["points"], 1):
                pick = dict(candidate=point, phase="initial", proposal={})
                task = run.request_for(p, plan, seed, "shared", i, pick)
                self.assertEqual(dispatch_cap(task), 47000)
                if p.case == "A":
                    self.assertEqual(task["payload_kg"], 41)
                    self.assertNotIn("case_b_installation", task)
                    row = policies.fixture(p, seed, "shared", i, pick, False)
                    self.assertEqual(row["dispatch_cap_Wh"], 47000)
                    self.assertEqual(row["feedback"]["optimization_loss"], row["feedback"]["objective_Wh"])
                    if row["score"] is not None:
                        self.assertEqual(row["score"], -row["feedback"]["objective_Wh"])
                else:
                    self.assertEqual("installed_drag" in task, point["discrete"]["prop_layout"] == policies.DUAL)
                    self.assertEqual(task, run.request_for(original, dict(old, code="fixture"),
                                                           seed, "shared", i, pick))

    def test_only_complete_updates_native_state(self):
        seed = run.SEEDS[0]
        points = self.pa["rosters"][str(seed)]["points"]
        rows = [policies.fixture(self.a, seed, "shared", i,
                                 dict(candidate=x, phase="initial", proposal={}), False)
                for i, x in enumerate(points, 1)]
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            engine = policies.policy(self.a, policies.COMPLETE, seed, rows, Path(tmp)/"mixed").engine
            self.assertEqual(len(engine.history), 8)
            self.assertEqual(len(engine.optimizer.observations), 6)
            self.assertEqual(engine.optimizer.seen, {r["candidate_id"] for r in rows})
            # Eight cuts, followed by a ninth. Even without a fit the ledger advances once.
            cuts = [dict(r, feedback=rows[3]["feedback"], worker_result=rows[3]["worker_result"],
                         score=None) for r in rows]
            state = policies.policy(self.a, policies.COMPLETE, seed, cuts, Path(tmp)/"empty")
            pick = state.ask()
            self.assertEqual(pick["proposal"]["training_rows"], 0)
            row = policies.fixture(self.a, seed, policies.COMPLETE, 9, pick, False)
            state.tell(dict(row, feedback=cuts[0]["feedback"], worker_result=cuts[0]["worker_result"], score=None))
            self.assertEqual(len(state.engine.history), 9)
            self.assertEqual(len(state.engine.optimizer.seen), 9)
            self.assertEqual(len(state.engine.optimizer.observations), 0)

    def test_plan_only_by_default(self):
        with redirect_stdout(io.StringIO()) as out:
            server.main([])
        self.assertIn('"workers": 72', out.getvalue())
        with self.assertRaises(ValueError):
            server.main(["--workers", "73"])
