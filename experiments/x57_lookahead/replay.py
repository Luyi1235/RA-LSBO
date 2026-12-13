"""Retrospective challenge sets. Never load this module in the online proposer."""
import gzip
import os
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.x57_stall_validation.replay import INIT, FROZEN, HERE, X57LiveProblem
from experiments.x57_stall_sensitivity.analyze import SEEDS
from experiments.x57_multirisk.adapter import MultiRisk
from ra_lsbo.x57_lookahead import inputs, values, choose

SOURCE = "f01a6f89b3ee10d56b0c35aa99c7a89b7dca24df:results/x57-multirisk-c97fa131ca"
CASES = {501936311: [46, 52], 1724765496: [58, 59, 60, 63]}


def rows(ref, seed):
    content = subprocess.check_output([os.getenv("GIT_EXE", "git"), "show", ref+f"/calls_{seed}.jsonl.gz"], cwd=HERE.parents[1])
    return sorted((r for r in map(json.loads, gzip.decompress(content).splitlines())
                   if r["event"] == "settled"), key=lambda r: r["evaluation"])


def run():
    torch.set_num_threads(1)
    with TemporaryDirectory() as t:
        p = X57LiveProblem(FROZEN, HERE.parent/"x57_case_c_payload/config.json", Path(t)/"unused")
        from lsbo.surrogate import Surrogate
        from lsbo.candidate_pool import mixed_candidate_pool
        result = []
        for s in SEEDS:
            shared = [r for r in rows(INIT, s) if r["arm"] == "shared"][:8]
            archive = rows(SOURCE, s)
            original, direct = [[r for r in archive if r["arm"] == a] for a in ("residual", "direct")]
            a = MultiRisk(p, s, shared, Path(t)/str(s), "residual", set())
            opt = a.optimizer
            rep = opt.representation
            steps = [33, 49]+CASES.get(s, [])
            for row, alt in zip(original, direct):
                i = row["evaluation"]
                if i > max(steps):
                    break
                if i % 8 == 1:
                    rep.fit(opt.observations, 60 if i == 9 else 20)
                    opt.last_representation_update = i-1
                if i in steps:
                    def fixed(phase, refine_surrogate):
                        raw = Surrogate(opt.observations, rep, opt.problem.required_constraints, s+i-1, 45, False,
                                        analytical_constraints=opt.problem.analytical_constraints)
                        fitted = refine_surrogate(raw, rep)
                        # Contemporary counterpart and accepted local candidates are probes,
                        # not evidence that the historical optimizer generated all of them.
                        designs = [r["candidate"] for r in (row, alt)]
                        designs += [e["candidate"] for e in row["proposal"]["local_optimization_events"]
                                    if e["outcome"] == "accepted"]
                        pts = {}
                        for d in designs:
                            c = p.candidate_class(**d)
                            if opt.accepted(c):
                                pts[p.space.key(c)] = c
                        assert row["candidate_id"] in pts
                        opt.rng = np.random.default_rng(s+i)
                        extra = mixed_candidate_pool(opt, 128, excluded=set(pts))
                        pool = list(pts.values())+extra
                        keys = [p.space.key(c) for c in pool]
                        assert len(set(keys)) == len(keys)
                        features = rep.features(pool)
                        scores = fitted.score(features)
                        err = abs(float(scores[0])-row["proposal"]["score"])
                        if err > 1.e-4:
                            raise ValueError("Archived score mismatch")
                        args = inputs(fitted, features)
                        summary = dict(seed=s, evaluation=i, challenge=i in CASES.get(s, []),
                                       n=len(keys), replay_error=err, greedy=int(scores.argmax()),
                                       counterpart=keys.index(alt["candidate_id"]) if alt["candidate_id"] in keys else None)
                        for label, order in (("standard", (12, 8)), ("dense", (24, 16))):
                            now, future = values(*args, nf=order[0], ng=order[1])
                            np.testing.assert_allclose(now, np.exp(scores), rtol=1e-5, atol=1e-9)
                            picks = [choose(now, future, scores, j) for j in (0, 1)]
                            total = (now+future[0])*raw.std
                            other = summary["counterpart"]
                            summary[label] = dict(adaptive=picks[0], precommit=picks[1],
                                information_Wh=float(raw.std*(future[0]-future[1])[picks[0]]),
                                greedy_gap_Wh=float(total.max()-total[summary["greedy"]]),
                                counterpart_minus_own_Wh=None if other is None else float(total[other]-total[0]))
                        result.append(summary)
                        print("REPLAY", s, i, summary["standard"], flush=True)
                        return pool[0], {}
                    opt.propose = fixed
                    opt.settings.use_prior = False
                    a.ask()
                a.pending = (row["candidate_id"], row["phase"])
                a.tell(dict(row, arm=a.arm))
        return result


if __name__ == "__main__":
    import sys
    with Path(sys.argv[1]).open("x") as output:
        json.dump(dict(input=SOURCE, new_calls=0, records=run()), output, indent=2, allow_nan=False)
