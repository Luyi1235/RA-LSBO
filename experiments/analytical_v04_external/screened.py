from collections import Counter
from dataclasses import dataclass
import numpy as np
from bridge import violations, verified_stop, STATUS as ENGINEERING_STOP
from core.observations import RunObservation, OutputObservation
from methods import ExternalOptimizer

SCREENED_METHODS = {"logcei_screened_online": "logcei", "scbo_screened_online": "scbo_adapted"}

@dataclass(frozen=True)
class Record:
    candidate: dict
    observation: RunObservation
    usable_feasible: bool


def record_from_row(problem, row):
    feedback = row["feedback"]
    candidate = row["candidate"]
    point = problem.candidate_class(**candidate)
    checks = problem.precheck(candidate)
    if getattr(problem, "revision", None) == "case_b_r3":
        # The auxiliary motor is a sizing screen. The aircraft ledger omits it.
        checks = dict(checks)
        if not checks.pop("auxiliary_motor_size", 0.) <= 0.:
            raise ValueError("Rejected auxiliary motor")
    if (problem.canonical(candidate) != candidate or problem.space.key(point) != row["candidate_id"]
            or checks != row["precheck"]
            or set(feedback["constraints"]) != set(problem.required_constraints)):
        raise ValueError("Feedback violates the common candidate or constraint contract")
    identity = f"{row.get('source_id', row.get('journal', row.get('worker_dir', 'ledger')))}:{row['call_id']}"
    outcome = feedback["outcome"]
    status = {True: "completed", False: "hidden_failure", None: "unknown"}[feedback["completion"]]
    if outcome == "infrastructure_error":
        status = outcome
    objective = (OutputObservation("exact", identity, value=feedback["optimization_loss"])
                 if feedback["objective_kind"] == "exact" else
                 OutputObservation("missing", identity, reason=outcome))
    constraints = []
    for name in problem.required_constraints:
        kind = feedback["constraint_kinds"][name]
        if kind == "exact":
            evidence = OutputObservation("exact", identity, value=feedback["constraints"][name])
        elif kind == "interval" and name == "usable_energy" and outcome == ENGINEERING_STOP and (
                name in feedback.get("known_constraint_violations", []) and verified_stop(row["worker_result"])):
            evidence = OutputObservation("interval", identity, lower=0., lower_inclusive=False)
        elif kind == "missing":
            evidence = OutputObservation("missing", identity, reason=outcome)
        else:
            raise ValueError(f"Unsupported {name} evidence: {kind}")
        constraints.append((name, evidence))
    observation = RunObservation(row["candidate_id"], problem.contract_id, identity, status, objective,
                                 tuple(constraints), failure_cause=outcome if status == "hidden_failure" else None)
    usable = (status == "completed" and objective.kind == "exact"
              and all(item.constraint_satisfaction() is True for _, item in constraints))
    if (usable != feedback["usable"] or (objective.kind == "exact") != (status == "completed")):
        raise ValueError("Feedback changed completion, objective or usability through projection")
    return Record(candidate, observation, usable)



class Screened:
    def __init__(self, problem, seed, arm, initial):
        self.problem, self.seed, self.arm = problem, seed, arm
        self.pool_size, self.online = 512, []
        self.seen = {r["candidate_id"] for r in initial}
        self.records = [record_from_row(problem, r) for r in initial]
        self.native = ExternalOptimizer(problem, seed, SCREENED_METHODS[arm], {"horizon": 64, "pool": self.pool_size})

    def _screened_pool(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, len(self.online)]))
        pool, keys = [], set(self.seen)
        rejected = Counter()
        for _ in range(30 * self.pool_size):
            point = self.problem.space.sample(rng)
            key = self.problem.space.key(point)
            if key in keys:
                continue
            candidate = point.to_dict()
            reasons = violations(self.problem.problem.precheck(point))
            if reasons:
                rejected.update(reasons)
                continue
            pool.append(candidate)
            keys.add(key)
            if len(pool) == self.pool_size:
                break
        if len(pool) != self.pool_size:
            raise RuntimeError(f"{self.arm} screened pool supply exhausted")
        return pool, dict(rejected)


    def ask(self):
        pool, rejected = self._screened_pool()
        candidate, info = self.native.propose(self.records, pool, len(self.online))
        info.update(precheck_rejected_by_constraint=rejected, candidate_count=len(pool))
        return dict(candidate=candidate, proposal=info)

    def tell(self, row):
        record = record_from_row(self.problem, row)
        self.native.accept(record)
        self.records.append(record)
        self.seen.add(row["candidate_id"])
        self.online.append(row)
