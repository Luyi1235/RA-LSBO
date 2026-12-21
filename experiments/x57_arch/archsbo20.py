"""One isolated, sequential SBArchOpt process. No solver, results archive or other arms."""
import json
import os
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from pymoo.core.population import Population
from pymoo.core.variable import Choice, Integer, Real
from sb_arch_opt.algo.arch_sbo.api import get_arch_sbo_gp
from sb_arch_opt.problem import ArchOptProblemBase, ArchOptRepair
from sb_arch_opt.algo.arch_sbo.algo import SurrogateInfillOptimizationProblem

from experiments.x57_arch import policies, hardware, r4
from experiments.x57_arch.domain import Problem
from experiments.x57_case_b_formal.model import require

ARM = "archsbo_gp_screened"
VERSIONS = {"sb-arch-opt": "1.7.1", "smt": "2.14.1", "pymoo": "0.6.1.5",
            "scikit-learn": "1.6.1", "numpy": "2.2.6", "scipy": "1.15.3"}


class Space(ArchOptProblemBase):
    """Encode nominal choices, ordered levels and reals in SBArchOpt's variable order."""
    def __init__(self, p):
        self.p = p
        self.ds, self.cs = p.space.discrete, p.space.continuous
        variables = [Choice(options=list(range(len(v.values)))) if v.kind == "nominal"
                     else Integer(bounds=(0, len(v.values)-1)) for v in self.ds]
        variables.extend(Real(bounds=v.bounds) for v in self.cs)
        super().__init__(variables, n_obj=1, n_ieq_constr=len(p.required_constraints))

    def encode(self, x):
        return [v.values.index(x["discrete"][v.name]) for v in self.ds] + [
            x["continuous"][v.name] for v in self.cs]

    def decode(self, vector):
        ds = {v.name: v.values[int(round(n))] for v, n in zip(self.ds, vector)}
        cs = {v.name: float(x) for v, x in zip(self.cs, vector[len(self.ds):])}
        return self.p.canonical(dict(continuous=cs, discrete=ds))

    def _is_conditionally_active(self):
        return [bool(v.active_when) for v in self.ds + self.cs]

    def _correct_x(self, x, is_active):
        for row, mask in zip(x, is_active):
            ds = self.decode(row)["discrete"]
            mask[:] = [self.p.space.active(v, ds) for v in self.ds + self.cs]

    def _arch_evaluate(self, *args, **kwargs):
        raise RuntimeError("Only the common physical dispatcher may evaluate")


class Screen(ArchOptRepair):
    """Limit only the *inner* evolutionary population to the common static domain.

    Discard an inadmissible trial and draw uniformly until admissible, just as for
    the screened external pool. No projection towards boundaries or use of scores.
    """
    def __init__(self, seed):
        super().__init__()
        self.rng = np.random.default_rng(seed)

    def do(self, problem, pop, **kwargs):
        pop = super().do(problem, pop, **kwargs)
        if not isinstance(problem, SurrogateInfillOptimizationProblem):
            return pop
        space = problem._problem
        p = space.p
        x = pop.get("X") if isinstance(pop, Population) else pop
        for i, vector in enumerate(x):
            point = p.candidate_class(**space.decode(vector))
            if max(p.problem.precheck(point).values()) <= 0:
                continue
            for _ in range(512):
                trial = p.space.sample(self.rng)
                if max(p.problem.precheck(trial).values()) <= 0:
                    x[i] = space.encode(trial.to_dict())
                    break
            else:
                raise RuntimeError("No admissible static sample")
        x, self.latest_is_active = problem.correct_x(x)
        if isinstance(pop, Population):
            pop.set("X", x)
            return pop
        return x


def outputs(p, row):
    f = row["feedback"]
    value = f["optimization_loss"]
    require(f["outcome"] != "infrastructure_error" and
            (value is not None) == bool(f["completion"]), "Invalid ArchSBO outcome")
    if value is not None:
        expected = f["objective_Wh"] if p.case == "A" else -row["score"]
        require(value == expected and np.isfinite(value), "Incorrect minimization loss")
    g = [f["constraints"][k] if f["constraint_kinds"][k] == "exact" else np.nan
         for k in p.required_constraints]
    return [np.nan if value is None else value], g


class Policy:
    def __init__(self, p, seed, rows):
        self.p, self.seed, self.schema = p, seed, Space(p)
        self.seen, self.pending = set(), None
        require(len(rows) == 8, "Expected shared N8")
        for i, row in enumerate(rows, 1):
            self.verify(row, "shared", i)
            self.seen.add(row["candidate_id"])
        x, active = self.schema.correct_x(np.asarray([self.schema.encode(r["candidate"]) for r in rows]))
        require(all(self.schema.decode(u) == r["candidate"] for u, r in zip(x, rows)),
                "ArchSBO correction changed initial designs")
        f, g = map(np.asarray, zip(*(outputs(p, r) for r in rows)))
        pop = Population.new(X=x, F=f, G=g, H=np.empty((8, 0)), is_active=active)
        for individual in pop:
            individual.evaluated.update(("F", "G", "H"))
        # The factory default (10 components) requires >=11 complete points.
        # One fixed full Kriging configuration for both cases and every budget.
        self.opt = get_arch_sbo_gp(self.schema, init_size=8, init_sampling=pop, kpls_n_dim=None,
                                   repair=Screen(seed))
        self.opt.setup(self.schema, seed=seed, termination=("n_eval", 64))
        initial = self.opt.ask()
        require(len(initial) == 8 and np.array_equal(initial.get("X"), x), "Changed initial population")
        self.opt.evaluator.n_eval = 8
        self.opt.tell(infills=initial)

    def verify(self, row, arm, i):
        x = row["candidate"]
        key = self.p.space.key(self.p.candidate_class(**x))
        require(row["seed"] == self.seed and row["arm"] == arm and row["evaluation"] == i
                and row["event"] == "settled" and row["charged"] is True
                and key == row["candidate_id"] and key not in self.seen
                and self.p.canonical(x) == x and max(self.p.precheck(x).values()) <= 0,
                "Unmatched, duplicate or unscreened observation")

    def screened(self, vector):
        x = self.schema.decode(vector)
        key = self.p.space.key(self.p.candidate_class(**x))
        passed = key not in self.seen and max(self.p.problem.precheck(
            self.p.candidate_class(**x)).values()) <= 0
        return x, key, passed

    def existing_infill(self, result):
        # No fresh optimization, scalar penalty, physical feedback or second refinement.
        # Filter only the final population that the native search already scored.
        pop = result.pop
        mask = np.array([self.screened(v)[2] for v in pop.get("X")], dtype=bool)
        if not mask.any():
            return None
        chosen = result.problem.infill.select_infill_solutions(pop[mask], result.problem, 1)
        require(chosen is not None and len(chosen) == 1, "Invalid native selection")
        return Population.new(X=chosen.get("X"))

    def ask(self):
        n = len(self.seen)
        require(self.pending is None and n == self.opt.evaluator.n_eval and n < 64,
                "Invalid ask or budget")
        self.p.verify_frozen()
        rejected = []
        for attempt in range(1, 101):
            infill = self.opt.infill_obj
            # pymoo deep-copies its inner algorithm. Use a distinct fixed stream for
            # each paid slot and static retry, independent of scheduling/restart.
            infill.repair.rng = np.random.default_rng(np.random.SeedSequence([self.seed, n, attempt]))
            prev_count = len(infill.opt_results or [])
            pop = self.opt.ask()
            require(pop is not None and len(pop) == 1, "Expected one native infill")
            x, mask = self.schema.correct_x(pop.get("X"))
            point, key, ok = self.screened(x[0])
            from_population = False
            if not ok:
                rejected.append(key)
                if len(infill.opt_results or []) == prev_count:
                    continue
                pop = self.existing_infill(infill.opt_results[-1])
                if pop is None:
                    continue
                x, mask = self.schema.correct_x(pop.get("X"))
                point, key, ok = self.screened(x[0])
                require(ok, "Correction changed eligibility")
                from_population = True
            require(max(self.p.precheck(point).values()) <= 0, "Static rejection")
            pop.set("X", x, "is_active", mask)
            self.pending = (point, pop)
            return dict(candidate=point, phase=ARM, proposal=dict(
                charged_before=n, precheck_rejections=rejected,
                from_native_population=from_population, native_asks=attempt,
                native_surrogate_trained=bool(self.opt.infill_obj.was_trained)))
        raise RuntimeError("No dispatchable native infill in 100 attempts")

    def tell(self, row):
        require(self.pending is not None and row["candidate"] == self.pending[0], "Wrong pending point")
        self.verify(row, ARM, len(self.seen)+1)
        f, g = outputs(self.p, row)
        pop = self.pending[1]
        pop.set("F", np.array([f]), "G", np.array([g]), "H", np.empty((1, 0)))
        pop[0].evaluated.update(("F", "G", "H"))
        self.opt.evaluator.n_eval += 1
        self.opt.tell(infills=pop)
        self.seen.add(row["candidate_id"])
        self.pending = None


def serve():
    stream = sys.stdout
    with redirect_stdout(sys.stderr), TemporaryDirectory(prefix="arch20-") as tmp:
        versions = {name: version(name) for name in VERSIONS}
        require(versions == VERSIONS, "Check requirements-x57-external.txt: "+str(versions))
        msg = json.loads(sys.stdin.readline())
        seed = msg["seed"]
        require(msg["arm"] == ARM, "Wrong optimizer")
        p = Problem(msg["physical"], Path(tmp)/"unused", msg["case"], revision=msg["revision"])
        r4.enable(p, r9=True)
        if p.case == "B":
            hardware.enable_motor_screen(p)
        require(p.schema_id == msg["schema_id"], "ArchSBO schema mismatch")
        if "probe" in msg:
            checks = {}
            for mode in ("cold", "warm"):
                rows = []
                for i, x in enumerate(msg["probe"], 1):
                    # Fixture position 4 produces a verified stop. Keep the actual N8 order.
                    row = policies.fixture(p, seed, "shared", 4 if mode == "cold" else i,
                                           dict(candidate=x, phase="initial", proposal={}), False)
                    row.update(evaluation=i, call_id=f"{seed}/shared/{i:03d}")
                    rows.append(row if p.case == "A" else r4.objective(row))
                policy = Policy(p, seed, rows)
                pick = policy.ask()
                row = policies.fixture(p, seed, ARM, 9, pick, mode == "cold")
                policy.tell(row if p.case == "A" else r4.objective(row))
                checks[mode] = dict(id=row["candidate_id"], **pick["proposal"])
            print(json.dumps(dict(versions=versions, checks=checks)), file=stream, flush=True)
            return
        policy = Policy(p, seed, msg["initial"])
        for line in sys.stdin:
            q = json.loads(line)
            require(q["seed"] == seed, "Different seed")
            if q["previous"] is not None:
                policy.tell(q["previous"])
            print(json.dumps(policy.ask() if q["ask"] else None, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    serve()
