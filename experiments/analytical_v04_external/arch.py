"""Separate process for the predeclared KPLS sensitivity run. No physical evaluator."""
import json
import os
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"


import numpy as np
from pymoo.core.population import Population
from sb_arch_opt.algo.arch_sbo.api import get_arch_sbo_gp
from smt.surrogate_models.kpls import KPLS
from smt.surrogate_models.krg_based import MixIntKernelType
from pymoo.core.variable import Choice, Integer, Real
from sb_arch_opt.problem import ArchOptProblemBase
from bridge import require
from baselines import Baseline
from kpls_protocol import ARM, MAX_ASKS, components, fallback_seed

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


def exact(p, row):
    f, g = outputs(p, row)
    return bool(np.isfinite(f + g).all())


def configure(infill, valid):
    # SBArchOpt 1.7.1's MultiSurrogateModel copies this template once per output
    # on every set_training_values(). Preserve the native object, RNG and history.
    model = infill.surrogate_model._surrogate
    require(isinstance(model, KPLS) and not infill._model_is_hierarchical
            and not model.supports["x_hierarchy"]
            and model.options["categorical_kernel"] == MixIntKernelType.CONT_RELAX,
            "Unexpected native GP or categorical kernel")
    model.options["n_comp"] = components(valid)
    return model.options["n_comp"]


def guard_zero_constraints(model, names):
    """SMT 2.14.1 mixed KPLS: a zero response has no identifiable length scale.

    SBArchOpt builds fresh independent KPLS objects for every training matrix.
    Leave theta at its supplied initialization for exactly zero constraints only.
    Never alter the objective, the template, training data or the constraint set.
    """
    set_values = model.set_training_values
    model.zero_constraints = []

    def set_training_values(xt, yt, *args, **kwargs):
        result = set_values(xt, yt, *args, **kwargs)
        model.zero_constraints = []
        if len(yt) < 2:
            return result
        require(len(model._models) == yt.shape[1] == 1+len(names), "Unexpected output mapping")
        for j, name in enumerate(names, 1):
            if np.all(yt[:, j] == 0.0):
                column = model._models[j]
                require(isinstance(column, KPLS), "Expected native KPLS")
                column.options["hyper_opt"] = "NoOp"
                model.zero_constraints.append(name)
                print("ZERO_CONSTRAINT_NOOP", name, len(yt), file=sys.stderr, flush=True)
        return result

    model.set_training_values = set_training_values


class Policy:
    def __init__(self, p, seed, rows):
        self.p, self.seed, self.schema = p, seed, Space(p)
        self.seen, self.pending = set(), None
        require(len(rows) == 8, "Expected shared N8")
        for i, row in enumerate(rows, 1):
            self.accept(row, "shared", i)
        self.valid = sum(exact(p, r) for r in rows)
        x, active = self.schema.correct_x(np.asarray([self.schema.encode(r["candidate"]) for r in rows]))
        require(all(self.schema.decode(u) == r["candidate"] for u, r in zip(x, rows)), "Changed N8")
        f, g = map(np.asarray, zip(*(outputs(p, r) for r in rows)))
        pop = Population.new(X=x, F=f, G=g, H=np.empty((8, 0)), is_active=active)
        for item in pop:
            item.evaluated.update(("F", "G", "H"))
        self.opt = get_arch_sbo_gp(self.schema, init_size=8, init_sampling=pop)
        self.opt.setup(self.schema, seed=seed, termination=("n_eval", 64))
        initial = self.opt.ask()
        require(len(initial) == 8 and np.array_equal(initial.get("X"), x), "Changed initial population")
        self.opt.evaluator.n_eval = 8
        self.opt.tell(infills=initial)
        configure(self.opt.infill_obj, self.valid)
        guard_zero_constraints(self.opt.infill_obj.surrogate_model, tuple(p.required_constraints))

    def accept(self, row, arm, i):
        x = row["candidate"]
        key = self.p.space.key(self.p.candidate_class(**x))
        require(row["seed"] == self.seed and row["arm"] == arm and row["evaluation"] == i
                and row["event"] == "settled" and row["charged"] is True
                and key == row["candidate_id"] and key not in self.seen
                and self.p.canonical(x) == x and max(self.p.precheck(x).values()) <= 0,
                "Unexpected, duplicate or inadmissible observation")
        self.seen.add(key)

    def check_fit(self):
        # Disposable copy of the service. Exercise the installed training path on
        # the exact shared data without searching or communicating with a solver.
        infill = self.opt.infill_obj
        infill.problem = self.schema
        infill._initialize()
        infill.total_pop = self.opt.pop
        infill._build_model()
        require(len(infill.x_train) == self.valid and infill.was_trained == (self.valid >= 2),
                "Wrong N8 training set")
        return dict(seed=self.seed, valid=self.valid, trained=bool(infill.was_trained),
                    zero_constraints=infill.surrogate_model.zero_constraints,
                    dim=components(self.valid) if infill.was_trained else None)

    def random_point(self):
        # Exactly one screened draw from the existing random_search sampler.
        # Only IDs are excluded. No predictions, parent selection or ranking.
        stream = fallback_seed(self.p.case, self.seed, len(self.seen)+1)
        sampler = Baseline(self.p, self.seed, [], self.seen, genetic=False)
        sampler.rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(stream)))
        draw = sampler.propose(1)[0]
        point = draw["candidate"]
        x, active = self.schema.correct_x(np.asarray([self.schema.encode(point)]))
        require(self.schema.decode(x[0]) == point and draw["candidate_id"] not in self.seen
                and max(self.p.precheck(point).values()) <= 0, "Invalid random fallback")
        details = dict(stream=stream, candidate_id=draw["candidate_id"],
                       screened_out=draw["proposal"]["precheck_rejections"],
                       duplicates=draw["proposal"]["duplicate_draws"])
        return point, Population.new(X=x, is_active=active), details

    def ask(self, on_gate=None):
        n = len(self.seen)
        require(self.pending is None and n == self.opt.evaluator.n_eval and n < 64, "Wrong ask")
        self.p.verify_frozen()
        infill = self.opt.infill_obj
        k = configure(infill, self.valid)
        rejected, fallback = [], None
        for attempt in range(1, MAX_ASKS + 1):
            before = monotonic()
            pop = self.opt.ask()
            print("NATIVE_SECONDS", n+1, attempt, monotonic()-before, "TRAIN_SECONDS",
                  infill.time_train, file=sys.stderr, flush=True)
            # In 1.7.1 this list only stores past optimization results. Never
            # inspect their populations or keep them alive during long retries.
            infill.opt_results = None
            require(pop is not None and len(pop) == 1, "Expected one original proposal")
            require(self.opt.evaluator.n_eval == n and len(infill.total_pop) == n
                    and len(infill.x_train) == self.valid and infill.was_trained == (self.valid >= 2),
                    "Native history changed")
            if infill.was_trained:
                require(all(m.options["n_comp"] == k for m in infill.surrogate_model._models),
                        "Wrong fitted KPLS dimension")
            x, mask = self.schema.correct_x(pop.get("X"))
            point = self.schema.decode(x[0])
            key = self.p.space.key(self.p.candidate_class(**point))
            bad = sorted(t for t, v in self.p.precheck(point).items() if not np.isfinite(v) or v > 0)
            if key in self.seen or bad:
                rejected.append(dict(candidate_id=key, failed=bad, duplicate=key in self.seen))
                print("GATE", n+1, attempt, rejected[-1], flush=True, file=sys.stderr)
                if on_gate is not None:
                    on_gate(dict(evaluation=n+1, gate_attempt=attempt, **rejected[-1]))
                continue
            pop.set("X", x, "is_active", mask)
            break
        else:
            point, pop, fallback = self.random_point()
            print("RANDOM_FALLBACK", n+1, fallback, file=sys.stderr, flush=True)
        self.pending = (point, pop)
        return dict(candidate=point, phase=ARM, proposal=dict(
            charged_before=n, n_complete=self.valid, kpls_components=k,
            zero_constraints=infill.surrogate_model.zero_constraints,
            native_surrogate_trained=bool(infill.was_trained), native_asks=attempt,
            precheck_rejections=rejected, from_native_population=False,
            random_fallback=fallback is not None, fallback=fallback))

    def tell(self, row):
        require(self.pending is not None and row["candidate"] == self.pending[0], "Pending point mismatch")
        self.accept(row, ARM, len(self.seen)+1)
        f, g = outputs(self.p, row)
        pop = self.pending[1]
        pop.set("F", np.array([f]), "G", np.array([g]), "H", np.empty((1, 0)))
        pop[0].evaluated.update(("F", "G", "H"))
        self.opt.evaluator.n_eval += 1
        self.opt.tell(infills=pop)
        self.valid += int(exact(self.p, row))
        self.pending = None
