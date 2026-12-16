"""Case B transport contract. Physical energy, transport score and BO loss stay separate."""
from pathlib import Path
from functools import lru_cache

from experiments.x57_case_b_transport import payload
from experiments.x57_case_c_payload import mass
from experiments.x57_case_c_payload.prepare import inputs, frozen_equations, wing_model
from experiments.x57_case_c_payload.mass import require
from ra_lsbo.budget import digest
from ra_lsbo.x57_live import X57LiveProblem

DIRECT = "direct"
EXTERNAL = ("logcei_screened_online", "scbo_screened_online")
ARMS = (DIRECT, *EXTERNAL, "mixed_variable_ga", "random_search")
SEEDS = (775134, 224693, 600494, 818565, 228844, 885744)
INITIAL, END = 8, 64
NODES = (16, 32, 48, 64)
TOTAL = len(SEEDS)*(INITIAL+len(ARMS)*(END-INITIAL))
KEY = "payload_kg"
BOUNDS = (payload.LEVELS["light"], payload.LEVELS["high"])
CONFIG = Path(__file__).resolve().parents[1]/"x57_case_c_payload/config.json"


def split(candidate):
    continuous = dict(candidate["continuous"])
    p = payload.payload(continuous.pop(KEY))
    return dict(continuous=continuous, discrete=dict(candidate["discrete"])), p


class Problem(X57LiveProblem):
    def __init__(self, physical, work):
        super().__init__(physical, CONFIG, work)
        from lsbo.space import DesignSpace, Variable
        require(self.config == inputs()[2], "Physical config mismatch")
        new = Variable(name=KEY, kind="continuous", bounds=BOUNDS, default=payload.REFERENCE)
        self.space = self.problem.space = DesignSpace([*self.space.variables, new])
        # Independent of the interpreter so optimizer and simulator agree on the geometry.
        self.schema_id = digest(dict(variables=[v.__dict__ for v in self.space.variables],
                                     config=self.config, sources=self.source_hashes,
                                     fixed_kg=payload.FIXED, loss="negative kg/kWh"))
        self.contract_id = digest([self.contract_id, self.schema_id])

    def request(self, proposal, code, seed, arm, pos):
        candidate = proposal["candidate"]
        require(self.canonical(candidate)==candidate, "Noncanonical proposal")
        checks = self.precheck(candidate)
        require(all(v <= 0 for v in checks.values()), "Unscreened proposal")
        geometry, p = split(candidate)
        ident = self.space.key(self.candidate_class(**candidate))
        key = f"{seed}/{arm}/{pos:03d}"
        return dict(task=f"{pos:03d}", design=ident, candidate_id=ident, code=code,
                    key=key, contract=self.contract_id, mode="transport", source=key,
                    candidate=geometry, payload_kg=p, precheck=checks, config=self.config)


def install(request, audit):
    p = payload.payload(request[KEY])
    require(request["mode"]=="transport" and KEY not in request["candidate"]["continuous"],
            "Worker received invalid geometry")
    mass.install("transport", audit, sizing=lambda original: payload.sizing(original, p))


@lru_cache(maxsize=2)
def equations(physical):
    return frozen_equations(physical)


def expected(physical, task):
    fn, ledger = payload.sizing(equations(physical), task[KEY])
    wing = wing_model(task["candidate"]["continuous"])
    return {task["design"]: {"transport": ledger(float(fn(wing)))}}


def record(task, proposal, receipt, raw, folder):
    seed, arm, index = task["key"].split("/")
    p = task[KEY]
    f = receipt["feedback"]
    eta = payload.efficiency(p, f["objective_Wh"])
    require(f["objective_Wh"] == raw.get("objective") and
            (eta is not None) == bool(f["completion"]), "Untrusted objective")
    require(split(proposal["candidate"]) == (task["candidate"], p), "Wrong candidate")
    return dict(seed=int(seed), arm=arm, evaluation=int(index), charged=True, event="settled",
                online=0 if arm=="shared" else int(index)-INITIAL, call_id=task["key"],
                task_id=task["key"], source_id=task["key"], candidate_id=task["candidate_id"],
                candidate=proposal["candidate"], precheck=task["precheck"], phase=proposal["phase"],
                proposal=proposal["proposal"], worker_dir=str(folder), worker_result=raw,
                feedback=dict(f, optimization_loss=None if eta is None else -eta),
                mass=receipt["mass"], kg_per_kWh=eta, payload_kg=p,
                started_at_utc=receipt["start"], finished_at_utc=receipt["finish"], pid=receipt["pid"])


class Policy:
    def __init__(self, problem, arm, seed, initial, output):
        self.arm = arm
        self.position = INITIAL
        self.batch, self.pending = [], []
        if arm == DIRECT:
            from experiments.x57_multirisk.adapter import MultiRisk
            self.engine = MultiRisk(problem, seed, initial, output, arm, set(), budget=END)
            from .cold_margin import BoundaryGP
            self.engine.optimizer.cold_margin_factory = BoundaryGP
            require(self.engine.optimizer.settings.budget == END, "Wrong Direct budget")
        elif arm in EXTERNAL:
            from ra_lsbo.x57_external import X57External
            self.engine = X57External(problem, arm, seed, initial, total_budget=END)
        else:
            from experiments.x57_five_method_paper.baselines import Baseline
            require(arm in ARMS, "Unknown method")
            self.engine = Baseline(problem, seed, initial, [], arm=="mixed_variable_ga")

    def ask(self):
        self.position += 1
        if self.arm == DIRECT:
            return self.engine.suggest(self.position)
        if self.arm in EXTERNAL:
            a, info = self.engine.ask()
            return dict(phase=self.arm, candidate=a, proposal=info)
        if not self.pending:
            self.pending = self.engine.propose(INITIAL if self.arm=="mixed_variable_ga" else 1)
        return dict(self.pending.pop(0), phase=self.arm)

    def tell(self, row):
        require(row["evaluation"]==self.position and row["arm"]==self.arm, "Out of order")
        if self.arm == DIRECT:
            self.engine.tell(dict(row, arm=self.engine.arm))
        elif self.arm in EXTERNAL:
            self.engine.tell(row)
        else:
            self.batch.append(row)
            if not self.pending:
                self.engine.tell_generation(self.batch)
                self.engine.population = self.engine.population[:INITIAL]
                self.batch = []
