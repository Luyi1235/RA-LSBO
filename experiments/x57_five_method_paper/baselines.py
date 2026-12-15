"""Screened mixed-variable baselines."""
import numpy as np

from ra_lsbo.x57_cold_sampling import LAYOUT, LAYOUTS, violations

POPULATION = 32
GA = dict(version=1, population=POPULATION, elite=2, tournament=3, discrete_mutation=0.2,
          continuous_mutation=0.2, sigma_unit=0.1, discrete_crossover="uniform among active parents",
          continuous_crossover="uniform between active parental values",
          rank="feasible objective, then missing count, then dimensionless positive margins; known interval adds 1")
RANDOM = dict(version=1, layout="uniform before screening", discrete="uniform legal levels",
              continuous="uniform physical bounds", rng="PCG64")


def build(problem, rng, parents=()):
    space = problem.space
    discrete, continuous = {}, {}
    for var in space.discrete:
        if not space.active(var, discrete):
            discrete[var.name] = var.default
            continue
        levels = LAYOUTS if var.name == LAYOUT else var.values
        inherited = [p.discrete[var.name] for p in parents if space.active(var, p.discrete)]
        choices = inherited if inherited and rng.random() >= GA["discrete_mutation"] else levels
        discrete[var.name] = choices[int(rng.integers(len(choices)))]
    for var in space.continuous:
        if not space.active(var, discrete):
            continuous[var.name] = var.default
            continue
        low, high = var.bounds
        inherited = [p.continuous[var.name] for p in parents if space.active(var, p.discrete)]
        value = rng.uniform(min(inherited), max(inherited)) if inherited else rng.uniform(low, high)
        if inherited and rng.random() < GA["continuous_mutation"]:
            value += rng.normal(0, GA["sigma_unit"]) * (high - low)
        continuous[var.name] = float(np.clip(value, low, high))
    return space.canonical(problem.candidate_class(continuous, discrete))


def rank(row):
    feedback = row["feedback"]
    if feedback["usable"]:
        return (0, feedback.get("optimization_loss", feedback["objective_Wh"]), row["candidate_id"])
    known = set(feedback.get("known_constraint_violations", ()))
    missing, violation = 0, 0.
    for name, value in feedback["constraints"].items():
        if feedback["constraint_kinds"][name] == "exact" and value is not None:
            violation += max(0., value)
        elif name in known:
            violation += 1.
        else:
            missing += 1
    return (1, missing, violation, row["candidate_id"])


class Baseline:
    def __init__(self, problem, seed, initial, exclusions, genetic):
        self.problem, self.genetic = problem, genetic
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 2202 if genetic else 2201]))
        self.seen = set(exclusions) | {r["candidate_id"] for r in initial}
        self.population = list(initial)
        self.generation = 0

    def propose(self, size):
        generated = []
        ranked = sorted(self.population, key=rank) if self.genetic else []
        self.generation += 1
        for slot in range(1, size + 1):
            rejected, duplicates = 0, 0
            for _ in range(10000):
                parents = []
                if self.genetic:
                    for _ in range(2):
                        index = min(self.rng.integers(len(ranked), size=GA["tournament"]))
                        parents.append(self.problem.candidate_class(**ranked[index]["candidate"]))
                candidate = build(self.problem, self.rng, parents)
                key = self.problem.space.key(candidate)
                if key in self.seen:
                    duplicates += 1
                elif violations(self.problem.problem.precheck(candidate)):
                    rejected += 1
                else:
                    self.seen.add(key)
                    generated.append(dict(candidate=candidate.to_dict(), candidate_id=key,
                                          proposal=dict(generation=self.generation, slot=slot,
                                                        precheck_rejections=rejected, duplicate_draws=duplicates)))
                    break
            else:
                raise RuntimeError("No novel candidate passed engineering screening")
        return generated

    def tell_generation(self, rows):
        if self.genetic:
            elite = sorted(self.population, key=rank)[:GA["elite"]]
            self.population = sorted(elite + rows, key=rank)[:POPULATION]

    def state(self):
        return dict(generation=self.generation, rng=self.rng.bit_generator.state,
                    population=[r["candidate_id"] for r in self.population])
