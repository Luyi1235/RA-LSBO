"""Matched two-query replay against sealed aircraft observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
import csv
import json
import os
from pathlib import Path
import sys
from time import monotonic

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from aircraft_risk_acquisition import posterior_cross_covariance, sign_covariance
from aircraft_timing_energy_value import energy_evidence
from aircraft_timing_interval_value import deficit_edges
from aircraft_timing_usable_value import FEASIBILITY, TIMING, fit_heads, forecast, correlation, timing_joint_cells
from audit_aircraft_archived_prefixes import finite_roster, known, write_csv
from ra_lsbo.budget import digest
from ra_lsbo.experiments.core.protocol import BASE
from ra_lsbo.partial_bo.models import PrefixFeatures
from ra_lsbo.risk_core.mixed_gp import MixedGPSettings, MixedObservationGP
from ra_lsbo.risk_core.observations import OutputObservation
from run_aircraft_initial_timing_diagnostic import completion_probabilities
from run_aircraft_native_risk_lsbo import ENERGY_TARGET_WH as TARGETS
from run_aircraft_risk_cold_start import discovery_outcome, select

ARMS = ('A', 'B', 'C')
CONTRASTS = (('B', 'A'), ('C', 'B'))
DEFAULT_OUTPUT = ROOT.parent/'runs'/'aircraft-two-step-performance'


def performance_model(problem, history, candidates, seed, target):
    heads, query = fit_heads(problem, history, candidates, seed)
    past = PrefixFeatures(problem, BASE, history, seed, latent=False).transform(
        [row.candidate for row in history]) / heads[TIMING].divisor
    energy_query = query / heads[TIMING].divisor
    energy_obs = []
    for row in history:
        evidence = energy_evidence(row)
        if evidence is None:
            obs = OutputObservation('missing', row.observation.evidence_id, reason='energy_unobserved')
        else:
            obs, _ = evidence
            obs = (replace(obs, value=np.log(obs.value / target)) if obs.kind == 'exact'
                   else replace(obs, lower=np.log(obs.lower / target)))
        energy_obs.append(obs)
    energy = MixedObservationGP(past, energy_obs, seed=seed,
                                settings=MixedGPSettings(stable_tail_moments=True))
    return heads, query, energy, energy_query


def joint_success(z, probability, rho):
    marginal = probability[:, None]
    return np.clip(marginal * probability + sign_covariance(z, z, rho),
                   np.maximum(0., marginal + probability - 1.), np.minimum(marginal, probability))


def scores(problem, history, candidates, seed, target, lookahead):
    heads, query, energy, energy_query = performance_model(problem, history, candidates, seed, target)
    timing = heads[TIMING]
    feasibility = heads[FEASIBILITY]
    mean, sd, tz, complete = forecast(timing, query)
    _, fsd, fz, feasible = forecast(feasibility, query, probit=True)
    _, esd, ez, low = forecast(energy, energy_query)
    immediate = complete * feasible * low
    if not lookahead:
        return immediate, immediate, (complete, feasible, low)

    n = len(query)
    repeated = np.concatenate((query, query))
    timing_rho = correlation(timing, repeated, n, np.tile(sd, 2))
    feasible_rho = correlation(feasibility, repeated, n, np.tile(fsd, 2))
    energy_rho = np.clip(posterior_cross_covariance(energy, energy_query, energy_query)
                         / esd[:, None] / esd, -1., 1.)
    joint_f = joint_success(fz, feasible, feasible_rho)
    joint_e = joint_success(ez, low, energy_rho)
    adaptive = immediate.copy()
    for i, point in enumerate(candidates):
        other = np.arange(n) != i
        if not other.any():
            continue
        edges = deficit_edges(point, problem.settings)
        # Coarsen the registered timing bins to at most eight abort cells.
        edges = edges[np.linspace(0, len(edges)-1, min(8, len(edges)), dtype=int)]
        cells = timing_joint_cells(mean[i], sd[i], tz[other], timing_rho[i, other], edges)
        f_yes = joint_f[i, other]
        e_yes = joint_e[i, other]
        # Each term is a joint probability of a first feedback cell and a second hit.
        # At abort, use timing only. At completion, condition also on constraint
        # status and whether exact energy clears the target. A first hit saturates utility.
        abort = cells[1:] * feasible[other] * low[other]
        branches = [abort.max(axis=1).sum()]
        for f_first, e_first in product((False, True), repeat=2):
            if f_first and e_first:
                continue
            f = f_yes if f_first else feasible[other] - f_yes
            e = e_yes if e_first else low[other] - e_yes
            branches.append(np.max(cells[0] * np.maximum(0., f) * np.maximum(0., e)))
        adaptive[i] += sum(branches)
    if not np.isfinite(adaptive).all() or np.any(adaptive > 1.000001):
        raise ValueError('Invalid two-query utility')
    return immediate, np.minimum(adaptive, 1.), (complete, feasible, low)


def choose(problem, history, candidates, seed, target, arm, step):
    if arm == 'A':
        probabilities, _ = completion_probabilities(problem, history, candidates, seed, (TIMING,))
        p = probabilities[TIMING]
        index = select(candidates, p)
        return index, dict(p_complete=float(p[index]), selection_score=float(p[index]))
    immediate, utility, components = scores(problem, history, candidates, seed, target, arm == 'C' and step == 1)
    index = select(candidates, list(zip(utility, immediate)))
    return index, dict(zip(('p_complete', 'p_feasible_given_completion', 'p_energy_at_target'),
                           (float(p[index]) for p in components)),
                       p_feasible_and_at_target=float(immediate[index]), selection_score=float(utility[index]))


def endpoint(history, target):
    feasible = [(i, row.observation.objective.value) for i, row in enumerate(history, 1) if row.usable_feasible]
    return dict(first_feasible=next((i for i, _ in feasible), None),
                first_target=next((i for i, energy in feasible if energy <= target), None),
                best_Wh=min((energy for _, energy in feasible), default=None), no_feasible=not feasible)


def replay(task):
    condition, seed, identity, prefix, designs, truth, prior = task
    problem_type, settings, contract = identity
    problem = problem_type(settings)
    keys = [digest(point) for point in designs]
    initial_n = len(prefix)
    target = TARGETS[condition]
    meta = dict(condition=condition, seed=seed, initial_n=initial_n,
                initial_feasible=sum(r.usable_feasible for r in prefix), target_Wh=target,
                history_sha256=digest([r.to_dict() for r in prefix]), pool_sha256=digest(keys), candidates=len(keys))
    if (problem.contract_id != contract or len(keys) != len(set(keys)) or len(keys) < 2
            or set(keys) & {digest(r.candidate) for r in prefix}
            or set(keys) != truth.keys() or any(digest(r.candidate) != key or not known(r) for key, r in truth.items())
            or any(str(meta[key]) != prior[key] for key in ('history_sha256', 'pool_sha256', 'initial_feasible'))):
        raise ValueError(f'Unverified archive for {condition}/{seed}/{initial_n}')
    rows, steps = [], []
    initial = endpoint(prefix, target)
    for arm in ARMS:
        candidates, history = list(designs), list(prefix)
        for step in (1, 2):
            index, prediction = choose(problem, history, candidates, seed, target, arm, step)
            candidate = candidates.pop(index)
            key = digest(candidate)
            if arm == 'A' and step == 1 and key != prior['timing_interval_candidate']:
                raise ValueError(f'Previous interval first choice differs: {condition}/{seed}/{initial_n}')
            # Policy never receives the sealed truth mapping.
            observed = truth[key]
            history.append(observed)
            steps.append(dict(meta, arm=arm, step=step, candidate_sha256=key,
                              candidate=json.dumps(candidate, sort_keys=True), **prediction,
                              actual_outcome=discovery_outcome(observed.to_dict()),
                              actual_feasible=observed.usable_feasible,
                              actual_feasible_Wh=observed.observation.objective.value if observed.usable_feasible else None,
                              best_Wh=endpoint(history, target)['best_Wh']))
        result = endpoint(history, target)
        rows.append(dict(meta, arm=arm, **result, initial_best_Wh=initial['best_Wh'],
                         initial_already_at_target=initial['first_target'] is not None,
                         first_feasible_added_call=added_call(result['first_feasible'], initial_n),
                         first_target_added_call=added_call(result['first_target'], initial_n)))
    return rows, steps


def added_call(position, initial_n):
    return None if position is None else max(0, position - initial_n)


def pairs(rows, steps, arms=ARMS, contrasts=CONTRASTS):
    choices = {(r['condition'], r['seed'], r['initial_n'], r['arm'], r['step']): r['candidate_sha256'] for r in steps}
    for offset in range(0, len(rows), len(arms)):
        results = {r['arm']: r for r in rows[offset:offset+len(arms)]}
        for left, right in contrasts:
            a, b = results[left], results[right]
            key = tuple(a[k] for k in ('condition', 'seed', 'initial_n'))
            x, y = a['best_Wh'], b['best_Wh']
            order = (x is None, x or 0.), (y is None, y or 0.)
            row = {k: a[k] for k in ('condition', 'seed', 'initial_n', 'initial_feasible', 'target_Wh')}
            row.update(contrast=f'{left}-{right}', terminal_order='win' if order[0] < order[1] else
                       'loss' if order[0] > order[1] else 'tie', energy_delta_Wh=x-y if x is not None and y is not None else None,
                       first_choice_changed=choices[(*key, left, 1)] != choices[(*key, right, 1)])
            for field in ('first_feasible_added_call', 'first_target_added_call'):
                row[field + '_delta_capped'] = (3 if a[field] is None else a[field]) - (3 if b[field] is None else b[field])
            for field in ('no_feasible', 'best_Wh', 'first_feasible', 'first_target'):
                row[left + '_' + field], row[right + '_' + field] = a[field], b[field]
            row['target_hit_delta'] = int(a['first_target'] is not None) - int(b['first_target'] is not None)
            row['no_feasible_delta'] = int(a['no_feasible']) - int(b['no_feasible'])
            yield row


def summaries(rows, paired, arms=ARMS, contrasts=CONTRASTS):
    for condition in sorted(TARGETS):
        for initial in (8, 16):
            for cohort in ('all', 'zero_feasible', 'already_feasible'):
                def included(row):
                    return (row['condition'] == condition and row['initial_n'] == initial
                            and (cohort == 'all' or (row['initial_feasible'] == 0) == (cohort == 'zero_feasible')))
                meta = dict(condition=condition, initial_n=initial, cohort=cohort)
                for arm in arms:
                    group = [r for r in rows if included(r) and r['arm'] == arm]
                    n = len(group)
                    yield dict(meta, arm=arm, n=n, no_feasible=sum(r['no_feasible'] for r in group),
                               no_feasible_rate=sum(r['no_feasible'] for r in group)/n if n else None,
                               first_feasible_by_one=sum(r['first_feasible_added_call'] in (0, 1) for r in group),
                               first_feasible_by_two=sum(not r['no_feasible'] for r in group),
                               at_target_initial=sum(r['initial_already_at_target'] for r in group),
                               at_target_by_two=sum(r['first_target'] is not None for r in group))
                for left, right in contrasts:
                    contrast = f'{left}-{right}'
                    group = [r for r in paired if included(r) and r['contrast'] == contrast]
                    n = len(group)
                    energy = [r['energy_delta_Wh'] for r in group if r['energy_delta_Wh'] is not None]
                    yield dict(meta, contrast=contrast, n=n, both_feasible=len(energy),
                               mean_both_feasible_delta_Wh=sum(energy)/len(energy) if energy else None,
                               changed_first=sum(r['first_choice_changed'] for r in group),
                               wins=sum(r['terminal_order'] == 'win' for r in group),
                               ties=sum(r['terminal_order'] == 'tie' for r in group),
                               losses=sum(r['terminal_order'] == 'loss' for r in group),
                               **{field: sum(r[field] for r in group)/n if n else None for field in (
                                   'target_hit_delta', 'no_feasible_delta', 'first_feasible_added_call_delta_capped',
                                   'first_target_added_call_delta_capped')})


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, default=Path('D:/LSBO'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, choices=range(1, 13), default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = monotonic()

    def progress(status, done, detail=None):
        state = dict(status=status, completed=done, total=96, elapsed_seconds=round(monotonic()-started, 1),
                     workers=args.workers, detail=detail)
        write_json(args.output/'progress.json', state)
        print(f"{status} {done}/96 | {state['elapsed_seconds']:.1f}s | {detail or ''}", flush=True)

    done = 0
    try:
        progress('validating_archives', done)
        with (ROOT/'results/aircraft-archived-prefix-audit/prefixes.csv').open(newline='', encoding='utf-8') as stream:
            prior = {(r['condition'], int(r['seed']), int(r['initial_n'])): r for r in csv.DictReader(stream)
                     if r['source'] == 'PR150' and r['panel'] == 'finite_completed' and r['status'] == 'paired'}
        tasks = []
        for source, condition, panel, seed, problem, prefix, designs, truth, _ in finite_roster(args.archives):
            if source != 'PR150':
                continue
            settings = {**problem.settings['scenario'], 'cell_current_limit_fraction': problem.current_fraction}
            tasks.append((condition, seed, (type(problem), settings, problem.contract_id), prefix, designs,
                          truth, prior[(condition, seed, len(prefix))]))
        if len(tasks) != 96 or len(prior) != 96:
            raise ValueError('Expected 96 previously diagnosed PR150 prefixes')
        completed = []
        progress('running', done)
        with (args.output/'completed.jsonl').open('w', encoding='utf-8') as journal:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed(pool.submit(replay, task) for task in tasks):
                    item = future.result()
                    journal.write(json.dumps(item, allow_nan=False) + '\n')
                    journal.flush()
                    completed.append(item)
                    done += 1
                    first = item[0][0]
                    progress('running', done, f"{first['condition']} seed={first['seed']} init={first['initial_n']}")
        completed.sort(key=lambda item: tuple(item[0][0][k] for k in ('condition', 'initial_n', 'seed')))
        rows = [row for item in completed for row in item[0]]
        steps = [row for item in completed for row in item[1]]
        paired = list(pairs(rows, steps))
        write_csv(args.output/'trajectories.csv', rows)
        write_csv(args.output/'steps.csv', steps)
        write_csv(args.output/'paired.csv', paired)
        write_csv(args.output/'summary.csv', list(summaries(rows, paired)))
        progress('complete', done)
    except Exception as exc:
        progress('failed', done, str(exc))
        raise


if __name__ == '__main__':
    main()
