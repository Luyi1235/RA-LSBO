"""Archive-only replay of the effect of the first stop's energy observation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from functools import partial
import csv
import json
import os
from pathlib import Path
import sys
from time import monotonic

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from aircraft_timing_energy_value import energy_evidence
from audit_aircraft_archived_prefixes import COMMITS, finite_roster, known, write_csv
from experiments.aircraft_abort_energy_lookahead.observation import energy_at_elapsed, fantasy_bounds, phase_schedule
from experiments.aircraft_two_step_performance.run import added_call, endpoint, pairs, summaries, write_json
from experiments.aircraft_two_step_risk_ei.acquisition import choose
from experiments.aircraft_two_step_risk_ei.run import key
from ra_lsbo.budget import digest
from ra_lsbo.risk_core.observations import OutputObservation
from run_aircraft_native_risk_lsbo import ENERGY_TARGET_WH as TARGETS
from run_aircraft_risk_cold_start import discovery_outcome
from run_aircraft_risk_timing_replay import timing_feedback

BASE = 'c654859292e54ac5178875e97298ff5632cf9ec8'
DEFAULT_OUTPUT = ROOT.parent/'runs'/'aircraft-abort-energy-lookahead'
ARCHIVE = ROOT/'results'/'aircraft-two-step-risk-ei'
OLD_ARMS = ('single_ei', 'two_step_ei')
UPDATED = 'two_step_abort_energy'
ARMS = (*OLD_ARMS, UPDATED)
CONTRASTS = (('two_step_ei', 'single_ei'), (UPDATED, 'two_step_ei'), (UPDATED, 'single_ei'))


def read_groups(name):
    grouped = {}
    with (ARCHIVE/name).open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['arm'] in OLD_ARMS:
                grouped.setdefault(key(row), {})[row['arm'], int(row['step'])] = row
    if len(grouped) != 96 or any(len(rows) != 4 for rows in grouped.values()):
        raise ValueError('Expected all archived decisions for both reference arms')
    return grouped


def legal_bound(record):
    evidence = energy_evidence(record)
    return evidence[0].lower if evidence is not None and evidence[0].kind == 'interval' else None


def verified_lower(problem, record):
    bound = legal_bound(record)
    if bound is None:
        return None
    timing_feedback(record.to_dict(), problem.settings, use_interval=True, allow_hidden_reserve_stop=True)
    elapsed = record.diagnostics['trace'][-1]['elapsed_s']
    computed = energy_at_elapsed(*phase_schedule(problem, record.candidate), elapsed)
    error = float(abs(bound - computed))
    if error > 1e-6:
        raise ValueError(f'Archived stop energy differs from phase integral by {error:.9g} Wh')
    return error


def observed_fields(record):
    return dict(outcome=discovery_outcome(record.to_dict()), feasible=record.usable_feasible,
                feasible_Wh=record.observation.objective.value if record.usable_feasible else None)


def mask_bound(record):
    missing = OutputObservation('missing', record.observation.objective.evidence_id, reason='stop_timing_only')
    return replace(record, observation=replace(record.observation, objective=missing))


def diagnose(problem, prefix, pool, truth, seed, incumbent, meta, arm, old):
    first_id = old[arm, 1]['candidate_sha256']
    first = truth[first_id]
    bound = legal_bound(first)
    row = dict(meta, arm=arm, first_candidate_sha256=first_id, first_outcome=discovery_outcome(first.to_dict()),
               lower_Wh=bound, bound_available=bound is not None,
               analysis_status='paired' if bound is not None else 'no_bound')
    if bound is None:
        return row
    candidates = [candidate for candidate in pool if digest(candidate) != first_id]
    choices = [choose(problem, [*prefix, record], candidates, seed, incumbent, lookahead=False)
               for record in (mask_bound(first), first)]
    ids = [digest(candidates[index]) for index, _ in choices]
    if ids[1] != old[arm, 2]['candidate_sha256']:
        raise ValueError('Full feedback failed to reproduce the archived second decision')
    for label, candidate_id, (_, prediction) in zip(('timing', 'timing_energy'), ids, choices):
        score = prediction['immediate_score']
        row.update({f'{label}_candidate_sha256': candidate_id, f'{label}_p_usable': prediction['p_usable'],
                    f'{label}_predicted_EI_Wh': score if incumbent is not None else None,
                    **{f'{label}_{field}': value for field, value in observed_fields(truth[candidate_id]).items()}})
    a, b = row['timing_feasible_Wh'], row['timing_energy_feasible_Wh']
    row.update(second_changed=ids[0] != ids[1], feasible_delta=int(b is not None)-int(a is not None),
               actual_second_delta_Wh=b-a if a is not None and b is not None else None,
               predicted_EI_delta_Wh=choices[1][1]['immediate_score']-choices[0][1]['immediate_score']
               if incumbent is not None else None)
    return row


def process(task, audit_only):
    condition, seed, contract, constructor, spec, prefix, candidates, truth, archived = task
    problem = constructor(spec)
    keys = [digest(candidate) for candidate in candidates]
    target = TARGETS[condition]
    meta = dict(condition=condition, seed=seed, initial_n=len(prefix),
                initial_feasible=sum(record.usable_feasible for record in prefix), target_Wh=target,
                history_sha256=digest([record.to_dict() for record in prefix]), pool_sha256=digest(keys),
                candidates=len(keys), dataset_role='mechanism_development')
    if (problem.contract_id != contract or len(keys) != len(set(keys)) or truth.keys() != set(keys)
            or set(keys) & {digest(record.candidate) for record in prefix}
            or any(digest(record.candidate) != k or not known(record) for k, record in truth.items())
            or any(row['history_sha256'] != meta['history_sha256'] or row['pool_sha256'] != meta['pool_sha256']
                   for row in archived.values())):
        raise ValueError('Archive identity mismatch')
    initial = endpoint(prefix, target)
    if audit_only:
        errors = [verified_lower(problem, r) for r in truth.values()]
        initial_errors = [verified_lower(problem, r) for r in prefix]
        errors = [error for error in errors if error is not None]
        pool_row = dict(meta, aborts=sum(discovery_outcome(r.to_dict()) == 'abort' for r in truth.values()),
                        valid_bounds=len(errors), prefix_bounds=sum(error is not None for error in initial_errors),
                        max_formula_error_Wh=max(errors, default=None))
        diagnostics = [diagnose(problem, prefix, candidates, truth, seed, initial['best_Wh'], meta, arm, archived)
                       for arm in OLD_ARMS]
        return pool_row, diagnostics
    return replay_policies(problem, prefix, candidates, truth, seed, meta, archived, initial)


def replay_policies(problem, prefix, candidates, truth, seed, meta, archived, initial):
    target = meta['target_Wh']
    rows, steps = [], []
    estimate_bounds = partial(fantasy_bounds, problem)
    for arm in ARMS:
        history = list(prefix)
        remaining = list(candidates)
        seen = set()
        for step in (1, 2):
            if arm == UPDATED:
                incumbent = endpoint(history, target)['best_Wh']
                index, prediction = choose(problem, history, remaining, seed, incumbent, lookahead=step == 1,
                                           abort_bounds=estimate_bounds if step == 1 else None)
                candidate_id = digest(remaining.pop(index))
            else:
                old = archived[arm, step]
                candidate_id = old['candidate_sha256']
                prediction = {name: old[name] for name in ('incumbent_before_Wh', 'p_complete',
                              'p_feasible_given_completion', 'selection_score', 'immediate_score', 'score_units')}
            if candidate_id in seen:
                raise ValueError('Repeated candidate')
            seen.add(candidate_id)
            record = truth[candidate_id]
            history.append(record)
            result = observed_fields(record)
            best = endpoint(history, target)['best_Wh']
            if arm != UPDATED and (old['actual_outcome'] != result['outcome'] or
                                  old['actual_feasible'] != str(result['feasible']) or
                                  old['actual_feasible_Wh'] != (str(result['feasible_Wh']) if result['feasible'] else '') or
                                  old['best_Wh'] != (str(best) if best is not None else '')):
                raise ValueError('Reference outcome mismatch')
            steps.append(dict(meta, arm=arm, step=step, candidate_sha256=candidate_id,
                              candidate=json.dumps(record.candidate, sort_keys=True), **prediction, **result,
                              observed_lower_Wh=legal_bound(record), best_Wh=best))
        result = endpoint(history, target)
        rows.append(dict(meta, arm=arm, **result, initial_best_Wh=initial['best_Wh'],
                         initial_already_at_target=initial['first_target'] is not None,
                         first_feasible_added_call=added_call(result['first_feasible'], len(prefix)),
                         first_target_added_call=added_call(result['first_target'], len(prefix))))
    return rows, steps


def export(output, batches, audit_only):
    if audit_only:
        roster = [row for row, _ in batches]
        audit = [row for _, rows in batches for row in rows]
        write_csv(output/'candidate_coverage.csv', roster)
        write_csv(output/'stop_feedback_audit.csv', audit)
        write_csv(output/'stop_feedback_with_bound.csv', [row for row in audit if row['bound_available']])
        return
    rows = [row for group, _ in batches for row in group]
    steps = [row for _, group in batches for row in group]
    comparison = list(pairs(rows, steps, ARMS, CONTRASTS))
    choices = {(key(row), row['arm'], row['step']): row['candidate_sha256'] for row in steps}
    for row in comparison:
        left, right = row['contrast'].split('-')
        row['second_choice_changed'] = choices[key(row), left, 2] != choices[key(row), right, 2]
        row['dataset_role'] = 'mechanism_development'
    groups = list(summaries(rows, comparison, ARMS, CONTRASTS))
    for group in groups:
        group['dataset_role'] = 'mechanism_development'
        if 'contrast' in group:
            matching = [row for row in comparison if all(row[f] == group[f] for f in ('condition', 'initial_n', 'contrast'))
                        and (group['cohort'] == 'all' or (row['initial_feasible'] == 0) == (group['cohort'] == 'zero_feasible'))]
            group['changed_second'] = sum(row['second_choice_changed'] for row in matching)
            group['no_feasible_delta_total'] = sum(row['no_feasible_delta'] for row in matching)
    write_csv(output/'trajectories.csv', rows)
    write_csv(output/'steps.csv', steps)
    write_csv(output/'paired.csv', comparison)
    write_csv(output/'summary.csv', groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, default=Path('D:/LSBO'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 13), default=12)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    output = args.output or DEFAULT_OUTPUT.with_name(DEFAULT_OUTPUT.name + ('-audit' if args.audit_only else ''))
    if args.output is None and output.exists():
        output = output.with_name(output.name + '-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    output.mkdir(parents=True)
    start = monotonic()
    done = 0

    def progress(status, detail=None):
        seconds = round(monotonic()-start, 1)
        write_json(output/'progress.json', dict(status=status, completed=done, total=96,
                   elapsed_seconds=seconds, workers=args.workers, detail=detail))
        print(f'{status} {done}/96 | {seconds}s | {detail or ""}', flush=True)

    try:
        progress('validating_archives', str(output))
        archive = read_groups('steps.csv')
        tasks = []
        for source, condition, _, seed, problem, prefix, candidates, truth, _ in finite_roster(args.archives):
            if source == 'PR150':
                spec = {**problem.settings['scenario'], 'cell_current_limit_fraction': problem.current_fraction}
                tasks.append((condition, seed, problem.contract_id, type(problem), spec, prefix, candidates,
                              truth, archive[condition, seed, len(prefix)]))
        if len(tasks) != 96 or len({(t[0], t[1], len(t[5])) for t in tasks}) != 96:
            raise ValueError('Expected 96 distinct PR150 prefixes')
        write_json(output/'provenance.json', dict(base_commit=BASE, archive_commits={p: COMMITS[p] for p in ('PR149', 'PR150')},
                   audit_only=args.audit_only, workers=args.workers, new_aircraft_calls=0, new_rcaide_calls=0,
                   dataset_role='mechanism_development'))
        batches = []
        progress('running')
        with (output/'completed.jsonl').open('w', encoding='utf-8') as journal:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(process, task, args.audit_only): (task[0], task[1], len(task[5])) for task in tasks}
                for future in as_completed(futures):
                    identity = futures[future]
                    batch = future.result()
                    journal.write(json.dumps([identity, batch], allow_nan=False) + '\n')
                    journal.flush()
                    batches.append((identity, batch))
                    done += 1
                    progress('running', f'{identity[0]} seed={identity[1]} init={identity[2]}')
        export(output, [batch for _, batch in sorted(batches)], args.audit_only)
        progress('complete')
    except Exception as error:
        progress('failed', str(error))
        raise


if __name__ == '__main__':
    main()
