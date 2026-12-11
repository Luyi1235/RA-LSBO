"""Replay risk-aware EI on the sealed PR150 pools and join archived A/B/C."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from time import monotonic

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from audit_aircraft_archived_prefixes import COMMITS, finite_roster, known, write_csv
from experiments.aircraft_two_step_performance.run import added_call, endpoint, pairs, summaries, write_json
from experiments.aircraft_two_step_risk_ei.acquisition import choose
from ra_lsbo.budget import digest
from run_aircraft_native_risk_lsbo import ENERGY_TARGET_WH as TARGETS
from run_aircraft_risk_cold_start import discovery_outcome

OLD = ROOT/'results'/'aircraft-two-step-performance'
OLD_SHA = '0dc087390cef697f1d8c869c85ccab817a7af093'
DEFAULT_OUTPUT = ROOT.parent/'runs'/'aircraft-two-step-risk-ei'
NEW = ('single_ei', 'two_step_ei')
ARMS = ('A', 'B', 'C', *NEW)
CONTRASTS = (('single_ei', 'B'), ('two_step_ei', 'single_ei'), ('two_step_ei', 'A'))
KEYS = ('condition', 'seed', 'initial_n')


def key(row):
    return row['condition'], int(row['seed']), int(row['initial_n'])


def archive_groups(filename, n_per_prefix):
    groups = {}
    with (OLD/filename).open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            groups.setdefault(key(row), []).append(row)
    if len(groups) != 96 or any(len(group) != n_per_prefix for group in groups.values()):
        raise ValueError(f'Unexpected archive shape in {filename}')
    return groups


def convert(row, ints=(), floats=(), bools=()):
    changes = {}
    for name, transform in [(name, int) for name in ints] + [(name, float) for name in floats]:
        changes[name] = transform(row[name]) if row[name] != '' else None
    for name in bools:
        changes[name] = {'True': True, 'False': False}[row[name]]
    return dict(row, **changes)


def replay(task):
    condition, seed, identity, prefix, designs, truth, archived, archived_steps = task
    problem_type, settings, contract = identity
    problem = problem_type(settings)
    keys = [digest(point) for point in designs]
    initial_n = len(prefix)
    target = TARGETS[condition]
    meta = dict(condition=condition, seed=seed, initial_n=initial_n,
                initial_feasible=sum(r.usable_feasible for r in prefix), target_Wh=target,
                history_sha256=digest([r.to_dict() for r in prefix]), pool_sha256=digest(keys),
                candidates=len(keys), dataset_role='mechanism_development')
    if (problem.contract_id != contract or len(keys) != len(set(keys)) or len(keys) < 2
            or set(keys) & {digest(r.candidate) for r in prefix} or set(keys) != truth.keys()
            or any(digest(row.candidate) != k or not known(row) for k, row in truth.items())):
        raise ValueError(f'Unverified archive for {condition}/{seed}/{initial_n}')
    rows, steps = [], []
    initial = endpoint(prefix, target)
    for arm in ARMS:
        history = list(prefix)
        if arm not in NEW:
            old_row, = [row for row in archived if row['arm'] == arm]
            old_steps = sorted([row for row in archived_steps if row['arm'] == arm], key=lambda row: row['step'])
        candidates = list(designs)
        seen = set()
        for step in (1, 2):
            if arm in NEW:
                incumbent = endpoint(history, target)['best_Wh']
                index, prediction = choose(problem, history, candidates, seed, incumbent,
                                           lookahead=arm == 'two_step_ei' and step == 1)
                candidate = candidates.pop(index)
                candidate_id = digest(candidate)
            else:
                old_step = old_steps[step-1]
                candidate_id = old_step['candidate_sha256']
                candidate = json.loads(old_step['candidate'])
                if digest(candidate) != candidate_id or int(old_step['step']) != step:
                    raise ValueError('Archived decision does not match candidate identity or budget')
                prediction = {name: old_step[name] for name in ('p_complete', 'p_feasible_given_complete',
                              'p_energy_at_target', 'p_feasible_and_at_target', 'selection_score') if name in old_step}
            if candidate_id in seen:
                raise ValueError('Repeated candidate')
            seen.add(candidate_id)
            # No policy receives this truth map. Reveal only the selected observation.
            observed = truth[candidate_id]
            history.append(observed)
            result = dict(actual_outcome=discovery_outcome(observed.to_dict()), actual_feasible=observed.usable_feasible,
                          actual_feasible_Wh=observed.observation.objective.value if observed.usable_feasible else None,
                          best_Wh=endpoint(history, target)['best_Wh'])
            if arm not in NEW:
                prior = convert(old_step, ints=('step', 'initial_feasible'), floats=('actual_feasible_Wh', 'best_Wh'),
                                bools=('actual_feasible',))
                evidence = dict(result, history_sha256=meta['history_sha256'], pool_sha256=meta['pool_sha256'],
                                initial_feasible=meta['initial_feasible'])
                if any(prior[name] != value for name, value in evidence.items()):
                    raise ValueError('Archived step feedback mismatch')
            steps.append(dict(meta, arm=arm, step=step, candidate_sha256=candidate_id,
                              candidate=json.dumps(candidate, sort_keys=True), **prediction, **result))
        result = endpoint(history, target)
        row = dict(meta, arm=arm, **result, initial_best_Wh=initial['best_Wh'],
                   initial_already_at_target=initial['first_target'] is not None,
                   first_feasible_added_call=added_call(result['first_feasible'], initial_n),
                   first_target_added_call=added_call(result['first_target'], initial_n))
        if arm not in NEW:
            prior = convert(old_row, ints=('first_target', 'first_feasible', 'first_target_added_call',
                                          'first_feasible_added_call', 'initial_feasible'),
                            floats=('best_Wh', 'initial_best_Wh', 'target_Wh'),
                            bools=('no_feasible', 'initial_already_at_target'))
            if any(prior[name] != value for name, value in row.items() if name in prior and name not in KEYS + ('candidates',)):
                raise ValueError('Archived trajectory endpoint mismatch')
        rows.append(row)
    return rows, steps


def export_results(output, completed):
    completed.sort(key=lambda item: key(item[0][0]))
    rows = [row for item in completed for row in item[0]]
    steps = [row for item in completed for row in item[1]]
    paired = [dict(row, dataset_role='mechanism_development') for row in pairs(rows, steps, ARMS, CONTRASTS)]
    groups = list(summaries(rows, paired, ARMS, CONTRASTS))
    for group in groups:
        group['dataset_role'] = 'mechanism_development'
        if 'arm' not in group:
            continue
        matched = [row for row in rows if all(row[field] == group[field] for field in ('condition', 'initial_n', 'arm'))
                   and (group['cohort'] == 'all' or (row['initial_feasible'] == 0) == (group['cohort'] == 'zero_feasible'))]
        best = [row['best_Wh'] for row in matched if row['best_Wh'] is not None]
        group.update(terminal_feasible_n=len(best), mean_terminal_feasible_Wh=mean(best) if best else None,
                     median_terminal_feasible_Wh=median(best) if best else None,
                     newly_feasible_by_one=sum(row['first_feasible_added_call'] == 1 for row in matched),
                     newly_feasible_by_two=sum(row['first_feasible_added_call'] in (1, 2) for row in matched))
    write_csv(output/'trajectories.csv', rows)
    write_csv(output/'steps.csv', steps)
    write_csv(output/'paired.csv', paired)
    write_csv(output/'summary.csv', groups)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, default=Path('D:/LSBO'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 13), default=12)
    args = parser.parse_args()
    output = args.output or DEFAULT_OUTPUT
    if args.output is None and output.exists():
        output = output.with_name(output.name + '-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    output.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    done = 0

    def progress(status, detail=None):
        state = dict(status=status, completed=done, total=96, elapsed_seconds=round(monotonic()-started, 1),
                     workers=args.workers, detail=detail)
        write_json(output/'progress.json', state)
        print(f"{status} {done}/96 | {state['elapsed_seconds']:.1f}s | {detail or ''}", flush=True)

    try:
        progress('validating_archives', str(output))
        archived = archive_groups('trajectories.csv', 3)
        archived_steps = archive_groups('steps.csv', 6)
        tasks = []
        for source, condition, _, seed, problem, prefix, designs, truth, _ in finite_roster(args.archives):
            if source != 'PR150':
                continue
            settings = {**problem.settings['scenario'], 'cell_current_limit_fraction': problem.current_fraction}
            prefix_key = condition, seed, len(prefix)
            tasks.append((condition, seed, (type(problem), settings, problem.contract_id), prefix, designs,
                          truth, archived[prefix_key], archived_steps[prefix_key]))
        if len(tasks) != 96 or len({(task[0], task[1], len(task[3])) for task in tasks}) != 96:
            raise ValueError('Expected 96 distinct PR150 prefixes')
        write_json(output/'provenance.json', dict(dataset_role='mechanism_development', archive_code=OLD_SHA,
                   archive_results={name: COMMITS[name] for name in ('PR149', 'PR150')}, workers=args.workers,
                   old_arms=list(ARMS[:3]), new_arms=list(NEW), evaluations_per_arm=2, report_targets_Wh=TARGETS,
                   new_aircraft_calls=0, new_rcaide_calls=0))
        progress('running')
        completed = []
        with (output/'completed.jsonl').open('w', encoding='utf-8') as journal:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed(pool.submit(replay, task) for task in tasks):
                    item = future.result()
                    journal.write(json.dumps(item, allow_nan=False) + '\n')
                    journal.flush()
                    completed.append(item)
                    done += 1
                    condition, seed, initial_n = key(item[0][0])
                    progress('running', f'{condition} seed={seed} init={initial_n}')
        export_results(output, completed)
        progress('complete')
    except Exception as exc:
        progress('failed', str(exc))
        raise


if __name__ == '__main__':
    main()
