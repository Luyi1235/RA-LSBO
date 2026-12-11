"""Audit finite archived panels and compare stop timing to matched signs."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from math import isfinite
import os
from pathlib import Path
from statistics import mean

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'

from aircraft_timing_information import supports_timing
from ra_lsbo.budget import digest
from ra_lsbo.experiments.simplified_aircraft.dualview_optimizer import ModelNumericalFailure
from run_aircraft_initial_budget import select
from run_aircraft_initial_feedback_diagnostic import archived_seed_panels, passes_structural_screen
from run_aircraft_initial_timing_diagnostic import completion_probabilities
from run_aircraft_initial_timing_validation import load_validation, validated_seed_panels
from run_aircraft_current_prefix_audit import load, PROFILES
from run_aircraft_risk_cold_start import discovery_outcome
import run_aircraft_timing_pool_audit as pool_audit
import run_aircraft_timing_nested_pool as nested
import run_aircraft_roster_energy_audit as energy_audit
from run_aircraft_external_full_budget import POOL_ARMS, UsableAircraft, read_ledger
from run_aircraft_timing_interval_value import candidate_roster, evidence_hashes, structural_margins
from ra_lsbo.partial_bo.problems import candidate_pool
from run_aircraft_timing_online import roster
from run_aircraft_timing_two_step_replay import SUPPLEMENT_SEALS, SUPPLEMENT_SHA

COMMITS = {
    'PR122': 'aac24f5a96a39ef26908ac21414382783e89dc73',
    'PR125': '4f1aad00e2570df5019d7e25212b1cbbaa0e95c6',
    'PR127': 'e23b1510e4638582b1766e51f57fbdd0b48137d5',
    'PR128': '9d59c38ea89d80b70d10d397c679335b04b6716e',
    'PR130': 'e75f7fb548678185cd15e9f623f7afb9687bb348',
    'PR135': '3b6141131ec790a829f5267f285910a7b0a6f077',
    'PR149': energy_audit.PR149_RESULT,
    'PR150': '44140fb6a8e3f03101dda564264222ce86698418',
}


def labeled(point_records):
    return {digest(record.candidate): record for record in point_records}


def known(record):
    outcome = discovery_outcome(record.to_dict())
    return outcome in ('abort', 'violation', 'usable') and (
        outcome != 'usable' or isfinite(record.observation.objective.value))


def timing_cohorts(root):
    for profile, folder in PROFILES.items():
        if profile.startswith('pr122'):
            _, (spec, problem, calls) = load(profile, root/'aircraft-initial-budget-ae4b9be')
            sizes = sorted({arm['initial'] for arm in spec['arms']})
            panels = archived_seed_panels(spec, calls, max(sizes))
            source = 'PR122'
        else:
            _, (spec, problem, calls) = load(profile, root/'pr146-pr135-input')
            sizes = spec['initial_sizes']
            panels = archived_seed_panels(spec, calls, max(sizes))
            source = 'PR135'
        condition = profile.split('-')[-1]
        for seed, history, panel in panels:
            accepted = [record for record in panel if passes_structural_screen(record)]
            for size in sizes:
                yield source, condition, 'heldout_screened', seed, problem, history[:size], [r.candidate for r in accepted], labeled(accepted), True
                if source == 'PR135':
                    first, heldout_designs = candidate_roster(problem, spec, seed)
                    seen = set(labeled(history[:size]))
                    records = [record for tag, (_, record, role) in calls.items()
                               if role == 'next' and tag.startswith(f'{seed}/{size}/')]
                    yield source, condition, 'online_first', seed, problem, history[:size], [c for c in first if digest(c) not in seen], labeled(records), False
                    raw_second = candidate_pool(problem, seed+3, spec['second_pool'],
                                                map(digest, first+heldout_designs))[0]
                    second = [point for point in raw_second if all(
                        margin <= 0 for margin in structural_margins(problem, point).values())]
                    feedback = [record for tag, (_, record, role) in calls.items()
                                if role == 'second' and tag.startswith(f'{seed}/{size}/')]
                    yield source, condition, 'online_second', seed, problem, history[:size], second, labeled(feedback), False
    folder = root/'aircraft-initial-timing-validation-e8c0158'/'headwind-confirm'
    spec, problem, calls = load_validation(folder, 'e8c0158996e53e68bfaa1390a17c35f057dd76cf')
    for seed, history, panel in validated_seed_panels(spec, problem, calls):
        accepted = [record for record in panel if passes_structural_screen(record)]
        for size in spec['initial']:
            yield 'PR125', 'headwind', 'heldout_screened', seed, problem, history[:size], [r.candidate for r in accepted], labeled(accepted), True


def completed_online(root):
    online = root/'ra-lsbo-pr129-input/results/aircraft-timing-online-863db9e'
    supplement = root/'ra-lsbo-pr129-input/results/aircraft-timing-pool-audit-d813572'
    expanded = root/'aircraft-timing-nested-pool-3f4993b'
    for profile in ('smoke', 'headwind-online'):
        spec, problem, units = pool_audit.load_archive(online/profile)
        initial_records = pool_audit.read_ledger(online/profile, problem.contract_id)
        protocol = pool_audit.plan(spec, problem, units)
        if pool_audit.file_hash(supplement/profile/'seal.json') != SUPPLEMENT_SEALS[profile]:
            raise ValueError('Wrong PR128 seal')
        calls = pool_audit.load_supplement(protocol, problem, supplement/profile, SUPPLEMENT_SHA)
        offset = 0
        for unit in units:
            panel, offset = pool_audit.reconcile(unit, problem, calls, offset)
            yield 'PR127', profile, 'online_screened_selected', unit.seed, problem, unit.history, unit.screened, unit.archived, False
            yield 'PR128', profile, 'online_screened_completed', unit.seed, problem, unit.history, unit.screened, labeled(panel), True
        if offset != len(calls):
            raise ValueError('Unused PR128 records')
        cold = {unit.seed for unit in units}
        for seed in set(spec['seeds']) - cold:
            _, designs = roster(problem, spec, seed)
            history = [initial_records[f'{seed}/initial/{i}'][1] for i in range(spec['initial_evaluations'])]
            yield 'PR127', profile, 'online_screened_initially_solved', seed, problem, history, designs, {}, False
        protocol, problem, units = nested.prepare(online/profile, supplement/profile)
        nested_sha = (expanded/'fixed_sha.txt').read_text(encoding='utf-8').split()[0]
        calls = pool_audit.load_supplement(protocol, problem, expanded/profile, nested_sha)
        offset = 0
        for unit in units:
            panel, offset = pool_audit.reconcile(unit, problem, calls, offset)
            yield 'PR130', profile, 'online_expanded_completed', unit.seed, problem, unit.history, unit.screened, labeled(panel), True
        if offset != len(calls):
            raise ValueError('Unused PR130 records')


def finite_roster(root):
    original = root/'RA-LSBO-pr149-confirm-results/results/aircraft-external-full-budget-confirmation-20261120-2393ff2'
    supplement = root/'RA-LSBO-pr150-results/results/aircraft-finite-roster-audit-20261121-df181f3'
    for condition in ('headwind', 'payload'):
        spec, cases = energy_audit.original_data(original, condition)
        problem = UsableAircraft(spec)
        directory = supplement/condition
        plan = energy_audit.audit_plan(spec, cases, 'df181f3b53bdf7af66b7b194f71353bf5a840c1f')
        if json.loads((directory/'plan.json').read_bytes()) != plan or json.loads((directory/'seal.json').read_bytes()) != evidence_hashes(directory):
            raise ValueError('Wrong PR150 plan or seal')
        extra = read_ledger(directory, plan['contract'])
        for case in cases:
            seed = case['seed']
            rows = read_ledger(original/condition/str(seed), problem.contract_id)
            history = [rows[f'initial/{i}'][1] for i in range(1, max(spec['initial_sizes'])+1)]
            selected = labeled(r for tag, (_, r, role) in rows.items()
                               if role == 'online' and tag.split('/')[1] in POOL_ARMS)
            ids = case['pool'].keys()
            completed = {**selected, **{key: extra[f'{seed}/{key}'][1] for key in ids - selected.keys()}}
            if completed.keys() != ids:
                raise ValueError('Wrong PR150 roster')
            for size in spec['initial_sizes']:
                designs = list(case['pool'].values())
                yield 'PR149', condition, 'finite_selected', seed, problem, history[:size], designs, selected, False
                yield 'PR150', condition, 'finite_completed', seed, problem, history[:size], designs, completed, True


def choose_pair(problem, history, designs, seed):
    methods = ('timing_sign', 'timing_interval')
    probabilities, stops = completion_probabilities(problem, history, designs, seed, methods)
    return {name: (digest(designs[index]), float(p[index]))
            for name, p in probabilities.items() for index in [select(designs, p)]}, stops


def compare(task):
    source, condition, panel, seed, problem, history, designs, records, replay = task
    problem_type, settings, contract = problem
    problem = problem_type(settings)
    if problem.contract_id != contract:
        raise ValueError('Worker problem identity changed')
    keys = [digest(point) for point in designs]
    if len(set(keys)) != len(keys) or set(keys) & labeled(history).keys():
        raise ValueError(f'Duplicate or previously observed candidate in {source}/{condition}/{seed}/{panel}')
    if records.keys() - set(keys) or any(digest(r.candidate) != key for key, r in records.items()):
        raise ValueError('Candidate identity mismatch')
    resolved = sum(known(record) for record in records.values())
    row = dict(history_sha256=digest([r.to_dict() for r in history]), pool_sha256=digest(keys),
               source=source, condition=condition, panel=panel, seed=seed, initial_n=len(history),
               initial_feasible=sum(r.usable_feasible for r in history),
               candidates=len(keys), archived=len(records), resolved=resolved,
               coverage=resolved/len(keys) if keys else None,
               pool_feasible=sum(r.usable_feasible for r in records.values()) if resolved == len(keys) else None,
               status='coverage_only')
    if not keys:
        return dict(row, status='empty_panel')
    if resolved != len(keys):
        return dict(row, status='incomplete_truth')
    if not replay:
        return row
    if not all(map(supports_timing, history)):
        return dict(row, status='unsupported_prefix_feedback')
    try:
        choices, stops = choose_pair(problem, history, designs, seed)
    except (ModelNumericalFailure, FloatingPointError) as error:
        return dict(row, status='numerical_failure', detail=str(error))
    # Neither fit has access to the records map. Join truth after both choices.
    row.update(status='paired', stops=stops, changed=choices['timing_sign'][0] != choices['timing_interval'][0])
    for name, (candidate_id, probability) in choices.items():
        label = records[candidate_id]
        row.update({name+'_candidate': candidate_id, name+'_probability': probability,
                    name+'_outcome': discovery_outcome(label.to_dict()), name+'_feasible': label.usable_feasible,
                    name+'_energy_Wh': label.observation.objective.value if label.usable_feasible else None})
    sign = row['timing_sign_feasible']
    interval = row['timing_interval_feasible']
    row['feasibility_delta'] = int(interval) - int(sign)
    row['energy_delta_Wh'] = row['timing_interval_energy_Wh'] - row['timing_sign_energy_Wh'] if sign and interval else None
    return row


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def group(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    for key, items in sorted(groups.items()):
        pairs = [r for r in items if r['status'] == 'paired']
        deltas = [r['energy_delta_Wh'] for r in pairs if r['energy_delta_Wh'] is not None]
        count = sum(r['candidates'] for r in items)
        yield dict(zip(keys, key), prefixes=len(items), complete_truth=sum(r['candidates'] > 0 and r['resolved'] == r['candidates'] for r in items),
                   candidates=count, resolved=sum(r['resolved'] for r in items),
                   coverage=sum(r['resolved'] for r in items)/count if count else None,
                   paired=len(pairs), with_stop=sum(r['stops'] > 0 for r in pairs),
                   changed=sum(r['changed'] for r in pairs), interval_only_feasible=sum(r['feasibility_delta'] == 1 for r in pairs),
                   sign_only_feasible=sum(r['feasibility_delta'] == -1 for r in pairs),
                   both_feasible=len(deltas), mean_interval_minus_sign_Wh=mean(deltas) if deltas else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, default=Path('D:/LSBO'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 13), default=12)
    parser.add_argument('--inventory-only', action='store_true')
    args = parser.parse_args()
    tasks = [*timing_cohorts(args.archives), *completed_online(args.archives), *finite_roster(args.archives)]
    tasks = [(source, condition, panel, seed, (type(problem), {
        **problem.settings['scenario'],
        'cell_current_limit_fraction': getattr(problem, 'current_fraction', 1.),
    }, problem.contract_id), history, designs, records, replay)
        for source, condition, panel, seed, problem, history, designs, records, replay in tasks]
    if args.inventory_only:
        tasks = [(*task[:-1], False) for task in tasks]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = list(workers.map(compare, tasks, chunksize=4))
    rows.sort(key=lambda r: (r['source'], r['condition'], r['panel'], r['seed'], r['initial_n']))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/'prefixes.csv', rows)
    keys = ['source', 'condition', 'panel', 'initial_n']
    write_csv(args.output/'coverage.csv', list(group(rows, keys)))
    write_csv(args.output/'by_initial_feasible.csv', list(group(rows, keys+['initial_feasible'])))
    (args.output/'provenance.json').write_bytes((json.dumps(dict(result_commits=COMMITS,
        workers=args.workers, new_aircraft_calls=0, new_rcaide_calls=0), indent=2)+'\n').encode())
    print(f'{len(rows)} prefix rows, {sum(r["status"] == "paired" for r in rows)} paired')


if __name__ == '__main__':
    main()
