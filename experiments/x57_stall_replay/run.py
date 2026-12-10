"""Offline replay of archived X-57 selection decisions. Run directly in PyCharm."""
import argparse
from functools import partial
from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime
import gzip
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys

from pool import install, describe

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

ROOT = Path(__file__).resolve().parents[2]
RA = 'ra_lsbo_energy_interval'
EXACT = 'no_partial_energy'
ISOLATED = 'no_cross_branch_completion'
FORK = 'partial_energy_until_64'
FOCUS = 130363
SEEDS = (104729, FOCUS, 155921, 196613, 230003, 262147)
SOURCES = (
    ('fca0e5748b498bf40863374bd5318846ae784a13', 'x57-formal320-fresh-20261130-140519', 'x57-five-methods'),
    ('2033b3923ed6174e4c64ef3d107b32e0a5e29134', 'x57-formal320-risk-ablation-20261204-200744', 'x57-formal320-risk-ablation'),
    ('9f7a3b30c286a6286c5a3a9e726ddb14d7ff0e7e', 'x57-formal320-energy-prefix-64-to-128', 'x57-formal320-energy-prefix'),
)


def git(workspace, *args):
    executable = os.environ.get('GIT_EXE') or shutil.which('git') or str(
        Path.home()/'.dsh/profiles/desktop/node_modules/@dsh-ops/bash-win32-x64/ucrt64/bin/git.exe')
    return subprocess.check_output([executable, '-C', str(workspace), *args])


def archive(workspace, source, filename):
    sha, directory, _ = SOURCES[source]
    return git(workspace/'x57-cold-start', 'show', f'{sha}:results/{directory}/{filename}')


def ledger(workspace, source, seed):
    data = gzip.decompress(archive(workspace, source, f'calls_{seed}.jsonl.gz'))
    return [row for line in data.splitlines() if (row := json.loads(line))['event'] == 'settled']


def history_for(seed, arm, main, extra):
    parent = [r for r in main if r['arm'] in (RA, 'shared')]
    if arm == RA:
        rows = parent
    else:
        prefix = 64 if arm == FORK else 32
        rows = [r for r in parent if r['evaluation'] <= prefix] + [r for r in extra if r['arm'] == arm]
    rows = sorted((r for r in rows if r['evaluation'] <= 128), key=lambda r: r['evaluation'])
    assert [r['evaluation'] for r in rows] == list(range(1, 129)), (seed, arm)
    assert all(r['charged'] and r['seed'] == seed for r in rows)
    return rows


def truth(row):
    feedback = row['feedback']
    stall = feedback['constraints'].get('stall_speed')
    if feedback['constraint_kinds'].get('stall_speed') != 'exact':
        return None
    speed = (row['worker_result'].get('metrics') or {})['stall_speed_mps']
    if not math.isclose(stall, speed - 31.4, abs_tol=1e-10):
        raise ValueError(f'Physical stall margin disagrees for {row["candidate_id"]}')
    return stall


def best_after(best, row):
    if row['feedback']['usable']:
        return min(best, row['feedback']['objective_Wh'])
    return best


def replay(workspace, output, plans, source, seed, arm, rows, through):
    label = f'{seed}-{arm}'
    scratch = output/'scratch'/label
    scratch.mkdir(parents=True)
    base = workspace/SOURCES[source][2]
    head = git(base, 'rev-parse', 'HEAD').decode().strip()
    if head != plans[source]['code_sha'] or git(base, 'status', '--porcelain', '--untracked-files=no'):
        raise ValueError(f'Frozen checkout missing or modified: {base} @ {plans[source]["code_sha"]}')
    sys.path.insert(0, str(base))
    import torch
    from experiments.x57_five_method_paper import run as formal
    from ra_lsbo import x57_formal_native as native, x57_native_slot as slot
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    trace = {}
    install(native, slot, trace)
    if arm == FORK:
        from experiments.x57_formal320_energy_prefix.run import ForkNative
        adapter_class = ForkNative
    else:
        adapter_class = native.FormalNative
    with (scratch/'worker.log').open('w', encoding='utf-8') as log, redirect_stdout(log), redirect_stderr(log):
        problem, _, environment, overlay = formal.prepare(scratch, argparse.Namespace(workspace=workspace),
                                                          formal.launcher_module())
        assert problem.allow_mda is False
        assert problem.contract_id == plans[source]['contract_id'] == plans[0]['contract_id']
        assert formal.digest(environment) == formal.digest(plans[0]['environment'])
        assert formal.digest(environment) == formal.digest(plans[source].get('environment', environment))
        assert overlay == plans[0]['worker_overlay_sha256']
        adapter = adapter_class(problem, RA if arm == FORK else arm, seed, rows[:32], scratch/'optimizer')
        best = math.inf
        exact_known = 0
        for row in rows[:32]:
            best = best_after(best, row)
            exact_known += truth(row) is not None
        steps, detailed, mismatches = [], [], []
        stream = (scratch/'decisions.jsonl').open('w', encoding='utf-8', buffering=1)
        with stream:
            for row in rows[32:through]:
                step = row['evaluation']
                trace.clear()
                adapter.optimizer.settings.use_prior = step < plans[0]['mean_switch_evaluation']
                point, phase, proposal = adapter.ask()
                identity = problem.space.key(point)
                match = identity == row['candidate_id'] and phase == row['phase']
                common = dict(seed=seed, arm=arm, evaluation=step, candidate_id=row['candidate_id'],
                              replay_candidate_id=identity, phase=row['phase'], replay_phase=phase,
                              hash_match=identity == row['candidate_id'], match=match,
                              prior_mismatches=len(mismatches), stall_exact_known_n=exact_known,
                              archived_joint_score=row['proposal'].get('score'))
                pool = describe(adapter, trace, point, proposal) if match and 'final' in trace else []
                if not match:
                    mismatches.append(common.copy())
                    adapter.pending = (row['candidate_id'], row['phase'])
                selected = pool[0] if pool else {}
                # Save the forecast and actual ranking before associating current feedback.
                stream.write(json.dumps(dict(common, pool=pool), allow_nan=False) + '\n')
                actual = truth(row)
                best = best_after(best, row)
                exact_known += actual is not None
                actuals = dict(stall_actual_mps=actual, completion_actual=row['feedback']['completion'],
                               usable_actual=row['feedback']['usable'], outcome=row['feedback']['outcome'],
                               best_feasible_Wh=None if best == math.inf else best)
                step_row = {**selected, **common, **actuals,
                            'raw_pool_n': len(trace.get('raw', {})) if pool else None,
                            'final_pool_n': len(trace['final'][0]) if pool else None,
                            'other_configuration_gap': next((r['selected_minus_candidate'] for r in pool
                                                             if r['role'] == 'other_configuration'), None),
                            'higher_p_stall_gap': next((r['selected_minus_candidate'] for r in pool
                                                         if r['role'] == 'higher_p_stall'), None)}
                if selected and common['archived_joint_score'] is not None:
                    step_row['replay_minus_archived_score'] = selected['joint_score'] - common['archived_joint_score']
                steps.append(step_row)
                if seed == FOCUS:
                    for entry in pool:
                        evaluated = entry['candidate_id'] == row['candidate_id']
                        detailed.append(dict(seed=seed, arm=arm, evaluation=step, **entry,
                                             evaluated_this_step=evaluated,
                                             stall_actual_mps=actual if evaluated else None))
                adapter.tell(dict(row, arm=adapter.arm))
                if step == 33 or step % 8 == 0:
                    print(f'{label}: replayed {step}/{through}, mismatches={len(mismatches)}',
                          file=sys.__stdout__, flush=True)
    return steps, detailed, mismatches


def csv_write(path, rows, fallback=()):
    keys = list(dict.fromkeys([*fallback, *(key for row in rows for key in row)]))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                          for k, v in row.items()} for row in rows)


def replay_track(workspace, output, plans, through, track):
    return replay(workspace, output, plans, *track, through)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=ROOT.parent)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 13), default=12)
    parser.add_argument('--through', type=int, choices=range(33, 129), default=128)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    output = (args.output or workspace/'runs'/f'x57-stall-replay-{datetime.now():%Y%m%d-%H%M%S}').resolve()
    output.mkdir(parents=True)
    plans = [json.loads(archive(workspace, i, 'run_plan.json')) for i in range(len(SOURCES))]
    for plan in plans:
        assert tuple(plan['seeds']) == SEEDS and plan['distance_nmi'] == 47.5
        assert plan['terminal_energy_cap_Wh'] == 47000 and plan['target_Wh'] == 47500
    campaign = []
    primary = {seed: ledger(workspace, 0, seed) for seed in SEEDS}
    for seed in SEEDS:
        campaign.append((0, seed, RA, history_for(seed, RA, primary[seed], [])))
    ablation = ledger(workspace, 1, FOCUS)
    for arm in (EXACT, ISOLATED):
        campaign.append((1, FOCUS, arm, history_for(FOCUS, arm, primary[FOCUS], ablation)))
    campaign.append((2, FOCUS, FORK, history_for(FOCUS, FORK, primary[FOCUS], ledger(workspace, 2, FOCUS))))
    (output/'provenance.json').write_text(json.dumps(dict(
        result_commits=[x[0] for x in SOURCES], frozen_code_commits=[p['code_sha'] for p in plans],
        diagnostic_code_commit=git(ROOT, 'rev-parse', 'HEAD').decode().strip(),
        interpreter=sys.executable, through=args.through, new_rcaide_calls=0,
        workers=min(args.workers, len(campaign)), trajectories=[list(r[1:3]) for r in campaign]), indent=2))
    print(f'Output {output}. Replaying {len(campaign)} tracks with at most {args.workers} single-thread workers.', flush=True)
    steps, detailed, mismatches = [], [], []
    task = partial(replay_track, workspace, output, plans, args.through)
    with multiprocessing.get_context('spawn').Pool(min(args.workers, len(campaign)), maxtasksperchild=1) as workers:
        for step_rows, candidate_rows, mismatched_rows in workers.imap_unordered(task, campaign):
            steps += step_rows
            detailed += candidate_rows
            mismatches += mismatched_rows
    for rows in (steps, detailed, mismatches):
        rows.sort(key=lambda r: (r['seed'], r['arm'], r['evaluation']))
    focus = set(range(33, 65)) | {68, 69, 96, 120, 128}
    csv_write(output/'selected_steps.csv', steps)
    csv_write(output/'seed130363_focus.csv', [r for r in steps if r['seed'] == FOCUS and r['evaluation'] in focus])
    csv_write(output/'seed130363_candidates.csv', detailed)
    csv_write(output/'mismatches.csv', mismatches, ('seed', 'arm', 'evaluation'))
    from report import export
    export(output, steps, detailed, mismatches, args.through)
    print(f'Completed {len(steps)} steps, {len(mismatches)} mismatches, 0 new RCAIDE evaluations.', flush=True)


if __name__ == '__main__':
    main()


