"""Cross-check replay deliverables against the fixed result commits."""
import argparse
from collections import Counter
import csv
from io import StringIO
import json
import math
from pathlib import Path

from run import archive, FOCUS, RA, EXACT, ISOLATED, FORK, SEEDS


def records(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def paired_rows(workspace, source, step):
    return list(csv.DictReader(StringIO(archive(workspace, source, f'paired_{step}.csv').decode())))


def check_energy(workspace, selected):
    checks = 0
    for step in (48, 64, 96, 128):
        for source in range(3):
            if ((source == 0 or source == 1) and step == 96) or (source == 2 and step == 48):
                continue
            for row in paired_rows(workspace, source, step):
                seed, arm = int(row['seed']), row['arm']
                if arm not in ((RA,), (EXACT, ISOLATED), (RA, EXACT, FORK))[source]:
                    continue
                if (seed, arm, step) not in selected:
                    continue
                replay = selected[seed, arm, step]['best_feasible_Wh']
                archived = row.get('variant_best_Wh', row.get('best_Wh'))
                assert (not archived and not replay) or math.isclose(float(replay), float(archived), abs_tol=1e-8), (
                    seed, arm, step, replay, archived)
                checks += 1
    return checks


def verify(workspace, output):
    rows = records(output/'selected_steps.csv')
    selected = {(int(r['seed']), r['arm'], int(r['evaluation'])): r for r in rows}
    expected = {(s, RA, i) for s in SEEDS for i in range(33, 129)} | {
        (FOCUS, a, i) for a in (EXACT, ISOLATED, FORK) for i in range(33, 129)}
    assert len(rows) == len(selected) and set(selected) == expected
    mismatch_rows = records(output/'mismatches.csv')
    mismatch = {(int(r['seed']), r['arm'], int(r['evaluation'])) for r in mismatch_rows}
    assert mismatch == {k for k, r in selected.items() if r['match'] == 'False'}
    max_score_residual = 0.
    candidate_roles = Counter()
    for r in records(output/'seed130363_candidates.csv'):
        step = (FOCUS, r['arm'], int(r['evaluation']))
        s = selected[step]
        assert step not in mismatch
        assert abs(float(r['joint_score']) - float(r['reconstructed_score'])) < 2e-7
        candidate_roles[step, r['role']] += 1
        deltas = sum(float(value) for name, value in r.items() if name.startswith('delta_') and value)
        assert math.isclose(deltas, float(r['selected_minus_candidate']), abs_tol=2e-7)
        if r['evaluated_this_step'] == 'True':
            assert r['candidate_id'] == s['candidate_id'] and r['stall_actual_mps'] == s['stall_actual_mps']
        else:
            assert not r['stall_actual_mps']
    for k, row in selected.items():
        if row['replay_minus_archived_score']:
            max_score_residual = max(abs(float(row['replay_minus_archived_score'])), max_score_residual)
        if k[0] == FOCUS and row['p_stall']:
            for role in ['selected', *(f'top_{i}' for i in range(1, 6))]:
                assert candidate_roles[k, role] == 1, (k, role)
    result = dict(replay_steps=len(rows), mismatches=len(mismatch),
                  maximum_absolute_archived_score_residual=max_score_residual,
                  paired_checkpoint_energy_checks=check_energy(workspace, selected), new_rcaide_calls=0)
    for name in ('seed130363_timeline.pdf', 'seed130363_timeline.png', 'report.md'):
        assert (output/name).stat().st_size > 0
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[3])
    args = p.parse_args()
    print(json.dumps(verify(args.workspace, args.output), indent=2))
