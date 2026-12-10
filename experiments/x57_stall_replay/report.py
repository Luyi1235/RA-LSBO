"""Summarize the observed decisions and their alternatives."""
from collections import Counter, defaultdict
import math
from statistics import mean

from run import csv_write, FOCUS, RA


def scored(rows):
    return [r for r in rows if r['match'] and r.get('p_stall') is not None]


def report_plot(output, groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = ('#176864', '#AF5528', '#5449A0', '#4277AD')
    labels = {'no_partial_energy': 'Exact energy only',
              'no_cross_branch_completion': 'Branch-only completion',
              'partial_energy_until_64': 'Partial energy through 64', RA: 'Full RA-LSBO'}
    arms = [RA] + sorted(a for s, a in groups if s == FOCUS and a != RA)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.3), sharex=True, layout='constrained')
    for arm, color in zip(arms, colors):
        path = groups[FOCUS, arm]
        x = [r['evaluation'] for r in path]
        axes[0].plot(x, [r.get('p_stall') for r in path], color=color, label=labels[arm], lw=1.15)
        axes[1].scatter(x, [r['stall_actual_mps'] for r in path], color=color, s=10, alpha=.7)
        axes[2].step(x, [r['best_feasible_Wh'] for r in path], where='post', color=color, lw=1.2)
    for ax, ylabel in zip(axes, ('Predicted stall feasibility', 'Measured stall margin (m/s)', 'Best feasible energy (Wh)')):
        ax.set_ylabel(ylabel)
        for step in (64, 96):
            if step <= max(x):
                ax.axvline(step, color='#B9BDCA', lw=.8)
        ax.grid(axis='y', alpha=.18)
    axes[0].axhline(.5, color='.5', ls=':', lw=.9)
    axes[0].set_ylim(-.03, 1.03)
    axes[0].legend(loc='upper center', bbox_to_anchor=(.5, 1.34), ncol=2, frameon=False, fontsize=9)
    axes[1].axhline(0, color='.5', ls=':', lw=.9)
    axes[2].set_xlabel('Cumulative evaluation')
    fig.suptitle('X-57 stall constraint and optimization history | Seed 130363')
    for ext in ('pdf', 'png'):
        fig.savefig(output/f'seed130363_timeline.{ext}', dpi=220)
    plt.close(fig)


def export(output, steps, candidates, mismatches, through):
    groups = defaultdict(list)
    for row in steps:
        groups[row['seed'], row['arm']].append(row)
    phases = []
    for (seed, arm), path in groups.items():
        for start, stop in ((33, 64), (65, 96), (97, 128)):
            batch = [r for r in path if start <= r['evaluation'] <= stop]
            if not batch:
                continue
            matched = scored(batch)
            risks = [r for r in matched if r['p_stall'] < .5]
            violations = [r for r in matched if (r['stall_actual_mps'] or 0) > 0]
            phases.append(dict(seed=seed, arm=arm, start=start, end=batch[-1]['evaluation'],
                               replay_n=len(batch), hash_matches=sum(r['hash_match'] for r in batch),
                               scored_n=len(matched), known_stall_n=sum(r['stall_actual_mps'] is not None for r in matched),
                               stall_violations=len(violations), predicted_below_half=len(risks),
                               predicted_below_half_and_violated=sum(r in risks for r in violations),
                               first_predicted_below_half=risks[0]['evaluation'] if risks else None,
                               mean_p_stall=mean(r['p_stall'] for r in matched) if matched else None,
                               other_configuration_n=sum(r['other_configuration_gap'] is not None for r in matched),
                               other_configuration_competitive_n=sum(r['other_configuration_gap'] is not None and
                                   r['other_configuration_gap'] <= math.log(2) for r in matched),
                               higher_p_stall_n=sum(r['higher_p_stall_gap'] is not None for r in matched),
                               higher_p_stall_competitive_n=sum(r['higher_p_stall_gap'] is not None and
                                   r['higher_p_stall_gap'] <= math.log(2) for r in matched),
                               best_feasible_Wh=batch[-1]['best_feasible_Wh']))
    csv_write(output/'stage_by_seed.csv', phases)
    report_plot(output, groups)
    residuals = [abs(r['replay_minus_archived_score']) for r in steps if 'replay_minus_archived_score' in r]
    report = ['# X-57 stall constraint and joint ranking replay', '',
              f'{len(steps)} replay steps through evaluation {through}. '
              f'{len(mismatches)} candidate or phase mismatches. 0 new RCAIDE calls.', '',
              'Six formal seeds were replayed under full RA-LSBO. Seed 130363 was also replayed under both '
              'specified ablations and the exact-energy switch after evaluation 64.', '',
              'Stall margin is stall speed minus 31.4 m/s. Positive values violate the constraint. '
              'The GP mean and standard deviation are reported in m/s. The complete archive outcomes determine '
              'the best feasible energy. Decision explanations use matching proposals and phases.', '',
              'A competitive alternative has at least half the selected joint acquisition (log gap ≤ ln 2). '
              'This is a descriptive cutoff. A factor is pivotal in a pair when removing that term alone '
              'would give the alternative a higher score, with the candidate pool held fixed. '
              'Several factors can be pivotal together. The raw rank precedes local optimization. '
              '`local_start` identifies points used to launch a fixed-branch search. '
              '`local_generated` identifies candidates added by that search.', '',
              f'Maximum absolute replay-minus-archive score difference was {max(residuals, default=0):.3g}.', '',
              '## Seed 130363', '',
              '| Policy | First p(stall feasible) < 0.5 | First measured violation | Risky selected points | '
              'Competitive other configuration at risky steps | Competitive higher stall feasibility at risky steps | '
              'Pivotal factors versus higher stall feasibility |',
              '|---|---:|---:|---:|---:|---:|---|']
    for (seed, arm), path in groups.items():
        if seed != FOCUS:
            continue
        matches = scored(path)
        risks = [r for r in matches if r['p_stall'] < .5]
        violations = [r for r in matches if (r['stall_actual_mps'] or 0) > 0]
        indexes = {r['evaluation'] for r in risks}
        alternatives = [r for r in candidates if r['arm'] == arm and r['evaluation'] in indexes]
        other = [r for r in alternatives if r['role'] == 'other_configuration' and r['selected_minus_candidate'] <= math.log(2)]
        safer = [r for r in alternatives if r['role'] == 'higher_p_stall' and r['selected_minus_candidate'] <= math.log(2)]
        factors = Counter(f for r in safer for f in r['pivotal_factors'])
        report.append(f'| {arm} | {risks[0]["evaluation"] if risks else "—"} | '
                      f'{violations[0]["evaluation"] if violations else "—"} | {len(risks)} | {len(other)} | '
                      f'{len(safer)} | {", ".join(f"{k} ({v})" for k,v in factors.most_common()) or "—"} |')
    report += ['', '## Focus comparisons', '',
               'The table compares the selected score against the highest-scoring candidate with higher '
               'stall feasibility in the same final pool.', '',
               '| Policy | Evaluation | Selected stall probability | Measured margin (m/s) | '
               'Alternative stall probability | Log score gap | Largest advantage | Pivotal terms |',
               '|---|---:|---:|---:|---:|---:|---|---|']
    selected = {(r['arm'], r['evaluation']): r for r in steps if r['seed'] == FOCUS}
    for r in candidates:
        if r['evaluation'] not in {33, 48, 64, 68, 69, 96, 120, 128} or r['role'] != 'higher_p_stall':
            continue
        a = selected[r['arm'], r['evaluation']]
        actual = '—' if a['stall_actual_mps'] is None else f'{a["stall_actual_mps"]:.3f}'
        report.append(f'| {r["arm"]} | {r["evaluation"]} | {a["p_stall"]:.3f} | {actual} | '
                      f'{r["p_stall"]:.3f} | {r["selected_minus_candidate"]:.4g} | '
                      f'{r["largest_advantage"] or "—"} | {", ".join(r["pivotal_factors"]) or "—"} |')
    report += ['', 'The candidate table includes all top-five entries and both requested alternatives wherever available. '
               'Measured outcomes are attached only to the evaluated design.', '']
    (output/'report.md').write_text('\n'.join(report), encoding='utf-8')
