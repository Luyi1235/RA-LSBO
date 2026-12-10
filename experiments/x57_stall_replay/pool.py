"""Capture the visited native pools without changing the frozen ranking policy."""
import inspect
import math
from textwrap import dedent


def install(native_module, slot, trace):
    source = dedent(inspect.getsource(slot.configure_native_search))
    marker = '    for before, after in changes.items():'
    assert source.count(marker) == 1
    source = source.replace(marker, '''    changes["    selected_branches = set()"] = (
        "    _capture_raw(self, candidates, scores)\\n    selected_branches = set()")
    changes["        acq = JointAcquisition(surrogate, mask, rep.latent(candidate.discrete), unit, active_only=True)"] = (
        "        _capture_start(self, candidate)\\n"
        "        acq = JointAcquisition(surrogate, mask, rep.latent(candidate.discrete), unit, active_only=True)")
''' + marker)
    hooks = 'globals_with_hooks = dict(original.__globals__, _branch_order=branch_order, _raw_scores=raw_scores,'
    assert source.count(hooks) == 1
    source = source.replace(hooks, hooks + '\n                              _capture_raw=_capture_raw, _capture_start=_capture_start,')
    marker = '        if not audit:\n            return\n        parts = acquisition_parts('
    assert source.count(marker) == 1
    source = source.replace(marker, '        _capture_final(native, candidates, scores, raw_count, surrogate, rep)\n' + marker)

    def capture_raw(native, candidates, scores):
        trace['raw'] = {native.space.key(candidates[int(i)]): rank
                        for rank, i in enumerate(slot.np.argsort(-scores), 1)}

    def capture_start(native, candidate):
        trace.setdefault('starts', set()).add(native.space.key(candidate))

    def capture_final(native, candidates, scores, raw_count, surrogate, rep):
        trace['final'] = (list(candidates), scores.copy(), raw_count, surrogate, rep)

    env = dict(vars(slot), _capture_raw=capture_raw, _capture_start=capture_start,
               _capture_final=capture_final)
    exec(compile(source, inspect.getfile(slot), 'exec'), env)
    native_module.configure_native_search = env['configure_native_search']


def describe(adapter, trace, candidate, proposal):
    import numpy as np
    import torch
    from ra_lsbo.risk_core.completion_refinement import LOG_MIN_COMPLETION

    points, scores, raw_count, surrogate, rep = trace['final']
    space = adapter.problem.space
    completion = surrogate.completion
    energy = surrogate.native.energy
    raw = surrogate.native.native
    assert raw.domain_model is None and raw.success_model is None
    key = space.key(candidate)
    order = sorted((i for i in range(len(points)) if math.isfinite(scores[i])),
                   key=lambda i: (-scores[i], i))
    selected = next(i for i in order if space.key(points[i]) == key)
    assert selected == order[0] and math.isclose(scores[selected], proposal['score'], abs_tol=1e-10)
    known = [o.result.constraints['stall_speed'] for o in adapter.optimizer.observations
             if o.result.solver_success and o.result.constraints.get('stall_speed') is not None
             and math.isfinite(o.result.constraints['stall_speed'])]
    with torch.no_grad():
        features = rep.features(points)
        normal = (features.unsqueeze(-2) - raw.offset) / raw.scale
        assert raw.improvement is not None
        parts = {'logEI': raw.improvement(normal).reshape(-1),
                 'log_energy': energy.log_probability(features).reshape(-1),
                 'log_completion': completion.log_probability(features).reshape(-1)}
        raw_completion = parts['log_completion'].exp()
        parts['log_completion'] = parts['log_completion'].clamp_min(LOG_MIN_COMPLETION)
        stall_mean = stall_sd = None
        for name in raw.required_constraints:
            if name not in raw.constraints:
                parts['log_' + name] = features.new_full((len(points),), math.log(.5))
                continue
            gp, threshold = raw.constraints[name]
            post = gp.posterior(normal)
            sd = post.variance.clamp_min(1e-12).sqrt()
            parts['log_' + name] = torch.special.log_ndtr((threshold - post.mean) / sd).reshape(-1)
            if name == 'stall_speed':
                assert len(gp.train_targets) == len(known)
                values = torch.tensor(known, dtype=torch.double)
                scale = values.std().clamp_min(1e-6)
                assert math.isclose(threshold, -float(values.mean()/scale), abs_tol=1e-10)
                stall_mean = (post.mean.reshape(-1) * scale + values.mean()).tolist()
                stall_sd = (sd.reshape(-1) * scale).tolist()
        reconstructed = sum(parts.values()).numpy()
        if not np.allclose(reconstructed[order], scores[order], atol=2e-7, rtol=0):
            raise ValueError(f'Acquisition factor reconstruction failed: {np.max(np.abs(reconstructed[order] - scores[order]))}')
        parts = {name: tensor.tolist() for name, tensor in parts.items()}
        raw_completion = raw_completion.tolist()
    branch = space.branch_key(candidate.discrete)
    roles = [('selected', selected)] + [(f'top_{rank}', i) for rank, i in enumerate(order[:5], 1)]
    alternative = next((i for i in order if space.branch_key(points[i].discrete) != branch), None)
    safer = next((i for i in order if parts['log_stall_speed'][i] > parts['log_stall_speed'][selected] + 1e-10), None)
    ranks = {i: rank for rank, i in enumerate(order, 1)}
    for role, index in [('other_configuration', alternative), ('higher_p_stall', safer)]:
        if index is not None:
            roles.append((role, index))
    results = []
    for role, i in roles:
        point = points[i]
        identity = space.key(point)
        delta = {name: values[selected] - values[i] for name, values in parts.items()}
        margin = float(scores[selected] - scores[i])
        results.append(dict(role=role, candidate_id=identity, configuration=point.discrete,
                            candidate=point.to_dict(), raw_rank=trace['raw'].get(identity),
                            local_start=identity in trace.get('starts', ()), local_generated=i >= raw_count,
                            final_rank=ranks[i], p_stall=math.exp(parts['log_stall_speed'][i]),
                            p_completion=raw_completion[i], p_energy=math.exp(parts['log_energy'][i]),
                            stall_pred_mps=None if stall_mean is None else stall_mean[i],
                            stall_sd_mps=None if stall_sd is None else stall_sd[i],
                            stall_gp_n=len(known) if stall_mean is not None else 0,
                            joint_score=float(scores[i]), reconstructed_score=float(reconstructed[i]),
                            selected_minus_candidate=margin,
                            largest_advantage=max(delta, key=delta.get) if margin > 1e-10 else None,
                            pivotal_factors=[name for name, value in delta.items() if value > margin + 1e-10],
                            **{name: values[i] for name, values in parts.items()},
                            **{'delta_' + name: value for name, value in delta.items()}))
    return results
