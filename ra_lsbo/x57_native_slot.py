"""Instrument the frozen optimizer at its raw-pool and final-ranking boundaries."""

import inspect
from types import FunctionType, MethodType
from textwrap import dedent

import numpy as np
import torch


def acquisition_parts(surrogate, features, analytical):
    completion = getattr(surrogate, "completion", None)
    engineering = surrogate.native if completion is not None else surrogate
    energy = getattr(engineering, "energy", None)
    raw = engineering.native if energy is not None else engineering
    with torch.no_grad():
        augmented = features.unsqueeze(-2)
        normalized = (augmented - raw.offset) / raw.scale
        n = len(features)
        objective = (raw.improvement(normalized).reshape(-1).tolist()
                     if raw.improvement is not None else [None] * n)
        probabilities = {name: [1.] * n for name in analytical}
        for name in raw.required_constraints:
            pair = raw.constraints.get(name)
            if pair is None:
                probabilities[name] = [.5] * n
            else:
                model, threshold = pair
                post = model.posterior(normalized)
                z = (threshold - post.mean) / post.variance.clamp_min(1e-12).sqrt()
                probabilities[name] = torch.special.ndtr(z).reshape(-1).tolist()
        if energy is not None:
            probabilities["usable_energy"] = energy.log_probability(features).exp().reshape(-1).tolist()
        p_complete = [None] * n
        if completion is not None:
            arrival = getattr(completion, "log_arrival_probability", completion.log_probability)
            p_complete = arrival(features).exp().reshape(-1).tolist()
        scores = surrogate.score(features).reshape(-1)
    return [{"log_expected_improvement": objective[i],
             "expected_improvement_normalized": None if objective[i] is None else float(np.exp(objective[i])),
             "p_complete": p_complete[i],
             "engineering_probabilities": {name: values[i] for name, values in probabilities.items()},
             "joint_log_score": float(scores[i]) if np.isfinite(scores[i]) else None}
            for i in range(n)]


def ordered_branches(candidates, scores, space, centers, quota, reserve):
    leaders = {}
    for index in np.argsort(-scores):
        index = int(index)
        key = space.branch_key(candidates[index].discrete)
        leaders.setdefault(key, index)
    order = list(leaders)
    selected = order[:quota]
    if reserve and selected and all(key in centers for key in selected):
        outsider = next((key for key in order if key not in centers
                         and np.isfinite(scores[leaders[key]])), None)
        if outsider is not None:
            selected[-1] = outsider
    # Keep the unselected tail for parity with the native stopping rule.
    return [leaders[key] for key in selected + [key for key in order if key not in selected]]


def posterior_screen(native, candidates, scores, surrogate, rep, *, screen_after):
    original = int(np.argmax(np.where(np.isfinite(scores), scores, -np.inf)))
    if len(native.observations) < screen_after:
        return original, {"mode": "joint_score_only"}
    # The two audited marginals are evaluated on the actual final pool.
    # Reuse the frozen joint ranking among designs passing both medians.
    engineering = surrogate.native
    energy = getattr(engineering, "energy", None)
    raw = engineering.native if energy is not None else engineering
    stall = raw.constraints.get("stall_speed")
    if energy is None or stall is None:
        return original, {"mode": "missing_screen_model"}
    with torch.no_grad():
        x = rep.features(candidates)
        energy_ok = (energy.log_probability(x).reshape(-1) >= np.log(0.5)).numpy()
        model, threshold = stall
        post = model.posterior(((x - raw.offset) / raw.scale).unsqueeze(-2))
        stall_ok = (post.mean.reshape(-1) <= threshold).numpy()
    mask = np.isfinite(scores) & energy_ok & stall_ok
    selected = int(np.argmax(np.where(mask, scores, -np.inf))) if mask.any() else original
    return selected, {"mode": "posterior_median_screen", "passing": int(mask.sum()),
                      "original_candidate": native.space.key(candidates[original]),
                      "changed": original != selected}


def transport_trend(observations, rep):
    """Prior for negative payload per kWh. Re-estimate using *only* revealed objectives.

    Give the frozen Surrogate a temporary head. Keep the encoder, latent training,
    observation scales, and learned representation owned by the optimizer intact.
    """
    from types import SimpleNamespace
    exact=[o for o in observations if o.result.has_objective()]
    ref=np.median([o.candidate.continuous["payload_kg"]/(-o.result.objective) for o in exact])
    if not np.isfinite(ref) or ref<=0.:
        raise ValueError("Missing positive mission energy")
    j,v=next((j,v) for j,v in enumerate(rep.space.continuous) if v.name=="payload_kg")
    lo,hi=v.bounds
    n=rep.features([exact[0].candidate]).shape[-1]
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        head=torch.nn.Sequential(torch.nn.Linear(n,1)).double()
        head[0].weight.zero_()
        head[0].weight[0,j]=-(hi-lo)/ref
        head[0].bias.fill_(-lo/ref)
    model=SimpleNamespace(encode=rep.model.encode,performance=head)
    return SimpleNamespace(space=rep.space,version=rep.version,features=rep.features,
                           model=model,grammar=rep.grammar,performance_fitted=True,y_mean=0.,y_std=1.)


def configure_native_search(optimizer, *, reserve, joint_final=False, audit=False, force_weighted=False, screen_after=None, final_audit=None):
    """Adapt only the pinned method; do not patch the physical module or other arms."""
    original = type(optimizer).propose
    source = dedent(inspect.getsource(original))
    changes = {
        "if elites and self.solver_failures >= 2:":
            "if elites and self.solver_failures >= 2 and not _force_weighted():",
        "and self.rng.random() < self.settings.exploration_probability:":
            "and not _force_weighted() and self.rng.random() < self.settings.exploration_probability:",
        "for index in np.argsort(-scores):":
            "for index in _branch_order(self, candidates, scores, centers, surrogate, rep):",
        '    screening = {\'mode\': \'disabled\'}':
            '    _raw_scores(self, candidates, scores, raw_pool_count, surrogate, rep)\n'
            '    screening = {\'mode\': \'disabled\'}',
        '    if self.settings.screen_solver_risk:\n        index, screening = select_candidate':
            '    if _joint_final():\n'
            '        index = int(np.argmax(np.where(np.isfinite(scores), scores, -np.inf)))\n'
            '        screening = {"mode": "joint_score_only"}\n'
            '        challenger = {"mode": "joint_score_only"}\n'
            '    elif self.settings.screen_solver_risk:\n        index, screening = select_candidate',
    }
    # Apply the optional recovery region before scoring. Rebuild pool keys
    # for local deduplication and constrain the acquisition optimizer too.
    for mark, insert in (
        ("    raw_pool_count = len(candidates)",
         "    support = getattr(self, 'support_search', None)\n"
         "    if support is not None:\n"
         "        candidates = support.pool(self, candidates)\n"
         "        if support.boxes:\n"
         "            structured_count = len(candidates)\n"
         "            candidate_keys = {self.space.key(c) for c in candidates}\n"
         "            target = None\n"),
        ("        local_bounds = torch.tensor(np.stack([lb, ub]), dtype=torch.double)",
         "        if support is not None:\n"
         "            lb, ub = support.bounds(self.space, candidate, active, lb, ub)\n")):
        changes[mark] = insert + mark
    if screen_after is not None:
        key = '    if self.settings.screen_solver_risk:\n        index, screening = select_candidate'
        changes[key] = changes[key].replace(
            'index = int(np.argmax(np.where(np.isfinite(scores), scores, -np.inf)))',
            'index, audit_screen = _posterior_screen(self, candidates, scores, surrogate, rep)')
        changes[key] = changes[key].replace('screening = {"mode": "joint_score_only"}', 'screening = audit_screen')
    for before, after in changes.items():
        if source.count(before) != 1:
            raise ValueError("Frozen native propose layout differs from the audited hook")
        source = source.replace(before, after, 1)
    trace = {}

    def branch_order(native, candidates, scores, centers, surrogate, rep):
        if getattr(native, "risk_policy", None) is not None and trace.get("weighted"):
            def selected(s):
                n = native.settings.local_branches
                order = ordered_branches(candidates, s, native.space, centers, n, reserve)
                return [native.space.branch_key(candidates[j].discrete) for j in order[:n]]
            native.risk_policy.performance("raw", candidates, scores, surrogate, rep, selected)
        if not trace.get("weighted", False) and not audit:
            return np.argsort(-scores)
        order = ordered_branches(candidates, scores, native.space, centers, native.settings.local_branches,
                                 reserve and trace.get("weighted", False))
        if audit:
            trace["raw_rank_order"] = [native.space.key(candidates[int(i)]) for i in np.argsort(-scores)]
            trace["local_branch_keys"] = [
                native.space.branch_key(candidates[i].discrete) for i in order[:native.settings.local_branches]]
            trace["elite_branch_keys"] = list(centers)
        return order

    def raw_scores(native, candidates, scores, raw_count, surrogate, rep):
        if getattr(native, "risk_policy", None) is not None and trace.get("weighted"):
            native.risk_policy.performance("final", candidates, scores, surrogate, rep)
            native.risk_policy.audit["local_added"] = len(candidates)-raw_count
        if final_audit is not None:
            final_audit(candidates, scores, surrogate, rep)
        if not audit:
            return
        parts = acquisition_parts(surrogate, rep.features(candidates), native.problem.analytical_constraints)
        trace["pool"] = [{"candidate_id": native.space.key(point), "discrete": point.discrete,
                          "from_local_search": i >= raw_count,
                          "joint_log_score": float(scores[i]) if np.isfinite(scores[i]) else None}
                         for i, point in enumerate(candidates)]
        trace["parts"] = {point["candidate_id"]: value for point, value in zip(trace["pool"], parts)}

    def fit_native(*args, **kwargs):
        factory = original.__globals__["Surrogate"]
        if getattr(optimizer,"transport_prior",False):
            args=list(args)
            args[1]=transport_trend(args[0],args[1])
            args[5]=True
        policy = getattr(optimizer, "risk_policy", None)
        objective = getattr(policy, "fit_objective", None)
        if objective is not None:
            # Give this constructor a private fitter. No global mutation and no
            # redundant ARD fit. Every named constraint keeps its original GP.
            init = factory.__init__
            fit_gp = init.__globals__["fit_gp"]

            def fit(x, target, steps, mean_module=None, name="objective"):
                if name == "objective":
                    return objective(x, target)
                return fit_gp(x, target, steps, mean_module, name=name)

            scoped = FunctionType(init.__code__, dict(init.__globals__, fit_gp=fit),
                                  init.__name__, init.__defaults__, init.__closure__)
            factory = type("ObjectiveSurrogate", (factory,), {"__init__":scoped})
            args = list(args)
            args[5] = False
        priors = tuple(getattr(policy, "priors", {})) + tuple(getattr(policy, "local_margins", ()))
        if not priors:
            return factory(*args, **kwargs)
        # Temporarily omit only the default independent GPs replaced in with_energy.
        # The third positional argument remains the full list for incumbent eligibility.
        required = args[2]
        cheap = tuple(kwargs["analytical_constraints"])
        if not set(priors).issubset(set(required)-set(cheap)):
            raise ValueError("A residual prior must replace a modeled engineering factor")
        kwargs["analytical_constraints"] = cheap + tuple(priors)
        raw = factory(*args, **kwargs)
        raw.required_constraints = tuple(k for k in required if k not in cheap)
        return raw

    globals_with_hooks = dict(original.__globals__, _branch_order=branch_order, _raw_scores=raw_scores,
                              Surrogate=fit_native,
                              _joint_final=lambda: joint_final and trace.get("weighted", False),
                              _force_weighted=lambda: force_weighted and trace.get("has_refinement", False))
    if screen_after is not None:
        from functools import partial
        globals_with_hooks["_posterior_screen"] = partial(posterior_screen, screen_after=screen_after)
    namespace = {}
    exec(compile(source, inspect.getfile(original), "exec"), globals_with_hooks, namespace)
    adapted = namespace["propose"]

    def propose(native, phase, *, refine_surrogate=None):
        trace.clear()
        trace["has_refinement"] = refine_surrogate is not None

        def capture(surrogate, rep):
            result = refine_surrogate(surrogate, rep)
            trace["weighted"] = getattr(result, "completion", None) is not None
            return result

        support = getattr(native, "support_search", None)
        if support is not None:
            support.audit = {}
        point, info = adapted(native, phase, refine_surrogate=capture if refine_surrogate else None)
        if support is not None and support.audit:
            support.verify(native.space, point)
            info["support_search"] = support.audit
        if audit:
            info["native_trace"] = {k: v for k, v in trace.items() if k != "parts"}
            info["acquisition_components"] = trace.get("parts", {}).get(native.space.key(point))
        return point, info

    optimizer.propose = MethodType(propose, optimizer)
