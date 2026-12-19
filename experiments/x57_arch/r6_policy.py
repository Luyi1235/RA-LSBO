"""Optional joint improvement on top of the unchanged R5 physical protocol."""
import math

import torch

from ra_lsbo.risk_core import joint
from ra_lsbo.risk_core.completion_refinement import LOG_MIN_COMPLETION, RiskWeightedRefinement
from ra_lsbo.risk_core.staged import shifted
from . import r4_policy
from .policies import require


def fit_history(history, key):
    """One likelihood factor per *settled warm forecast*, in that arm only."""
    events = {}
    for row in history:
        f = row["feedback"]
        forecast = row.get("proposal", {}).get("joint_forecast")
        if not forecast or f["completion"] is not True or f.get("stall_quarantine") or "power_chain_failure" in row:
            continue
        if row.get("score") is None or any(v is None or not math.isfinite(v) for v in f["constraints"].values()):
            continue
        a = joint.innovation(forecast["mean"], forecast["sd"], forecast["q"], row["score"], f["usable"])
        events.setdefault(key(row), []).append(a)
    return {k: (joint.coefficient(v), len(v)) for k, v in events.items()}


class JointRefinement(RiskWeightedRefinement):
    def __init__(self, native, completion, estimates):
        super().__init__(native, completion)
        self.estimates = estimates

    def components(self, x, *, score=False):
        raw, energy = self.native.native, self.native.energy
        z = (x - raw.offset) / raw.scale
        post = raw.model.posterior(z)
        mu = post.mean.squeeze(-1).squeeze(-1)
        sd = post.variance.squeeze(-1).squeeze(-1).clamp_min(1.e-12).sqrt()
        t = (raw.improvement.best_f - mu) / sd
        # R5 already includes arrival. Only conditional feasibility belongs here.
        pe, pg, bias, _, _ = energy.forecast(x)
        log_energy = shifted(pe, bias).squeeze(-1)
        margins = torch.zeros_like(log_energy)
        for name in raw.required_constraints:
            if name not in raw.constraints:
                margins = margins - math.log(2.)
                continue
            gp, threshold = raw.constraints[name]
            p = gp.posterior(z)
            a = (threshold - p.mean) / p.variance.clamp_min(1.e-12).sqrt()
            margins = margins + torch.special.log_ndtr(a).squeeze(-1).squeeze(-1)
        log_q = log_energy - shifted(pg, bias).squeeze(-1) + margins
        if energy.branch_only:
            ids = energy.router.index(z.reshape(-1, z.shape[-1])).reshape(t.shape)
            theta = torch.zeros_like(t)
            count = torch.zeros_like(ids)
            for k, (v, n) in self.estimates.items():
                theta = torch.where(ids == k, v, theta)
                count = torch.where(ids == k, n, count)
        else:
            v, n = self.estimates.get(0, (0., 0))
            theta, count = torch.full_like(t, v), torch.full_like(t, n, dtype=torch.long)
        factor = joint.log_factor(t, log_q, theta)
        if score:
            # Reuse the same marginal posteriors. The audit reconstructs each
            # original score separately, including both candidate pools.
            require(raw.domain_model is None and raw.success_model is None, "Unexpected native risk factor")
            reach = self.completion.log_probability(x).squeeze(-1).clamp_min(LOG_MIN_COMPLETION)
            return raw.improvement(z) + margins + log_energy + reach + factor
        return dict(mean=raw.mean + raw.std * mu, sd=raw.std * sd, q=log_q.clamp_max(0.).exp(),
                    theta=theta, n=count, log_factor=factor)

    def correction(self, x):
        if not self.estimates:
            return x[..., 0, 0] * 0.
        return self.components(x)["log_factor"]

    def log_acquisition(self, features):
        if not self.estimates:
            return super().log_acquisition(features)
        return self.components(features, score=True)


class Policy(r4_policy.Policy):
    ranking = None

    def cold_log_novelty(self, x):
        if self.missing is None:
            return x[..., 0] * 0.
        bounds, missing, router = self.missing
        normalized = (x - bounds[0]) / bounds[1]
        if router is None:
            return joint.unresolved_log_novelty(normalized, missing)
        return joint.unresolved_log_novelty(normalized, missing, query_groups=router.index(normalized),
                                            missing_groups=router.index(missing))

    def refinement(self, native, completion):
        self.ranking = JointRefinement(native, completion, self.estimates)
        return self.ranking


class Engine(r4_policy.Engine):
    def __init__(self, problem, seed, initial, folder, arm, excluded):
        super().__init__(problem, seed, initial, folder, arm, excluded)
        self.optimizer.risk_policy = Policy(problem.space, self.optimizer.settings.local_branches, arm)

    def _fit_energy(self, rep, bounds):
        energy = super()._fit_energy(rep, bounds)

        def group(row):
            if energy.branch_only:
                return energy.router.ids[rep.space.branch_key(row["candidate"]["discrete"])]
            return 0

        policy = self.optimizer.risk_policy
        policy.estimates = fit_history(self.history, group)
        policy.missing = None
        # Only a completed objective with an unobserved terminal constraint.
        # Do not turn dispatch stops or rejected power chains into margin data.
        missing = [o.candidate for o, r in zip(self.optimizer.observations, self.history)
                   if r["feedback"]["completion"] is True and r.get("score") is not None
                   and "power_chain_failure" not in r
                   and any(v is None for v in r["feedback"]["constraints"].values())]
        if missing:
            z = (rep.features(missing) - bounds[0]) / bounds[1]
            policy.missing = (bounds, z.detach(), energy.router if energy.branch_only else None)
        return energy

    def suggest(self, pos):
        policy = self.optimizer.risk_policy
        policy.ranking = None
        picked = super().suggest(pos)
        info = picked["proposal"]
        info["joint_forecast"] = None
        if policy.ranking is not None:
            point = self.problem.candidate_class(**picked["candidate"])
            with torch.no_grad():
                x = self.optimizer.representation.features([point]).unsqueeze(-2)
                forecast = {k: v.item() for k, v in policy.ranking.components(x).items()}
            term = policy.audit["final"]["effects"]["joint_dependence"]
            require(math.isclose(term["log_value"], forecast["log_factor"], abs_tol=1.e-7),
                    "Selected forecast differs from joint search")
            info["joint_forecast"] = forecast
        else:
            require("cold" in policy.audit, "Missing joint refinement")
        return picked


class Arm(r4_policy.Arm):
    implementation = Engine
