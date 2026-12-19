"""X-57 energy risk from a verified cruise prefix and the remaining discharge."""
from dataclasses import asdict
from math import fsum, isclose

import numpy as np
import torch

from .risk_core.mixed_gp import MixedGPSettings, MixedObservationGP
from .risk_core.observations import OutputObservation, finite
from .x57_energy_stop import CAP_WH, DISPATCH_WH, MISSION_SEGMENTS, STATUS, prefix_energy, verified_stop

N_CRUISE = MISSION_SEGMENTS.index("cruise") + 1
CRUISE_SETTINGS = MixedGPSettings(prior_mean=.81, signal_variance=.08**2, exact_noise=1e-4,
                                   stable_tail_moments=True, max_sweeps=120)
REMAINING_SETTINGS = MixedGPSettings(prior_mean=.15, signal_variance=.04**2, exact_noise=1e-4,
                                      stable_tail_moments=True, max_sweeps=120)


def hierarchical_kernel(*args, **kwargs):
    from .x57_cold_risk import _kernel
    return _kernel(*args, **kwargs)


def evidence(row, mask_stop=False):
    identity = f"{row['evaluation']}:{row['candidate_id']}"
    feedback, raw = row["feedback"], row["worker_result"]
    metrics = raw.get("metrics") or {}
    cap = row.get("dispatch_cap_Wh",CAP_WH)
    if cap not in (CAP_WH, DISPATCH_WH) or (raw.get("status")==STATUS and
            metrics.get("dispatch_cap_Wh",CAP_WH)!=cap):
        raise ValueError("Inconsistent energy response budget")
    complete = feedback["completion"] is True
    kind = feedback["outcome"]
    reason = "unverified_mission_contract"
    if ((metrics.get("mission_profile") or {}).get("cruise_distance_nmi") == 47.5
            and metrics.get("usable_terminal_energy_Wh") == CAP_WH and metrics.get("mda_evaluated") is True):
        _, prefix = prefix_energy(metrics.get("mission_solver_segments", ()))
        reason = "cruise_not_verified"
        if len(prefix) >= N_CRUISE and (complete or kind == "numerical_nonconvergence"
                                      or (kind == STATUS and verified_stop(raw) is not None)):
            cruise = fsum(segment["terminal_energy_Wh"] for segment in prefix[:N_CRUISE])
            remaining = fsum(segment["terminal_energy_Wh"] for segment in prefix[N_CRUISE:])
            if complete:
                constraint = feedback["constraints"].get("usable_energy")
                if (len(prefix) == len(MISSION_SEGMENTS) and finite(constraint)
                        and isclose(cruise+remaining, cap*(1.+constraint), rel_tol=0., abs_tol=1e-5)):
                    return (OutputObservation("exact", identity+":cruise", value=cruise/CAP_WH),
                            OutputObservation("exact", identity+":remaining", value=remaining/CAP_WH))
                reason = "terminal_decomposition_not_verified"
            else:
                cruise_obs = (OutputObservation("missing", identity+":cruise", reason="masked_stop_response")
                              if mask_stop else OutputObservation("exact", identity+":cruise", value=cruise/CAP_WH))
                remaining_obs = (OutputObservation("interval", identity+":remaining", lower=remaining/CAP_WH)
                                 if remaining > 0. else OutputObservation("missing", identity+":remaining",
                                                                          reason="no_verified_post_cruise_discharge"))
                return cruise_obs, remaining_obs
    return tuple(OutputObservation("missing", f"{identity}:{name}", reason=reason) for name in ("cruise", "remaining"))


class HierarchicalGP(MixedObservationGP):
    branch_only = False

    def __init__(self, *args, axes=0, subspace=(), **kwargs):
        self.axes = axes
        self.subspace = subspace
        super().__init__(*args, **kwargs)

    def _kernel(self, left, right):
        return self.settings.signal_variance * hierarchical_kernel(torch.from_numpy(left), torch.from_numpy(right), self.settings.length_scale,
                                                                     self.branch_only, axes=self.axes, subspace=self.subspace).numpy()


class BranchCruiseGP(HierarchicalGP):
    branch_only = True


class BranchRemainingGP(MixedObservationGP):
    def _kernel(self, left, right):
        # Last coordinate is a categorical tag used only to zero off-block terms.
        same = left[:, -1, None] == right[None, :, -1]
        return super()._kernel(left[:, :-1], right[:, :-1]) * same


class Component:
    def __init__(self, x, observations, seed, settings, hierarchy=False, branch_only=False, *, axes=0, subspace=()):
        self.branch_only = branch_only
        self.settings = settings
        self.hierarchy = hierarchy
        model_type = HierarchicalGP if hierarchy else MixedObservationGP
        if branch_only:
            model_type = BranchCruiseGP if hierarchy else BranchRemainingGP
        self.axes = axes
        self.subspace = subspace
        options = dict(axes=axes,subspace=subspace) if hierarchy else {}
        self.model = model_type(x.numpy(), observations, seed, settings, **options)
        model = self.model
        if not model.diagnostics["converged"]:
            raise FloatingPointError("Remaining energy EP did not converge")
        self.exact, self.intervals = torch.from_numpy(model.exact_x), torch.from_numpy(model.interval_x)
        if len(self.exact):
            self.exact_factor = torch.from_numpy(np.tril(model._exact_factor[0]))
            self.alpha = torch.from_numpy(model._exact_alpha)
            self.exact_to_interval = self.kernel(self.exact, self.intervals)
        if len(self.intervals):
            self.interval_factor = torch.from_numpy(np.tril(model._interval_factor[0]))
            self.shift = torch.from_numpy(model._posterior_mean - model._interval_base_mean)
            self.covariance = torch.from_numpy(model._posterior_covariance)

    def kernel(self, x, y):
        if self.hierarchy:
            return self.settings.signal_variance * hierarchical_kernel(x, y, self.settings.length_scale, self.branch_only, axes=self.axes, subspace=self.subspace)
        if self.branch_only:
            same = x[..., -1, None] == y[..., -1]
            x, y = x[..., :-1], y[..., :-1]
        # Use the fit's Matérn metric for both query-to-training and EP cross terms.
        scale = x.new_tensor(self.settings.length_scale)
        radius = 5.**.5 * torch.linalg.vector_norm((x.unsqueeze(-2) - y) / scale, dim=-1)
        cov = self.settings.signal_variance * (1. + radius + radius.square()/3.) * torch.exp(-radius)
        return cov * same if self.branch_only else cov

    def moments(self, x):
        mean = x.new_full(x.shape[:-1], self.settings.prior_mean)
        variance = x.new_full(x.shape[:-1], self.settings.signal_variance)
        if len(self.exact):
            cross = self.kernel(x, self.exact)
            weights = torch.cholesky_solve(cross.unsqueeze(-1), self.exact_factor).squeeze(-1)
            mean = mean + cross @ self.alpha
            variance = variance - (cross * weights).sum(-1)
        if len(self.intervals):
            cross = self.kernel(x, self.intervals)
            if len(self.exact):
                cross = cross - weights @ self.exact_to_interval
            projection = torch.cholesky_solve(cross.unsqueeze(-1), self.interval_factor).squeeze(-1)
            mean = mean + projection @ self.shift
            variance = variance - (projection * cross).sum(-1) + ((projection @ self.covariance) * projection).sum(-1)
        return mean, variance.clamp_min(1e-14)


class ResponseEnergyPosterior:
    def __init__(self, rep, candidates, history, seed, bounds, *, hierarchy=True, mask_stop=False,
                 complete_only=False, branch_only=False):
        if branch_only and not hierarchy:
            raise ValueError("Branch identity requires grammar tags")
        self.branch_only = branch_only
        self.complete_only = complete_only
        self.offset, self.scale = bounds
        self.hierarchy = hierarchy
        self.mask_stop = mask_stop
        caps = {row.get("dispatch_cap_Wh",CAP_WH) for row in history}
        if len(caps)!=1 or not caps.issubset({DISPATCH_WH,CAP_WH}):
            raise ValueError("Mixed dispatch budgets")
        self.threshold = caps.pop()/CAP_WH
        self.evidence = []
        for row in history:
            if complete_only and row["feedback"]["completion"] is not True:
                identity = f"{row['evaluation']}:{row['candidate_id']}"
                pair = tuple(OutputObservation("missing", identity+":"+name, reason="complete_only")
                             for name in ("cruise","remaining"))
            else:
                pair = evidence(row, mask_stop)
            self.evidence.append(pair)
        self.partial_cruise = sum(obs[0].kind == "exact" and row["feedback"]["completion"] is not True
                                  for obs, row in zip(self.evidence, history))
        self.missing_reasons = {}
        for pair in self.evidence:
            for obs in pair:
                if obs.reason:
                    self.missing_reasons[obs.reason] = self.missing_reasons.get(obs.reason, 0) + 1
        inputs = (rep.features(candidates) - self.offset) / self.scale
        if hierarchy:
            # Same ordinal/layout/branch terms and relaxed-candidate grammar projection as the completion head.
            space = rep.space
            configurations = space.configurations()
            self.n_continuous = len(space.continuous)
            self.grammar = torch.cat((torch.as_tensor(np.stack([space.mask(d) for d in configurations])),
                                      torch.stack([rep.latent(d) for d in configurations])), dim=-1)
            from .x57_cold_sampling import risk_coordinates
            indices = {space.branch_key(d): i for i, d in enumerate(configurations)}
            self.metadata = torch.tensor([risk_coordinates(d, i) for i, d in enumerate(configurations)],
                                         dtype=torch.double)
            tags = self.metadata[[indices[space.branch_key(c.discrete)] for c in candidates]]
            cruise_inputs = torch.cat((inputs, tags), dim=-1)
        else:
            cruise_inputs = inputs
        cruise, remaining = zip(*self.evidence)
        axes = getattr(rep, "cruise_axes", 0) if hierarchy else 0
        self.cruise = Component(cruise_inputs, cruise, seed, CRUISE_SETTINGS, hierarchy, branch_only, axes=axes,
                                subspace=getattr(rep,"cruise_subspace",()) if axes else ())
        if branch_only:
            inputs = torch.cat((inputs, tags[:, -1:]), dim=-1)
        self.remaining = Component(inputs, remaining, seed, REMAINING_SETTINGS, branch_only=branch_only)

    def component_inputs(self, features):
        inputs = (features - self.offset) / self.scale
        cruise_inputs = inputs
        if self.hierarchy:
            with torch.no_grad():
                grammar = features[..., self.n_continuous:]
                distance = (grammar.unsqueeze(-2) - self.grammar).square().sum(-1)
                tags = self.metadata[distance.argmin(dim=-1)]
            cruise_inputs = torch.cat((inputs, tags), dim=-1)
            if self.branch_only:
                inputs = torch.cat((inputs, tags[..., -1:]), dim=-1)
        return cruise_inputs, inputs

    def component_moments(self, features):
        cruise_inputs, inputs = self.component_inputs(features)
        return self.cruise.moments(cruise_inputs), self.remaining.moments(inputs)

    def log_probability(self, features):
        (cruise, cruise_var), (remaining, remaining_var) = self.component_moments(features)
        return torch.special.log_ndtr((self.threshold - cruise - remaining) / (cruise_var+remaining_var).sqrt())

    def audit(self):
        extra = dict(cruise_axes=self.cruise.axes) if self.cruise.axes else {}
        if self.cruise.subspace:
            extra["cruise_subspace"]=list(self.cruise.subspace)
        if self.threshold!=1.:
            extra["dispatch_cap_Wh"]=self.threshold*CAP_WH
        return dict(mode="common_stage_response", hierarchical_cruise=self.hierarchy, mask_stop=self.mask_stop, **extra,
                    partial_cruise=self.partial_cruise, missing_reasons=self.missing_reasons,
                    cruise=self.cruise.model.diagnostics, remaining=self.remaining.model.diagnostics,
                    partial_observations=[asdict(pair[1]) for pair in self.evidence if pair[1].kind == "interval"])
