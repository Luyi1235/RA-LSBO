"""Case A engineering margins. All priors operate on continuous unit coordinates."""
import math
from types import SimpleNamespace

import numpy as np
import torch

from .risk_core.completion_refinement import LOG_MIN_COMPLETION

LIMIT = 31.4
STALL = "stall_speed"
# Numerical quarantine triggers, not new acceptance limits or a grid-convergence test.
CL_MAX_ABS = 5.
DELTA_MAX_ABS = 1.


def screened(row):
    """Return a learning/reporting view. Leave the worker, accounting and raw ledger untouched."""
    f = row["feedback"]
    if not f["completion"] or f.get("stall_quarantine"):
        return row
    m = row["worker_result"]["metrics"]["simplified_powered_lift"]
    g = f["constraints"][STALL]
    if g is None:
        reason = "unknown_stall"
    elif not math.isfinite(g):
        reason = "invalid_stall"
    elif abs(m["equivalent_stall_speed_mps"] - LIMIT - g) > 1e-6:
        raise ValueError("Acceptance limit or margin convention changed")
    else:
        pair = m.get("paired") or {}
        cl = [p["wing_CL"] for p in pair.values() if isinstance(p, dict) and "wing_CL" in p]
        delta = m.get("delta_cl")
        if any(v is None or not math.isfinite(v) or abs(v) > CL_MAX_ABS for v in cl):
            reason = "extreme_wing_cl"
        elif delta is not None and (not math.isfinite(delta) or abs(delta) > DELTA_MAX_ABS):
            reason = "extreme_delta_cl"
        elif not math.isfinite(m["equivalent_stall_speed_mps"]) or m["equivalent_stall_speed_mps"] <= 0:
            reason = "invalid_speed"
        else:
            return row
    clean = dict(f, usable=False, stall_quarantine=reason,
                 constraints=dict(f["constraints"], stall_speed=None),
                 constraint_kinds=dict(f["constraint_kinds"], stall_speed="missing"),
                 outcome="completed_stall_unresolved")
    return dict(row, feedback=clean)


class DryStall:
    """Differentiable frozen Case A wing-mass iteration and unpowered speed margin."""
    def __init__(self, space):
        self.bounds = {v.name: (i, *v.bounds) for i, v in enumerate(space.continuous)}

    def __call__(self, x):
        def physical(name):
            i, lo, hi = self.bounds[name]
            return lo + (hi-lo)*x[..., i]

        ar, area = physical("aspect_ratio"), physical("wing_area")
        tc, taper = physical("thickness_to_chord"), physical("taper_ratio")
        cosine = torch.cos(torch.deg2rad(physical("quarter_chord_sweep")))
        # The frozen segment passes radians into the mass routine's degree conversion.
        tilt = torch.cos(torch.deg2rad(torch.deg2rad(physical("dihedral"))))
        span = (ar*area).sqrt()/cosine
        geom = (0.0064073001278068 * .95 * (1+(1.905/span).sqrt()) * (1+taper)**.4
                * span**1.675 * tc**(-.45) * cosine**(-1.325) / tilt)
        flutter = 9.06e-4 * span**3 * (.8/tc)**2 * cosine
        wing = torch.full_like(area, 169.5)
        active = torch.ones_like(area, dtype=torch.bool)
        for _ in range(15):
            mass = 1156. + wing
            updated = geom * (1+flutter/mass) * (3.75*(.8*1156.+.2*mass))**.55
            change = (updated-wing).abs()
            wing = torch.where(active, updated, wing)
            active = active & (change >= .05)
            if not active.any():
                break
        cl = 2*(tc/.12)**.15
        cl = cl/(1+cl/(math.pi*ar*.8))
        return (2*9.81*(1156.+wing)/(1.225*area*cl)).sqrt()-LIMIT


class ShiftedMargin:
    """Restore the prior in standardized residual units before computing P(g <= 0)."""
    def __init__(self, gp, prior, spread):
        self.gp, self.prior, self.spread = gp, prior, spread
        self.fit_diagnostics = gp.fit_diagnostics

    def posterior(self, x):
        p = self.gp.posterior(x)
        return SimpleNamespace(mean=p.mean+self.prior(x).unsqueeze(-1)/self.spread, variance=p.variance)


def fit_margin(native, rep, bounds, name, prior):
    from lsbo.surrogate import fit_gp
    obs = [o for o in native.observations if o.result.solver_success
           and o.result.constraints.get(name) is not None and math.isfinite(o.result.constraints[name])]
    if len(obs) < 3:
        return None
    offset, scale = bounds
    x = (rep.features([o.candidate for o in obs])-offset)/scale
    y = torch.tensor([o.result.constraints[name] for o in obs], dtype=torch.double) - prior(x)
    center, spread = float(y.mean()), float(y.std().clamp_min(1e-6))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(native.settings.seed+len(native.observations))
        gp = fit_gp(x, ((y-center)/spread).unsqueeze(-1), native.settings.gp_steps, name=name)
    return ShiftedMargin(gp, prior, spread), -center/spread


class RiskPolicy:
    def __init__(self, space, residual, quota):
        self.quota = quota
        self.space = space
        self.priors = {STALL: DryStall(space)} if residual else {}
        self.audit = {}

    def apply(self, native, rep, bounds, models, diagnostics=None):
        for name, prior in self.priors.items():
            pair = fit_margin(native, rep, bounds, name, prior)
            if pair is not None:
                models[name] = pair
                if diagnostics is not None:
                    diagnostics[name] = pair[0].fit_diagnostics
            elif name in models:
                raise ValueError("Mismatch in known engineering margins")

    @torch.no_grad()
    def performance(self, stage, candidates, scores, fitted, rep, branches=None):
        e = fitted.native
        raw = e.native
        x = rep.features(candidates).unsqueeze(-2)
        normalized = (x-raw.offset)/raw.scale
        terms = dict(log_ei=raw.improvement(normalized),
                     completion=fitted.completion.log_probability(x).clamp_min(LOG_MIN_COMPLETION))
        if getattr(fitted, "objective_score", None) is not None:
            terms["objective_shift"] = fitted.objective_score(raw,normalized)-terms["log_ei"]
        if hasattr(fitted, "correction"):
            terms["joint_dependence"] = fitted.correction(x)
        self.record(stage, candidates, scores, x, normalized, e.energy, raw.required_constraints,
                    raw.constraints, terms, branches, margin_weight=getattr(fitted, "margin_weight", None),
                    boundary_bonus=getattr(fitted, "boundary_bonus", None))

    @torch.no_grad()
    def record(self, stage, candidates, scores, x, normalized, energy, names, models, terms, branches=None,
               *, margin_weight=None, boundary_bonus=None):
        if STALL not in names or "usable_energy" in names or len(set(names)) != len(names):
            raise ValueError("Missing or duplicate risk factor")
        terms["usable_energy"] = energy.log_probability(x)
        weight_gain = np.zeros(len(scores)) if margin_weight is not None else None
        if boundary_bonus:
            fitted = torch.zeros_like(terms["usable_energy"])
            supported = energy.supported(x)
            resource = terms["usable_energy"] + terms["completion"]
            terms["resource_bonus"] = boundary_bonus(torch.where(supported, resource, 0.))
            contributions = {}
        for name in names:
            if name not in models:
                terms[name] = torch.full((len(scores),), math.log(.5), dtype=torch.double)
                continue
            model, threshold = models[name]
            p = model.posterior(normalized)
            z = (threshold-p.mean)/p.variance.clamp_min(1e-12).sqrt()
            raw = torch.special.log_ndtr(z)
            terms[name] = raw if margin_weight is None else margin_weight(name, z, p)
            if boundary_bonus:
                contributions[name] = torch.where(p.supported, raw, 0.).reshape_as(fitted)
                fitted = fitted + contributions[name]
            if weight_gain is not None:
                weight_gain += (terms[name] - raw).reshape(-1).numpy()
        if boundary_bonus:
            terms["engineering_bonus"] = boundary_bonus(fitted)
        arrays = {k: np.asarray(v).reshape(-1) for k, v in terms.items()}
        scores = np.asarray(scores).reshape(-1)
        if not np.isfinite(scores).all() or not np.allclose(sum(arrays.values()), scores, atol=1e-7, rtol=1e-8):
            raise ValueError("Joint acquisition does not match its recorded terms")
        ids = [self.space.key(c) for c in candidates]

        def winner(s):
            if stage in ("cold_raw", "cold"):
                return max(range(len(ids)), key=lambda j: (s[j], ids[j]))
            return int(np.argmax(s))

        i = winner(scores)
        if stage == "cold_raw":
            def branches(s):
                order = sorted(range(len(ids)), key=lambda j: (s[j], ids[j]), reverse=True)
                return list(dict.fromkeys(self.space.branch_key(candidates[j].discrete) for j in order))[:self.quota]
        chosen = branches(scores) if branches is not None else None
        effects = {}
        # The margin terms already contain the adjusted weights. Subtract the
        # total gain only for a fixed-pool comparison with ordinary CEI.
        if weight_gain is not None:
            arrays["cbob"] = weight_gain
        if boundary_bonus:
            arrays["boundary"] = arrays["resource_bonus"] + arrays["engineering_bonus"]
        if "objective_shift" in arrays:
            # On this same pool, would the objective alone choose another point?
            arrays["all_risk"] = scores-(arrays["log_ei"]+arrays["objective_shift"])
        for key, term in arrays.items():
            without = scores-term
            if boundary_bonus:
                # Recalculate the affected group when removing an individual factor.
                if key in contributions:
                    new = boundary_bonus(fitted-contributions[key])
                    without = without-arrays["engineering_bonus"]+new.reshape(-1).numpy()
                elif key == "completion":
                    new = boundary_bonus(torch.where(supported, terms["usable_energy"], 0.))
                    without = without-arrays["resource_bonus"]+new.reshape(-1).numpy()
                elif key == "usable_energy":
                    # The reach correction is a ratio relative to the energy model.
                    without = without-arrays["completion"]-arrays["resource_bonus"]
            j = winner(without)
            gap = float(without[j]-without[i])
            effects[key] = dict(log_value=float(term[i]), alternative=ids[j], gap=gap,
                                strict_flip=bool(gap > 1e-9), alternative_log_value=float(term[j]))
            if chosen is not None:
                other = branches(without)
                effects[key]["branch_set_changed"] = set(other) != set(chosen)
        self.audit[stage] = dict(local_branches=chosen, n=len(ids), winner=ids[i], joint=float(scores[i]), effects=effects,
                                 fitted=[name for name in names if name in models])

    def expand_cold(self, native, candidates, scores, rep, completion, energy, names, models, bounds):
        """Keep the decoded/coverage pool and augment the best distinct branches without EI."""
        from lsbo.feasible_search import fixed_branch_search
        from .x57_energy_surrogate import engineering_log_probability

        selected, reports = set(), []
        seen = {self.space.key(c) for c in candidates}
        base_count = len(candidates)
        indices = sorted(range(base_count), key=lambda i: (scores[i], self.space.key(candidates[i])), reverse=True)
        for i in indices:
            if len(selected) >= native.settings.local_branches:
                break
            c = candidates[i]
            branch = self.space.branch_key(c.discrete)
            if branch in selected:
                continue
            selected.add(branch)
            active = np.flatnonzero(self.space.mask(c.discrete))
            if not len(active):
                continue
            seed = rep.features([c])
            if completion is not None:
                tags = completion.metadata[completion.indices[branch]].reshape(1, -1)

            def objective(unit):
                x = seed.clone()
                x[:, active] = unit.reshape(1, -1)
                value = engineering_log_probability(x, energy, names, models, bounds)
                if completion is not None:
                    value = value + completion._log_probability(torch.cat((x, tags), dim=-1))
                if hasattr(self, "cold_log_novelty"):
                    value = value + self.cold_log_novelty(x)
                # With zero completed missions the masked arms can have only
                # constant priors. SLSQP still needs a differentiable zero gradient.
                return value if value.requires_grad else value + unit.sum()*0.

            limits = torch.stack((torch.zeros(len(active)), torch.ones(len(active)))).double()
            new, report = fixed_branch_search(objective, limits, c, self.space, native.problem.precheck)
            if not np.isclose(report.get("acquisition_before", scores[i]), scores[i], atol=1e-7, rtol=1e-8):
                raise ValueError("Cold local objective differs from ranking")
            u = self.space.unit(c)
            u[active] = new.numpy()
            point = self.space.from_unit(u, c.discrete)
            key = self.space.key(point)
            added = key not in seen and native.accepted(point)
            reports.append(dict(seed=self.space.key(c), candidate=key, added=bool(added), **report))
            if added:
                seen.add(key)
                candidates.append(point)
        self.audit["local_added"] = len(candidates)-base_count
        self.audit["cold_local"] = reports
